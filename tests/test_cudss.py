# The cuDSS solver: LDL^T of complex symmetric systems, GMRES refinement of single precision solves, pattern reuse.
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from emerge._emerge.solvers import SolverCuDSS

pytestmark = pytest.mark.skipif(not SolverCuDSS.available, reason="cuDSS (an NVIDIA GPU) is not available")

if SolverCuDSS.available:
    import cupy as cp
    import cupyx.scipy.sparse as cps
    from emerge._emerge.solvers.cudss import gmres_refine


def helmholtz(m: int, k2: float, loss: float = 0.02) -> sp.csc_matrix:
    """A complex symmetric, indefinite 3D Helmholtz operator on an m^3 grid (a stand-in for a FEM system)."""
    lap1 = sp.diags([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1])
    eye = sp.identity(m)
    lap = sp.kron(sp.kron(lap1, eye), eye) + sp.kron(sp.kron(eye, lap1), eye) + sp.kron(sp.kron(eye, eye), lap1)
    return (lap - k2 * (1 - 1j * loss) * sp.identity(m**3)).tocsc().astype(np.complex128)


def rhs(n: int, ncols: int = 1) -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.standard_normal((n, ncols)) + 1j * rng.standard_normal((n, ncols))


def relres(A, x, b) -> float:
    return float(np.linalg.norm(A @ x - b) / np.linalg.norm(b))


def solver(precision: str) -> SolverCuDSS:
    s = SolverCuDSS("")
    s.initialize()
    s.set_symmetry(True)
    s.set_precision(precision)
    return s


def test_single_precision_is_refined():
    A = helmholtz(32, 0.5)
    b = rhs(A.shape[0])
    x, _ = solver("single").solve(A, b, None)
    assert relres(A, x, b) < 1e-8
    xref = spla.spsolve(A, b[:, 0])
    assert np.linalg.norm(x[:, 0] - xref) / np.linalg.norm(xref) < 1e-6


def test_gmres_complex_system():
    # Many iterations and restarts on a complex system (a weak preconditioner): the complex Givens rotations
    A = helmholtz(16, 0.5, loss=0.5)
    b = rhs(A.shape[0])[:, 0]
    Ad = cps.csr_matrix(A.tocsr())
    dinv = cp.asarray(1.0 / A.diagonal())
    x, its, res = gmres_refine(lambda v: Ad @ v, lambda v: dinv * v, cp.asarray(b), rtol=1e-10, restart=20, maxiter=400)
    assert res < 1e-10
    assert relres(A, cp.asnumpy(x), b) < 1e-9


def test_without_refinement():
    A = helmholtz(32, 0.5)
    b = rhs(A.shape[0])
    s = solver("single").set_refinement(None)
    x, report = s.solve(A, b, None)
    assert not report.aux
    assert relres(A, x, b) < 1e-3


def test_double_precision():
    A = helmholtz(32, 0.5)
    b = rhs(A.shape[0])
    x, _ = solver("double").solve(A, b, None)
    assert relres(A, x, b) < 1e-10


def test_pattern_reuse(monkeypatch):
    s = solver("single")
    A1, A2, A3 = helmholtz(28, 0.5), helmholtz(28, 0.6), helmholtz(30, 0.5)
    s.solve(A1, rhs(A1.shape[0]), None)
    calls = []
    analyze = s._cudss._symbolic
    monkeypatch.setattr(s._cudss, "_symbolic", lambda: (calls.append(1), analyze())[1])
    b = rhs(A2.shape[0], 2)
    x, _ = s.solve(A2, b, None)  # the next frequency: no analysis
    assert not calls and relres(A2, x, b) < 1e-8
    b = rhs(A3.shape[0])
    x, _ = s.solve(A3, b, None)  # another mesh: analyzed again
    assert calls and relres(A3, x, b) < 1e-8


def test_general_matrix():
    A = helmholtz(26, 0.5).tolil()
    A[0, 1] += 0.3  # no longer symmetric
    A = A.tocsc()
    b = rhs(A.shape[0])
    s = solver("single")
    s.set_symmetry(False)
    x, _ = s.solve(A, b, None)
    s.set_symmetry(True)
    assert relres(A, x, b) < 1e-8
