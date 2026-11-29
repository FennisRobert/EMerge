# The cuDSS solver: LDL^T of complex symmetric systems, single precision with GMRES refinement, pattern reuse.
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from emerge._emerge.solvers import SolverCuDSS

if SolverCuDSS.available:
    import cupy as cp
    import cupyx.scipy.sparse as cps
    from emerge._emerge.solvers.cudss import gmres_refine

pytestmark = pytest.mark.skipif(not SolverCuDSS.available, reason="cuDSS (an NVIDIA GPU) is not available")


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


def test_single_precision_is_refined_to_double_precision_accuracy():
    A = helmholtz(32, 0.5)
    b = rhs(A.shape[0])
    x, report = solver("single").solve(A, b, None)
    assert report.aux["precision"] == "single"
    assert relres(A, x, b) < 1e-8
    xref = spla.spsolve(A, b[:, 0])
    assert np.linalg.norm(x[:, 0] - xref) / np.linalg.norm(xref) < 1e-6


def test_refinement_near_resonance():
    # Little loss and k^2 next to an eigenvalue of the Laplacian: a nearly singular system, as at the resonance
    # of a high-Q structure. GMRES must still reach the target, in few iterations.
    m = 30
    k2 = 2 * (3 - np.cos(np.pi / (m + 1)) - np.cos(2 * np.pi / (m + 1)) - np.cos(3 * np.pi / (m + 1))) + 1e-4
    A = helmholtz(m, k2, loss=1e-5)
    b = rhs(A.shape[0])
    x, report = solver("single").solve(A, b, None)
    assert relres(A, x, b) < 1e-8
    assert int(report.aux["gmres_iterations"]) < 60
    xref = spla.spsolve(A, b[:, 0])
    assert np.linalg.norm(x[:, 0] - xref) / np.linalg.norm(xref) < 1e-5


def test_gmres_on_a_complex_system_with_a_weak_preconditioner():
    # Many iterations and restarts with a complex Hessenberg matrix: checks the complex Givens rotations
    A = helmholtz(16, 0.5, loss=0.5)
    b = rhs(A.shape[0])[:, 0]
    Ad = cps.csr_matrix(A.tocsr())
    dinv = cp.asarray(1.0 / A.diagonal())
    x, its, res = gmres_refine(lambda v: Ad @ v, lambda v: dinv * v, cp.asarray(b), rtol=1e-10, restart=20, maxiter=400)
    assert res < 1e-10
    assert relres(A, cp.asnumpy(x), b) < 1e-9


def test_bare_single_precision_without_refinement():
    A = helmholtz(32, 0.5)
    b = rhs(A.shape[0])
    s = solver("single").set_refinement(None)
    x, report = s.solve(A, b, None)
    assert "gmres_iterations" not in report.aux
    assert relres(A, x, b) < 1e-3
    s.set_refinement()


def test_double_precision():
    A = helmholtz(32, 0.5)
    b = rhs(A.shape[0])
    x, report = solver("double").solve(A, b, None)
    assert report.aux["precision"] == "double"
    assert relres(A, x, b) < 1e-10


def test_same_pattern_skips_the_analysis(monkeypatch):
    s = solver("single")
    A1, A2 = helmholtz(28, 0.5), helmholtz(28, 0.6)  # two frequencies of one mesh
    b = rhs(A1.shape[0], 2)
    s.solve(A1, b, None)
    calls = []
    monkeypatch.setattr(s._cudss, "analyze", lambda: calls.append(1))
    x, _ = s.solve(A2, b, None)
    assert not calls
    assert relres(A2, x, b) < 1e-8


def test_new_pattern_is_analyzed_again():
    s = solver("single")
    A1, A2 = helmholtz(28, 0.5), helmholtz(30, 0.5)
    s.solve(A1, rhs(A1.shape[0]), None)
    b2 = rhs(A2.shape[0])
    x, _ = s.solve(A2, b2, None)
    assert relres(A2, x, b2) < 1e-8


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
