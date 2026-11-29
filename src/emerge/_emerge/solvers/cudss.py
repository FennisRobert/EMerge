# EMerge is an open source Python based FEM EM simulation module.
# Copyright (C) 2025  Robert Fennis.

# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 2
# of the License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program; if not, see
# <https://www.gnu.org/licenses/>.

"""The NVIDIA cuDSS GPU direct solver: the interface to nvmath/cupy and the Solver.

Importing this module fails without the CUDA stack; solvers/__init__.py imports it in a try block."""
from __future__ import annotations

import glob
import os
import warnings
from loguru import logger
from packaging import version
# Catch the Cuda warning and print it with Loguru.
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    import cupy as cp
    cpsparse = None
    if version.parse(cp.__version__) >= version.parse("14.0"):
        import cupyx.scipy.sparse as cpsparse
    elif version.parse(cp.__version__) >= version.parse("13.0"):
        import cupy.sparse as cpsparse
    else:
        logger.warning(f"Unsupported CuPy version {cp.__version__}, sparse not available")
    for warn in w:
        logger.debug(f"{warn.category.__name__}: {warn.message}")

import nvmath.bindings.cudss as cudss # ty: ignore
from nvmath import CudaDataType # ty: ignore

from scipy.sparse import csc_matrix
import numpy as np
import psutil
from typing import Literal

############################################################
#                         CONSTANTS                        #
############################################################

# nvmath-python 1.0 renamed AlgType (ALG_DEFAULT/ALG_1/2/3) to ReorderingAlg with descriptive names.
if hasattr(cudss, "ReorderingAlg"):
    ReorderingAlg = cudss.ReorderingAlg
    ALG_NEST_DISS_METIS = ReorderingAlg.DEFAULT
    ALG_COLAMD = ReorderingAlg.COLAMD
    ALG_COLAMD_BLOCK_TRI = ReorderingAlg.BTF_COLAMD
    ALG_AMD = ReorderingAlg.AMD
else:
    ReorderingAlg = cudss.AlgType
    ALG_NEST_DISS_METIS = ReorderingAlg.ALG_DEFAULT
    ALG_COLAMD = ReorderingAlg.ALG_1
    ALG_COLAMD_BLOCK_TRI = ReorderingAlg.ALG_2
    ALG_AMD = ReorderingAlg.ALG_3

FLOAT64 = CudaDataType.CUDA_R_64F
FLOAT32 = CudaDataType.CUDA_R_32F
COMPLEX128 = CudaDataType.CUDA_C_64F
COMPLEX64 = CudaDataType.CUDA_C_32F
INT64 = CudaDataType.CUDA_R_64I
INT32 = CudaDataType.CUDA_R_32I

INDEX_BASE = cudss.IndexBase.ZERO

def _c_pointer(arry) -> int:
    return int(arry.data.ptr)


def _matrix_create_csr(nrows, ncols, nnz, row_start, row_end, col_indices, values,
                       index_type, value_type, mtype, mview, index_base) -> int:
    """cudss.matrix_create_csr for both nvmath APIs: nvmath >= 1.0 has an extra offset_type argument
    (the integer type of the row pointers) before index_type."""
    try:
        return cudss.matrix_create_csr(nrows, ncols, nnz, row_start, row_end, col_indices, values,
                                       index_type, index_type, value_type, mtype, mview, index_base)
    except TypeError:
        return cudss.matrix_create_csr(nrows, ncols, nnz, row_start, row_end, col_indices, values,
                                       index_type, value_type, mtype, mview, index_base)


############################################################
#                    GPU PRECISION CHECK                   #
############################################################

# Fallback FP32:FP64 throughput ratios by compute capability, for CuPy versions that do not report
# singleToDoublePrecisionPerfRatio. Data center GPUs (P100, V100, A100, H100, B200) run FP64 at half
# rate; consumer and workstation GPUs at 1/32 or 1/64.
_FP64_RATIO_BY_CC = {
    (6, 0): 2, (6, 1): 32, (6, 2): 32,
    (7, 0): 2, (7, 2): 32, (7, 5): 32,
    (8, 0): 2, (8, 6): 64, (8, 7): 64, (8, 9): 64,
    (9, 0): 2,
    (10, 0): 2, (12, 0): 64,
}


def gpu_fp64_ratio(device: int | None = None) -> tuple[int | None, str]:
    """Returns (FP32:FP64 throughput ratio, device name) of a CUDA device. The ratio is None if unknown."""
    dev = cp.cuda.Device().id if device is None else device
    props = cp.cuda.runtime.getDeviceProperties(dev)
    name = props.get("name", b"")
    name = name.decode(errors="replace") if isinstance(name, bytes) else str(name)
    ratio = props.get("singleToDoublePrecisionPerfRatio")
    if not ratio:
        ratio = _FP64_RATIO_BY_CC.get((props.get("major"), props.get("minor")))
    return (int(ratio) if ratio else None), name



############################################################
#                         INTERFACE                        #
############################################################

class Singleton(type):
    _instances = {}
    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]
    


def _set_config(config, name: str, value) -> None:
    """Sets one cuDSS configuration parameter by its ConfigParam name."""
    param = getattr(cudss.ConfigParam, name)
    dtype = cudss.get_config_param_dtype(int(param))
    arr = np.array(value, dtype=dtype)
    cudss.config_set(config, int(param), arr.ctypes.data, arr.nbytes)


def _find_threading_layer() -> str | None:
    """The path of cuDSS's OpenMP threading layer library (libcudss_mtlayer_gomp), installed with the
    nvidia-cudss wheel, or None. CUDSS_THREADING_LIB overrides the search."""
    path = os.environ.get("CUDSS_THREADING_LIB")
    if path:
        return path
    try:
        import nvidia  # the namespace package of the CUDA wheels
    except ImportError:
        return None
    for root in getattr(nvidia, "__path__", []):
        hits = sorted(glob.glob(os.path.join(root, "**", "*cudss_mtlayer*"), recursive=True))
        if hits:
            return hits[0]
    return None


def _lower_triangle(M):
    """The lower triangle of a CSR matrix on the GPU, with sorted indices."""
    if hasattr(cpsparse, "tril"):
        low = cpsparse.tril(M, format="csr")
    else:
        coo = M.tocoo()
        keep = coo.row >= coo.col
        low = cpsparse.coo_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=M.shape).tocsr()
    low.sort_indices()
    return low


class CuDSSInterface(metaclass=Singleton):
    """The cuDSS handle, its configuration and the matrix of the current solve on the GPU.

    The sparsity pattern is analyzed once. Its row pointers and column indices stay on the GPU together with a gather
    map from the CSC values EMerge hands over, so a later matrix with the same pattern (the next frequency of a sweep)
    only copies its values to the GPU and is refactorized. Complex symmetric matrices are factorized as LDL^T from
    their lower triangle, which needs about half the memory and work of an LU.

    In single precision the full matrix is also kept in double precision, to compute the residuals of the GMRES
    refinement in SolverCuDSS.
    """
    AlgType = ReorderingAlg

    def __init__(self):
        self._handle = cudss.create()
        self._config = cudss.config_create()
        self._data = cudss.data_create(self._handle)

        self.RALG = ALG_NEST_DISS_METIS
        self._PRES: int = 2
        self._csym: bool = True
        self._COMP: bool = True
        self._host_threads: int | None = None
        self._threading_layer: bool | None = None  # None: not loaded yet

        self.A_cobj = None
        self.b_cobj = None
        self.x_cobj = None
        self._reset_buffers()
        self._apply_reordering()

    def _reset_buffers(self) -> None:
        self.N = 0
        self._pattern = None    # (shape, indptr, indices): host copies of the analyzed CSC pattern
        self._key = None        # (precision, complex, symmetric) the buffers were made for
        self._factorized = False
        self._ROWPTR = None
        self._COLS = None
        self._VAL = None
        self._GATHER = None     # positions in A.data of the values of the factorized (lower) CSR matrix
        self._GATHER64 = None   # positions in A.data of the values of the full CSR matrix A64
        self.A64 = None
        self.b_cu = None
        self.x_cu = None

    def _destroy_matrices(self) -> None:
        for obj in (self.A_cobj, self.b_cobj, self.x_cobj):
            if obj is not None:
                try:
                    cudss.matrix_destroy(obj)
                except Exception:
                    pass
        self.A_cobj = self.b_cobj = self.x_cobj = None

    def _apply_reordering(self) -> None:
        _set_config(self._config, "REORDERING_ALG", self.RALG)

    def clear_memory(self) -> None:
        """Releases the factors and the matrix on the GPU. The next solve starts with the analysis."""
        self._destroy_matrices()
        self._reset_buffers()
        cudss.data_destroy(self._handle, self._data)
        self._data = cudss.data_create(self._handle)
        cp.get_default_memory_pool().free_all_blocks()

    def set_algorithm(self, alg_type: Literal['METIS','COLAMD','COLAMD_BT','AMD']):
        """Define fill-in reduction column permuation algorithm. The options are:

         - "METIS" (Default) = NVidia's own Nested Dissection METIS sorter
         - "COLAMD" = Column approximate minimum degree
         - "COLAMD_BT" = Column Approximate Minimum Degree Block Triangular ("COLAM_BT" is also accepted)
         - "AMD" = Approximate Minimum Degree

        Args:
            alg_type (str): The chosen type
        """
        if alg_type=='METIS':
            self.RALG = ALG_NEST_DISS_METIS
        elif alg_type =='COLAMD':
            self.RALG = ALG_COLAMD
        elif alg_type in ('COLAMD_BT', 'COLAM_BT'):
            self.RALG = ALG_COLAMD_BLOCK_TRI
        elif alg_type == 'AMD':
            self.RALG = ALG_AMD
        else:
            logger.warning(f'Algorithm type {alg_type} is not of the chosen set. Ignoring setting.')
            return
        self._apply_reordering()
        self._pattern = None  # the ordering is part of the analysis

    def set_host_threads(self, nthreads: int | None) -> None:
        """Sets the number of CPU threads of cuDSS's host side work, mainly the reordering in the analysis.

        This goes through cuDSS's OpenMP threading layer, which the nvidia-cudss wheel installs. Without it (or with a
        cuDSS/nvmath version that has no threading layer) the host side work stays single threaded.
        """
        if nthreads is None or nthreads < 1 or nthreads == self._host_threads:
            return
        if self._threading_layer is None:
            self._threading_layer = False
            lib = _find_threading_layer()
            if lib and hasattr(cudss, "set_threading_layer") and hasattr(cudss.ConfigParam, "HOST_NTHREADS"):
                try:
                    cudss.set_threading_layer(self._handle, lib)
                    self._threading_layer = True
                except Exception as e:
                    logger.debug(f"cuDSS threading layer {lib} could not be loaded ({e}), host side stays single threaded.")
        if not self._threading_layer:
            return
        try:
            _set_config(self._config, "HOST_NTHREADS", int(nthreads))
            self._host_threads = int(nthreads)
        except Exception as e:
            logger.debug(f"Could not set the cuDSS host thread count ({e}).")

    def init_type(self):
        """Initializes the value data type of the solver (float vs complex, single vs double).
        """
        if self._PRES == 1:
            if self._COMP:
                self.c_dtype = cp.complex64
                self.VTYPE = COMPLEX64
            else:
                self.c_dtype = cp.float32
                self.VTYPE = FLOAT32
        else:
            if self._COMP:
                self.c_dtype = cp.complex128
                self.VTYPE = COMPLEX128
            else:
                self.c_dtype = cp.float64
                self.VTYPE = FLOAT64
        self.d_dtype = cp.complex128 if self._COMP else cp.float64

    def _same_pattern(self, A: csc_matrix) -> bool:
        p = self._pattern
        return (p is not None and p[0] == A.shape and np.array_equal(p[1], A.indptr)
                and np.array_equal(p[2], A.indices))

    def _build(self, A: csc_matrix, key: tuple) -> None:
        """Creates the GPU buffers and the cuDSS matrix objects for the pattern of A."""
        had_matrix = self.A_cobj is not None
        self._destroy_matrices()
        self._reset_buffers()
        if had_matrix:  # the analysis and factors of the previous pattern (or precision) belong to its data object
            cudss.data_destroy(self._handle, self._data)
            self._data = cudss.data_create(self._handle)
        self._key = key
        self.init_type()
        n, nnz = A.shape[0], A.nnz

        # The gather maps: a matrix with the pattern of A whose values are the (1 based) positions in A.data,
        # converted to CSR (and its lower triangle) on the GPU. 1 based, so that no position is an explicit zero.
        pos = cpsparse.csc_matrix((cp.arange(1, nnz + 1, dtype=cp.float64), cp.asarray(A.indices),
                                   cp.asarray(A.indptr)), shape=A.shape)
        full = pos.tocsr()
        del pos
        full.sort_indices()
        low = _lower_triangle(full) if self._csym else full

        self._GATHER = (low.data - 1).astype(cp.int64)
        self._ROWPTR = cp.ascontiguousarray(low.indptr.astype(cp.int32))
        self._COLS = cp.ascontiguousarray(low.indices.astype(cp.int32))
        self._VAL = cp.empty(low.nnz, dtype=self.c_dtype)
        nnz_low = int(low.nnz)
        if self._PRES == 1:
            self._GATHER64 = (full.data - 1).astype(cp.int64)
            self.A64 = cpsparse.csr_matrix((cp.empty(nnz, dtype=self.d_dtype), full.indices, full.indptr), shape=A.shape)
        del full, low
        cp.get_default_memory_pool().free_all_blocks()  # leave the memory to cuDSS, which allocates outside CuPy

        mtype = cudss.MatrixType.SYMMETRIC if self._csym else cudss.MatrixType.GENERAL
        mview = cudss.MatrixViewType.LOWER if self._csym else cudss.MatrixViewType.FULL
        # Plain CSR: row_end is NULL (cuDSS >= 0.8 rejects separate row_start/row_end arrays).
        self.A_cobj = _matrix_create_csr(n, n, nnz_low, _c_pointer(self._ROWPTR), 0, _c_pointer(self._COLS),
                                         _c_pointer(self._VAL), int(INT32), int(self.VTYPE), int(mtype), int(mview),
                                         int(INDEX_BASE))
        self.b_cu = cp.zeros((n,), dtype=self.c_dtype)
        self.x_cu = cp.zeros((n,), dtype=self.c_dtype)
        self.b_cobj = cudss.matrix_create_dn(n, 1, n, _c_pointer(self.b_cu), int(self.VTYPE), int(cudss.Layout.COL_MAJOR))
        self.x_cobj = cudss.matrix_create_dn(n, 1, n, _c_pointer(self.x_cu), int(self.VTYPE), int(cudss.Layout.COL_MAJOR))
        self._pattern = (A.shape, A.indptr.copy(), A.indices.copy())
        self.N = n

    def set_matrix(self, A) -> bool:
        """Puts the values of A on the GPU.

        Args:
            A (sparse matrix): The system matrix

        Returns:
            bool: True if A has a new pattern (or the precision or symmetry changed): the analysis must run before
                the factorization.
        """
        A = csc_matrix(A)
        if not A.has_canonical_format:
            A = A.copy()
            A.sum_duplicates()
        self._COMP = bool(np.iscomplexobj(A.data))
        key = (self._PRES, self._COMP, self._csym)
        new = key != self._key or not self._same_pattern(A)
        if new:
            self._build(A, key)
        values = cp.asarray(A.data)  # the only per matrix copy to the GPU
        self._VAL[...] = values[self._GATHER]
        if self.A64 is not None:
            self.A64.data[...] = values[self._GATHER64]
        cudss.matrix_set_values(self.A_cobj, _c_pointer(self._VAL))
        return new

    def analyze(self) -> None:
        logger.trace('Executing symbolic factorization')
        self._factorized = False
        cudss.execute(self._handle, cudss.Phase.ANALYSIS, self._config, self._data,
                      self.A_cobj, self.x_cobj, self.b_cobj)

    def factorize(self) -> None:
        """Numeric factorization: FACTORIZATION after an analysis, REFACTORIZATION for later matrices."""
        phase = cudss.Phase.REFACTORIZATION if self._factorized else cudss.Phase.FACTORIZATION
        logger.trace('Executing numerical factorization')
        cudss.execute(self._handle, phase, self._config, self._data,
                      self.A_cobj, self.x_cobj, self.b_cobj)
        self._factorized = True

    def solve_device(self, v):
        """x = A^-1 v with the factors, for a vector v on the GPU. Returns x in the precision of v.

        In single precision v is scaled to unit norm first, so residuals far below the single precision range of
        the right hand side are solved as accurately as the right hand side itself."""
        scale = float(cp.linalg.norm(v)) if self._PRES == 1 else 1.0
        if scale == 0.0:
            return cp.zeros_like(v)
        self.b_cu[...] = v / scale
        cudss.execute(self._handle, cudss.Phase.SOLVE, self._config, self._data,
                      self.A_cobj, self.x_cobj, self.b_cobj)
        return self.x_cu.astype(v.dtype) * scale

    def matvec(self, v):
        """A @ v in double precision (single precision mode only)."""
        return self.A64 @ v

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solves Ax=b with the current factors for a host vector b.

        Args:
            b (np.ndarray): The right hand side

        Returns:
            np.ndarray: The solution
        """
        v = cp.asarray(np.asarray(b).ravel()).astype(self.d_dtype)
        return cp.asnumpy(self.solve_device(v))


def gmres_refine(matvec, precon, b, rtol: float = 1e-8, restart: int = 50, maxiter: int = 300):
    """Right preconditioned restarted GMRES in double precision, with the single precision factors as preconditioner
    (GMRES-based iterative refinement, Carson & Higham, SIAM J. Sci. Comput. 2018).

    Plain iterative refinement (x += M^-1 r) diverges once the condition number of A approaches 1/eps of single
    precision, which happens on fine meshes. GMRES with the same factors converges there too.

    Args:
        matvec: x -> A @ x in double precision (GPU vectors)
        precon: r -> M^-1 r with the single precision factors
        b (cp.ndarray): The right hand side on the GPU
        rtol (float): The relative residual ||b - A x|| / ||b|| to reach
        restart (int): The Krylov basis size before a restart (capped by the free GPU memory)
        maxiter (int): The maximum number of iterations

    Returns:
        tuple: (x, iterations, relative residual)
    """
    n = b.shape[0]
    nb = float(cp.linalg.norm(b))
    if nb == 0.0:
        return cp.zeros_like(b), 0, 0.0
    x = precon(b)
    r = b - matvec(x)
    beta = float(cp.linalg.norm(r))
    its = 0
    free = cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()
    m_mem = int(0.5 * free / (n * b.itemsize)) - 1
    while beta / nb > rtol and its < maxiter:
        m = max(2, min(restart, m_mem, maxiter - its))
        V = cp.empty((m + 1, n), dtype=b.dtype)
        V[0] = r / beta
        H = np.zeros((m + 1, m), dtype=np.complex128)
        g = np.zeros(m + 1, dtype=np.complex128)
        g[0] = beta
        cs = np.zeros(m, dtype=np.complex128)
        sn = np.zeros(m, dtype=np.complex128)
        k_used = 0
        for k in range(m):
            w = matvec(precon(V[k]))
            for _ in range(2):  # classical Gram-Schmidt, twice
                h = (V[:k + 1] @ w.conj()).conj()
                w -= h @ V[:k + 1]
                H[:k + 1, k] += cp.asnumpy(h)
            hn = float(cp.linalg.norm(w))
            H[k + 1, k] = hn
            if hn > 0.0:
                V[k + 1] = w / hn
            # Complex Givens rotations G = [[conj(c), conj(s)], [-s, c]], which map (a, b) to (|(a, b)|, 0)
            for i in range(k):
                t = np.conj(cs[i]) * H[i, k] + np.conj(sn[i]) * H[i + 1, k]
                H[i + 1, k] = -sn[i] * H[i, k] + cs[i] * H[i + 1, k]
                H[i, k] = t
            den = np.hypot(abs(H[k, k]), abs(H[k + 1, k]))
            cs[k], sn[k] = (H[k, k] / den, H[k + 1, k] / den) if den > 0 else (1.0, 0.0)
            H[k, k] = den
            H[k + 1, k] = 0.0
            g[k + 1] = -sn[k] * g[k]
            g[k] = np.conj(cs[k]) * g[k]
            its += 1
            k_used = k + 1
            if abs(g[k + 1]) / nb <= rtol or hn == 0.0:
                break
        y = np.linalg.solve(np.triu(H[:k_used, :k_used]), g[:k_used])
        if not np.iscomplexobj(b):
            y = y.real
        x += precon(cp.asarray(y) @ V[:k_used])
        del V
        r = b - matvec(x)
        beta = float(cp.linalg.norm(r))
    return x, its, beta / nb


from .solver_base import Solver, SolverType, SolveReport, _pfx


class SolverCuDSS(Solver):
    """Implements the NVIDIA cuDSS GPU sparse direct solver.

    Requires an NVIDIA GPU and pip install emerge[cudss].

    Complex symmetric systems are factorized as LDL^T. In single precision (the default on GPUs with slow double
    precision, see set_precision) the solution is refined to double precision accuracy with GMRES, see
    set_refinement. A sweep analyzes its sparsity pattern once; later frequencies only copy their values to the GPU.
    """

    requires = "an NVIDIA GPU and pip install emerge[cudss]"
    real_only = False
    stype = SolverType.SINGLE_ONLY
    name = "CUDSS"

    # In 'auto' mode, single precision is used on GPUs whose FP64 throughput is at most 1/N of FP32.
    FP64_RATIO_THRESHOLD: int = 8

    def __init__(self, pre: str):
        super().__init__(pre)
        self._cudss: CuDSSInterface | None = None
        self._csym: bool = True
        self.precision: Literal['auto', 'single', 'double'] = 'auto'
        self.refine_rtol: float | None = 1e-8
        self.refine_maxiter: int = 300
        self.refine_restart: int = 50
        self.nthreads: int | None = None

    def set_precision(self, precision: Literal['auto', 'single', 'double'] = 'auto') -> None:
        """Sets the floating point precision of the cuDSS factorization.

        'auto' (default) checks the GPU: many consumer and workstation cards run double precision at
        only 1/32 or 1/64 of the single precision rate, in which case single precision is used.
        'double' always uses double precision, 'single' always single precision. Single precision
        solutions are refined to double precision accuracy with GMRES (see set_refinement).
        """
        if precision not in ('auto', 'single', 'double'):
            raise ValueError(f"precision must be 'auto', 'single' or 'double', not {precision!r}")
        self.precision = precision
        if self._cudss is not None:
            self._cudss._PRES = self._choose_precision()

    def set_refinement(self, rtol: float | None = 1e-8, maxiter: int = 300, restart: int = 50) -> SolverCuDSS:
        """Sets the refinement of single precision solves.

        With single precision factors, GMRES in double precision (the factors as its preconditioner) refines each
        solution until the relative residual ||b - A x|| / ||b|| is below rtol. It takes a handful of iterations on
        coarse meshes and a few dozen on very fine ones, each about the cost of one triangular solve.

        Args:
            rtol (float | None, optional): The relative residual to reach. None turns the refinement off: the bare
                single precision solution, whose relative error grows to ~1e-2 on fine meshes. Defaults to 1e-8.
            maxiter (int, optional): The maximum number of GMRES iterations per right hand side. Defaults to 300.
            restart (int, optional): The GMRES basis size before a restart. Defaults to 50.
        """
        self.refine_rtol = rtol
        self.refine_maxiter = int(maxiter)
        self.refine_restart = int(restart)
        return self

    def set_nthreads(self, nthreads: int | None) -> SolverCuDSS:
        """Sets the number of CPU threads of cuDSS's host side work (mainly the reordering in the analysis).
        None uses the number of physical cores."""
        self.nthreads = nthreads
        return self

    def duplicate(self) -> Solver:
        new = self.__class__(self.pre)
        new.precision = self.precision
        new.set_refinement(self.refine_rtol, self.refine_maxiter, self.refine_restart)
        new.set_nthreads(self.nthreads)
        return new

    def _choose_precision(self) -> int:
        """Returns 1 (single) or 2 (double) for the CuDSS interface."""
        if self.precision == 'single':
            return 1
        if self.precision == 'double':
            return 2
        try:
            ratio, name = gpu_fp64_ratio()
        except Exception as e:  # never let the hardware query stop a solve
            logger.debug(f"Could not query the GPU double precision rate ({e}); using double precision.")
            return 2
        if ratio is not None and ratio >= self.FP64_RATIO_THRESHOLD:
            refined = ("and refine the solutions to double precision accuracy with GMRES" if self.refine_rtol
                       else "without refinement (set_refinement(None)), which is less accurate")
            logger.info(
                f"GPU '{name}' runs double precision at 1/{ratio} of single precision speed. cuDSS will factorize "
                f"in single precision {refined}. To factorize in double precision use "
                "model.get_solver(em.solvers.CuDSS).set_precision('double')."
            )
            return 1
        logger.debug(f"GPU '{name}' FP32:FP64 ratio {ratio}; using double precision.")
        return 2

    def initialize(self) -> None:
        if self.initialized:
            return
        self._cudss = CuDSSInterface()
        self._cudss._PRES = self._choose_precision()
        self._cudss._csym = self._csym
        self.initialized = True

    def set_symmetry(self, complex_symmetric: bool) -> None:
        self._csym = complex_symmetric
        if self._cudss is not None:
            self._cudss._csym = complex_symmetric

    def reset(self) -> None:
        if self._cudss is not None:
            self._cudss.clear_memory()

    def solve(self, A, b, precon, id: int = -1):
        logger.info(f"{_pfx(self.pre, id)} Calling cuDSS Solver")
        cu = self._cudss
        threads = self.nthreads
        if threads is None:
            threads = psutil.cpu_count(logical=False) or os.cpu_count()
        cu.set_host_threads(threads)

        if cu.set_matrix(A):
            logger.trace(f"{_pfx(self.pre, id)} New sparsity pattern: symbolic factorization.")
            cu.analyze()
        logger.trace(f"{_pfx(self.pre, id)} Numeric factorization.")
        cu.factorize()

        refine = cu._PRES == 1 and self.refine_rtol is not None
        x = np.zeros(b.shape, dtype=np.result_type(A.dtype, b.dtype))
        iterations, residuals = [], []
        for i in range(b.shape[1]):
            bi = cp.asarray(np.ascontiguousarray(b[:, i])).astype(cu.d_dtype)
            if refine:
                xi, its, res = gmres_refine(cu.matvec, cu.solve_device, bi, self.refine_rtol,
                                            self.refine_restart, self.refine_maxiter)
                iterations.append(its)
                residuals.append(res)
            else:
                xi = cu.solve_device(bi)
            x[:, i] = cp.asnumpy(xi)

        aux = {"precision": "single" if cu._PRES == 1 else "double"}
        if refine:
            aux["gmres_iterations"] = ",".join(str(i) for i in iterations)
            aux["relative_residual"] = f"{max(residuals):.1e}"
            logger.debug(f"{_pfx(self.pre, id)} GMRES refinement: {iterations} iterations, "
                         f"relative residual {max(residuals):.1e}")
            if max(residuals) > self.refine_rtol:
                logger.warning(
                    f"{_pfx(self.pre, id)} The GMRES refinement of the single precision cuDSS solve stopped at a "
                    f"relative residual of {max(residuals):.1e} (target {self.refine_rtol:.0e}) after "
                    f"{max(iterations)} iterations. Consider set_precision('double')."
                )
        return x, SolveReport(solver=str(self), exit_code=0, aux=aux)
