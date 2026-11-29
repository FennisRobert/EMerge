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

from scipy.sparse import csr_matrix
import numpy as np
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
    
class CuDSSInterface(metaclass=Singleton):
    """the CuDSSInterface class implements the nvmath bindings and cupy
    control for EMerge.
    """
    AlgType = ReorderingAlg

    def __init__(self):
        self.A_cu = None
        self.b_cu = None
        self.x_cu = None
        self.A_cobj = None
        self.b_cobj = None
        self.x_cobj = None
        self.A_pattern = None

        self._handle = cudss.create()
        self._config = cudss.config_create()
        self._data = cudss.data_create(self._handle)

        self.MTYPE = cudss.MatrixType.GENERAL
        self.MVIEW = cudss.MatrixViewType.FULL
        self.RALG = ALG_NEST_DISS_METIS
        self.VTYPE = CudaDataType.CUDA_R_64F

        self._INDPTR = None
        self._ROW_START: int | None = None
        self._ROW_END: int | None = None
        self._IND = None
        self._VAL = None
        self._NNZ: int | None = None
        self._COMP: bool = True
        self._PRES: int = 2
        self._COL_IDS = None
        self._csym: bool = True
        self._GATHER = None
        self._GATHER64 = None
        self._A64 = None
        self._threads: int | None = None
        self._initialized = False
        self._factorized: bool = False  # the first numeric phase after ANALYSIS must be FACTORIZATION

        self._apply_reordering()

    def _apply_reordering(self) -> None:
        param = cudss.ConfigParam.REORDERING_ALG
        dtype = cudss.get_config_param_dtype(int(param))
        reorder_alg = np.array(self.RALG, dtype=dtype)

        cudss.config_set(
            self._config,
            int(param),
            reorder_alg.ctypes.data,
            reorder_alg.nbytes
        )

    def clear_memory(self):
        # TODO: Implement this
        pass
    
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

    def submit_matrix(self, A: csr_matrix):
        """Sets the given matrix (CSC or CSR) as the matrix to be solved.

        A complex symmetric matrix goes to cuDSS as its lower triangle, factorized as LDL^T. For a matrix with the
        pattern of the previous one (the next frequency of a sweep) only the values are copied to the GPU.

        Args:
            A (csr_matrix): The sparse matrix for the problem Ax=b
        """
        self.N = A.shape[0]
        self._COMP = bool(np.iscomplexobj(A))
        self.init_type()
        if not self.same_pattern(A):
            self._submit_pattern(A)
        values = cp.asarray(A.data)
        self._VAL = values[self._GATHER].astype(self.c_dtype)
        if self._A64 is not None:
            self._A64.data[...] = values[self._GATHER64]

    def same_pattern(self, A) -> bool:
        """Whether A has the sparsity pattern (and the precision and symmetry) of the submitted matrix."""
        p = self.A_pattern
        return (p is not None and p[:3] == (A.shape, self._PRES, self._csym)
                and np.array_equal(p[3], A.indptr) and np.array_equal(p[4], A.indices))

    def _submit_pattern(self, A):
        """Puts the row pointers and column indices of the factorized matrix on the GPU, with the positions of its
        values in A.data. In single precision also the full matrix in double precision, for the GMRES refinement."""
        fmt = cpsparse.csc_matrix if A.format == "csc" else cpsparse.csr_matrix
        # The values are the 1 based positions in A.data, so that no entry is an explicit zero
        pos = fmt((cp.arange(1, A.nnz + 1, dtype=cp.float64), cp.asarray(A.indices), cp.asarray(A.indptr)),
                  shape=A.shape).tocsr()
        pos.sort_indices()
        low = cpsparse.tril(pos, format="csr") if self._csym else pos
        low.sort_indices()
        self.MTYPE = cudss.MatrixType.SYMMETRIC if self._csym else cudss.MatrixType.GENERAL
        self.MVIEW = cudss.MatrixViewType.LOWER if self._csym else cudss.MatrixViewType.FULL
        self._GATHER = (low.data - 1).astype(cp.int64)
        self._INDPTR = cp.ascontiguousarray(low.indptr.astype(cp.int32))
        self._COL_IDS = cp.ascontiguousarray(low.indices.astype(cp.int32))
        self._NNZ = int(low.nnz)
        self._A64 = None
        if self._PRES == 1:
            self._GATHER64 = (pos.data - 1).astype(cp.int64)
            dtype = cp.complex128 if self._COMP else cp.float64
            self._A64 = cpsparse.csr_matrix((cp.empty(A.nnz, dtype=dtype), pos.indices, pos.indptr), shape=A.shape)
        self.A_pattern = (A.shape, self._PRES, self._csym, A.indptr.copy(), A.indices.copy())

    def submit_vector(self, b: np.ndarray):
        """Submits the dense vector b to be solved.

        Args:
            b (np.ndarray): The dense vector for the problem Ax=b
        """
        self.b_cu = cp.array(b).astype(self.c_dtype)
    
    def create_solvec(self):
        """Initializes a solution vector that the nvmath binding can access.
        """
        self.x_cu = cp.empty_like(self.b_cu)

    def _update_dss_data(self):
        """Updates the currently defined matrix data into the existing memory.ALG_AMD
        """
        cudss.matrix_set_values(self.A_cobj, _c_pointer(self._VAL))
        
    def _update_rhs_data(self):
        for obj in (self.b_cobj, self.x_cobj):
            if obj is not None:
                cudss.matrix_destroy(obj)
        self.b_cobj = cudss.matrix_create_dn(self.N, 1, self.N, _c_pointer(self.b_cu),
                                    int(self.VTYPE), int(cudss.Layout.COL_MAJOR))
        self.x_cobj = cudss.matrix_create_dn(self.N, 1, self.N, _c_pointer(self.x_cu),
                                    int(self.VTYPE), int(cudss.Layout.COL_MAJOR))

    def _create_dss_data(self):
        """Creates a new memory slot for the CSR matrix of the matrix A"""
        # Plain CSR: row_end is NULL (cuDSS >= 0.8 rejects separate row_start/row_end arrays).
        self.A_cobj = _matrix_create_csr(
            self.N,self.N,self._NNZ,
            _c_pointer(self._INDPTR),
            0,
            _c_pointer(self._COL_IDS),
            _c_pointer(self._VAL),
            int(INT32), 
            int(self.VTYPE),
            int(self.MTYPE),
            int(self.MVIEW),
            int(INDEX_BASE),
        )
        self.b_cobj = cudss.matrix_create_dn(self.N, 1, self.N, _c_pointer(self.b_cu),
                                    int(self.VTYPE), int(cudss.Layout.COL_MAJOR))

        self.x_cobj = cudss.matrix_create_dn(self.N, 1, self.N, _c_pointer(self.x_cu),
                                    int(self.VTYPE), int(cudss.Layout.COL_MAJOR))

    def symbolic(self, A: csr_matrix) -> np.ndarray:
        """Executes symbolic LU factorization of Ax=b starting 

        Args:
            A (csr_matrix): The input sparse matrix
            b (np.ndarray): The solution vector b

        Returns:
            np.ndarray: The solved vector
        """
        if self.A_cobj is not None:  # a new pattern: the analysis and factors of the old one go
            for obj in (self.A_cobj, self.b_cobj, self.x_cobj):
                cudss.matrix_destroy(obj)
            self.b_cobj = self.x_cobj = None
            cudss.data_destroy(self._handle, self._data)
            self._data = cudss.data_create(self._handle)
        self.submit_matrix(A)
        self.submit_vector(np.zeros((A.shape[0],), dtype=np.complex128))
        self.create_solvec()
        self._create_dss_data()
        self._symbolic()

    def numeric(self, A: csr_matrix | None) -> np.ndarray:
        """Executes numeric factorization of A.

        Args:
            A (csr_matrix): The input sparse matrix
            b (np.ndarray): The solution vector b

        Returns:
            np.ndarray: The solved vector
        """
        self.submit_matrix(A)
        self.submit_vector(np.zeros((A.shape[0],), dtype=np.complex128))
        self.create_solvec()
        self._update_dss_data()
        self._numeric(refactorize=self._factorized)
        self._factorized = True

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solves Ax=b only with a new b vector.

        Args:
            A (csr_matrix): The input sparse matrix
            b (np.ndarray): The solution vector b

        Returns:
            np.ndarray: The solved vector
        """
        self.submit_vector(b)
        self.create_solvec()
        self._update_rhs_data()
        return self._solve()

    def _symbolic(self):
        logger.trace('Executing symbolic factorization')
        self._factorized = False
        cudss.execute(self._handle, cudss.Phase.ANALYSIS, self._config, self._data, 
                      self.A_cobj, self.x_cobj, self.b_cobj)

    def _numeric(self, refactorize: bool = False):
        if refactorize:
            logger.trace('Refactoring matrix')
            phase = cudss.Phase.REFACTORIZATION
        else:
            phase = cudss.Phase.FACTORIZATION
        logger.trace('Executing numerical factorization')
        cudss.execute(self._handle, phase, self._config, self._data, 
                      self.A_cobj, self.x_cobj, self.b_cobj)
                      
    def _solve(self) -> np.ndarray:
        logger.trace('Solving matrix problem')
        cudss.execute(self._handle, cudss.Phase.SOLVE, self._config, self._data, 
                      self.A_cobj, self.x_cobj, self.b_cobj)
        cp.cuda.runtime.deviceSynchronize()
        x_host = cp.asnumpy(self.x_cu).ravel()
        return x_host

    def solve_device(self, v):
        """x = A^-1 v with the current factors, for a double precision vector v on the GPU. In single precision v is
        scaled to unit norm first, so that small residuals are solved as accurately as the right hand side."""
        scale = float(cp.linalg.norm(v)) if self._PRES == 1 else 1.0
        if scale == 0.0:
            return cp.zeros_like(v)
        self.submit_vector(v / scale)
        self.create_solvec()
        self._update_rhs_data()
        cudss.execute(self._handle, cudss.Phase.SOLVE, self._config, self._data,
                      self.A_cobj, self.x_cobj, self.b_cobj)
        return self.x_cu.astype(v.dtype).ravel() * scale

    def matvec(self, v):
        """A @ v in double precision (single precision factors only)."""
        return self._A64 @ v

    def set_host_threads(self, nthreads: int | None) -> None:
        """The CPU threads of the host side of the analysis (the reordering), through cuDSS's OpenMP threading
        layer (libcudss_mtlayer_gomp, shipped with the nvidia-cudss wheel). Without that library this is a no-op."""
        if (nthreads is None or nthreads == self._threads or not hasattr(cudss, "set_threading_layer")
                or not hasattr(cudss.ConfigParam, "HOST_NTHREADS")):
            return
        if self._threads is None:
            try:
                import nvidia  # the namespace package of the CUDA wheels
                libs = [hit for root in nvidia.__path__
                        for hit in glob.glob(os.path.join(root, "**", "*cudss_mtlayer*"), recursive=True)]
                cudss.set_threading_layer(self._handle, sorted(libs)[0])
            except Exception as e:
                logger.debug(f"cuDSS threading layer not loaded ({e}), the analysis stays single threaded.")
                self._threads = 0
                return
        elif self._threads == 0:
            return
        param = cudss.ConfigParam.HOST_NTHREADS
        value = np.array(nthreads, dtype=cudss.get_config_param_dtype(int(param)))
        cudss.config_set(self._config, int(param), value.ctypes.data, value.nbytes)
        self._threads = nthreads


def gmres_refine(matvec, precon, b, rtol: float = 1e-8, restart: int = 50, maxiter: int = 300):
    """Right preconditioned restarted GMRES in double precision, the single precision factors as preconditioner
    (GMRES based iterative refinement, Carson & Higham, SIAM J. Sci. Comput. 2018). Plain iterative refinement
    diverges on fine meshes, where the condition number approaches 1/eps of single precision; this does not.

    Args:
        matvec: x -> A @ x in double precision (GPU vectors)
        precon: r -> M^-1 r with the single precision factors
        b (cp.ndarray): The right hand side on the GPU
        rtol (float): The relative residual ||b - A x|| / ||b|| to reach
        restart (int): The Krylov basis size before a restart
        maxiter (int): The maximum number of iterations

    Returns:
        tuple: (x, iterations, relative residual)
    """
    nb = float(cp.linalg.norm(b))
    if nb == 0.0:
        return cp.zeros_like(b), 0, 0.0
    x = precon(b)
    r = b - matvec(x)
    beta = float(cp.linalg.norm(r))
    its = 0
    while beta / nb > rtol and its < maxiter:
        m = min(restart, maxiter - its)
        V = cp.empty((m + 1, b.shape[0]), dtype=b.dtype)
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
            # Complex Givens rotations G = [[conj(c), conj(s)], [-s, c]], mapping (a, b) to (|(a, b)|, 0)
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
        self.fact_symb: bool = False
        self.fact_numb: bool = False
        self._csym: bool = True
        self.precision: Literal['auto', 'single', 'double'] = 'auto'
        self.refine_rtol: float | None = 1e-8
        self.refine_maxiter: int = 300
        self.refine_restart: int = 50
        self.nthreads: int | None = None

    def set_precision(self, precision: Literal['auto', 'single', 'double'] = 'auto') -> None:
        """Sets the floating point precision of the cuDSS solve.

        'auto' (default) checks the GPU: many consumer and workstation cards run double precision at
        only 1/32 or 1/64 of the single precision rate, in which case single precision is used and a
        warning is given. 'double' always uses double precision, 'single' always single precision.
        Single precision is faster on such GPUs. Its solutions are refined to double precision accuracy with
        GMRES (see set_refinement).
        """
        if precision not in ('auto', 'single', 'double'):
            raise ValueError(f"precision must be 'auto', 'single' or 'double', not {precision!r}")
        self.precision = precision
        if self._cudss is not None:
            self._cudss._PRES = self._choose_precision()

    def set_refinement(self, rtol: float | None = 1e-8, maxiter: int = 300, restart: int = 50) -> SolverCuDSS:
        """Sets the GMRES refinement of single precision solves: GMRES in double precision, with the single
        precision factors as preconditioner, until ||b - A x|| / ||b|| < rtol.

        Args:
            rtol (float | None, optional): The relative residual to reach. None turns the refinement off (the bare
                single precision solution). Defaults to 1e-8.
            maxiter (int, optional): The maximum number of iterations per right hand side. Defaults to 300.
            restart (int, optional): The Krylov basis size before a restart. Defaults to 50.
        """
        self.refine_rtol = rtol
        self.refine_maxiter = int(maxiter)
        self.refine_restart = int(restart)
        return self

    def set_nthreads(self, nthreads: int | None) -> SolverCuDSS:
        """Sets the CPU threads of the host side of cuDSS's analysis (the reordering)."""
        self.nthreads = nthreads
        return self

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
            logger.warning(
                f"GPU '{name}' runs double precision at 1/{ratio} of single precision speed. cuDSS will use "
                "single precision, which is faster, and refine the solutions with GMRES. To force double precision use "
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
        self.fact_symb = False
        self.fact_numb = False
        if self._cudss is not None:
            self._cudss.clear_memory()

    def solve(self, A, b, precon, id: int = -1):
        logger.info(f"{_pfx(self.pre, id)} Calling cuDSS Solver")

        self._cudss.set_host_threads(self.nthreads)
        if self.fact_symb is False or not self._cudss.same_pattern(A):
            logger.trace(f"{_pfx(self.pre, id)} Starting from symbollic factorization.")
            x = self._cudss.symbolic(A)
            self.fact_symb = True

        logger.trace(f"{_pfx(self.pre, id)} Starting from numeric factorization.")
        x = self._cudss.numeric(A)
        logger.trace(f"{_pfx(self.pre, id)} Solving linear system.")
        x = np.zeros_like(b)
        refine = self._cudss._PRES == 1 and self.refine_rtol is not None
        aux = {}
        for i in range(b.shape[1]):
            if refine:
                bi = cp.asarray(b[:, i]).astype(cp.complex128 if self._cudss._COMP else cp.float64)
                xi, its, res = gmres_refine(self._cudss.matvec, self._cudss.solve_device, bi, self.refine_rtol,
                                            self.refine_restart, self.refine_maxiter)
                x[:, i] = cp.asnumpy(xi)
                aux[f"gmres_{i}"] = f"{its} iterations, residual {res:.1e}"
                if res > self.refine_rtol:
                    logger.warning(f"{_pfx(self.pre, id)} GMRES refinement stopped at a relative residual of "
                                   f"{res:.1e} after {its} iterations. Consider set_precision('double').")
            else:
                x[:, i] = self._cudss.solve(b[:, i])

        return x, SolveReport(solver=str(self), exit_code=0, aux=aux)
