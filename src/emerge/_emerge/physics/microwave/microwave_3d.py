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

# Last Cleanup: 2026-08-19 (deduplication pass)
from ..._global import _GlobalHandler
from ...mesher import Mesher
from ...mesh3d import Mesh3D
from ...coord import Line
from ...geometry import GeoSurface, GeoVolume
from ...elements.femdata import FEMBasis
from ...elements.nedelec2 import Nedelec2
from ...elements.dofsets import DoFSet, ElementSpace
from ...solveroutine import SolveRoutine, AutomaticRoutine
from ... import threads as _threads
from ...system import _called_from_main_function
from ...bc import Periodic
from ...curvature import CurvedGeometry
from ...selection import FaceSelection
from ...settings import Settings
from ...simstate import SimState
from ...const import C0
from ...attributes import PhysicalAttribute, FiniteThickness, SurfaceRoughness, MetalCoating, WavePortAttribute, LumpedElementAttribute, LumpedPortAttribute, VoidAttribute
from ..material_assignment import MaterialAssignment
from ..physics_generic import GenericPhysics3D

from .bcs.boundary_condition_set import MWBoundaryConditionSet
from .bcs.boundary_conditions import PEC, AbsorbingBoundary, LumpedElement, ScatteredField, ThinConductor
from .bcs.port_bcs import ModalPort, LumpedPort, PortBC, WavePort, UserDefinedPort, FloquetPort, BoundaryConditionError
from .bcs.port_bcs import _inner_product
from .bcs.portmode import PortMode
from .bcs.mode_gauge import GAUGE_QUALITY_WARNING, canonical_mode_factor, port_face_quadrature

from .microwave_data import MWData
from .adaptive_mesh import FaceResidualData
from .adaptive_sweep import AdaptiveFrequencySampler
from .assembly.assembler import Assembler
from .port_functions import compute_avg_power_flux, compute_port_power_flux, compute_cross_power_flux, compute_modal_power_flux
from .simjob import SimJob, CNOSDDSimJob

from emsutil import Material
from concurrent.futures import ThreadPoolExecutor
from loguru import logger
from typing import Callable, Literal, Any
from contextlib import nullcontext
from functools import partial
import multiprocessing as mp
from itertools import product
import numpy as np
import threading
import time
from collections import Counter, defaultdict
import psutil


# [Written by Claude]
def _reuse_last_evaluation(fieldf: Callable) -> Callable:
    """Wraps a field function so a call at the same points as the previous call returns the previous result."""
    last: list = [None, None]

    def wrapped(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        pts = last[0]
        if pts is not None and pts[0].shape == np.shape(x) and all(np.array_equal(a, b) for a, b in zip(pts, (x, y, z))):
            return last[1]
        result = fieldf(x, y, z)
        last[0], last[1] = (np.array(x, copy=True), np.array(y, copy=True), np.array(z, copy=True)), result
        return result

    return wrapped


class SimulationError(Exception):
    pass


############################################################
#                        COCG SOLVER                       #
############################################################
from scipy.sparse.linalg import gmres, lgmres, gcrotmk, bicgstab, tfqmr, qmr

SolverName = Literal['gmres', 'lgmres', 'gcrotmk', 'bicgstab', 'tfqmr', 'qmr']


############################################################
#                      KRYLOV SOLVERS                     #
############################################################

def _solve_krylov(
    op,
    c: np.ndarray,
    solver: SolverName = 'gmres',
    x0: np.ndarray | None = None,
    rtol: float = 1e-8,
    maxiter: int = 200,
    restart: int = 30,
    logger_=logger,
):
    iters = {'n': 0}

    def cb(res):
        iters['n'] += 1
        if isinstance(res, np.ndarray):
            logger_.debug(f' - {solver} iter {iters["n"]}: |x_k| = {np.linalg.norm(res):.6e} (not a residual)')
        else:
            logger_.debug(f' - {solver} iter {iters["n"]}: residual = {res:.6e}')
    t0 = time.time()

    if solver == 'gmres':
        result = gmres(op, c, x0=x0, restart=restart, maxiter=maxiter,
                        rtol=rtol, callback=cb, callback_type='pr_norm')
    elif solver == 'lgmres':
        result = lgmres(op, c, x0=x0, maxiter=maxiter, rtol=rtol, callback=cb)
    elif solver == 'gcrotmk':
        result = gcrotmk(op, c, x0=x0, maxiter=maxiter, rtol=rtol, callback=cb)
    elif solver == 'bicgstab':
        result = bicgstab(op, c, x0=x0, maxiter=maxiter, rtol=rtol, callback=cb)
    elif solver == 'tfqmr':
        result = tfqmr(op, c, x0=x0, maxiter=maxiter, rtol=rtol, callback=cb)
    elif solver == 'qmr':
        from scipy.sparse.linalg import LinearOperator
        qmr_op = LinearOperator(op.shape, matvec=op.matvec, rmatvec=op.matvec, dtype=op.dtype)
        result = qmr(qmr_op, c, x0=x0, maxiter=maxiter, rtol=rtol, callback=cb)
    else:
        raise ValueError(f"Unknown solver: {solver!r}")

    elapsed = time.time() - t0
    x, info = result
    logger_.info(
        f'{solver}: {iters["n"]} iterations, {elapsed:.3f}s total '
        f'({1000 * elapsed / max(iters["n"], 1):.2f}ms/iter), info={info}'
    )

    return x, info, elapsed
############################################################
#                 MULTI PROCESSING FUNCTION                #
############################################################


_worker_routine: SolveRoutine | None = None


def _init_worker_threads(nthreads: int | None) -> None:
    """Applies the parent's em.set_threads() count in a worker process."""
    if nthreads is not None:
        _threads.set_threads(nthreads)


def run_job_multi(job: SimJob, nthreads: int | None = None, device: str = "CPU") -> SimJob:
    """The job launcher for Multi-Processing environements

    The solve routine (and the solver objects it owns, e.g. SolverSuperLU's
    cached METIS ordering) is built once per worker process and reused across
    jobs, instead of being rebuilt from scratch for every job - mirroring the
    thread-local caching used by the multi-threaded dispatch path.

    Args:
        job (SimJob): The Simulation Job
        nthreads (int | None, optional): The preferred number of CPU threads of the solver. Defaults to None.
        device (str, optional): The device of the parent's solve routine (set_device). Defaults to "CPU".

    Returns:
        SimJob: The solved SimJob
    """
    global _worker_routine
    if _worker_routine is None:
        nr = int(mp.current_process().name.split("-")[1])
        _worker_routine = AutomaticRoutine()._configure_routine("MP", proc_nr=nr)
    _worker_routine._set_device(device)
    A, bmat, ids, aux = job.get_Ab()
    solution, report = _worker_routine.solve(
        A, bmat, ids, matrix_type=job.mtype, id=job.id, precon_dataset=job._precon, k0=job.k0, nthreads=nthreads
    )
    report.add(**aux)
    job.submit_solution(solution, report)
    return job


############################################################
#                     RAM MEMORY CHECK                    #
############################################################


def _check_ram(ntets: int, njobs: int, parallel: bool) -> None:
    """Checks if sufficient RAM is available."""
    available = psutil.virtual_memory().available / (1024**3)

    if not parallel:
        njobs = 1

    req_low = float(ntets * 0.17 * njobs / 1024)
    req_mid = float(ntets * 0.25 * njobs / 1024)
    req_high = float(ntets * 0.40 * njobs / 1024)

    logger.debug(f"Available RAM: {available:.2f}GB")
    logger.debug(
        f"Required RAM: (low: {req_low:.2f}GB, nom: {req_mid:.2f}GB, high: {req_high:.2f}GB)"
    )

    if available < req_low:
        raise RuntimeError(
            f"Not enough free RAM detected ({available:.1f}GB), at least {req_low:.1f}GB Required. Potential swap memory not included. You can reduce the number of parallel solvers or disable this check by changing model.settings.check_ram=False."
        )
    if available < req_mid:
        raise RuntimeError(
            f"Not enough free RAM detected ({available:.1f}GB),  around {req_mid:.1f}GB Required. Potential swap memory not included. You can reduce the number of parallel solvers or disable this check by changing model.settings.check_ram=False."
        )
    if available < req_high:
        logger.warning(
            f"Low free RAM detected ({available:.1f}GB), up to {req_high:.1f}GB could be Required. You can reduce the number of parallel solvers or disable this check by changing model.settings.check_ram=False."
        )


def _dimstring(data: list[float] | np.ndarray) -> str:
    """A String formatter for dimensions in millimeters

    Args:
        data (list[float]): The list of floating point dimensions

    Returns:
        str: The formatted string
    """
    return "(" + ", ".join([f"{x * 1000:.1f}mm" for x in data]) + ")"


def _format_freq(freq: float) -> str:
    units = ["Hz", "kHz", "MHz", "GHz", "THz"]

    # Handle zero to avoid math domain errors with log
    if freq == 0:
        return "0.00 Hz"

    # Calculate index using log base 1000: floor(log10(abs(freq)) / 3)
    # This determines how many "groups of three zeros" are in the number
    i = int(np.floor(np.log10(abs(freq)) / 3))

    # Clamp index between 0 (Hz) and the last available unit (THz)
    i = max(0, min(i, len(units) - 1))

    scaled_freq = freq / (1000.0**i)
    return f"{scaled_freq:.2f} {units[i]}"


def shortest_path(xyz1: np.ndarray, xyz2: np.ndarray, Npts: int) -> np.ndarray:
    """Finds the shortest path between two sets of points

    Args:
        xyz1 (np.ndarray): _description_
        xyz2 (np.ndarray): _description_
        Npts (int): _description_

    Returns:
        np.ndarray: _description_
    """
    # Compute pairwise distances (N1 x N2)
    diffs = xyz1[:, :, np.newaxis] - xyz2[:, np.newaxis, :]
    dists = np.linalg.norm(diffs, axis=0)  # shape (N1, N2)

    # Find indices of closest pair
    i1, i2 = np.unravel_index(np.argmin(dists), dists.shape)
    p1 = xyz1[:, i1]
    p2 = xyz2[:, i2]

    # Interpolate linearly between p1 and p2
    t = np.linspace(0, 1, Npts)
    path = (1 - t) * p1[:, np.newaxis] + t * p2[:, np.newaxis]

    return path


# [Written by Claude]
def centre_voltage_path(mesh: "Mesh3D", itri_port: np.ndarray, island1: list[int], island2: list[int],
                        rel_tol: float = 0.02, nsub: int = 8) -> np.ndarray:
    """The voltage path between two port conductors: from the middle of the side of conductor 1 that faces
    conductor 2 straight to the nearest point of conductor 2 (for a microstrip: from the middle of the trace down to
    the ground). The plain shortest path between the conductor nodes starts at an arbitrary node of that side,
    often at the edge of the trace, where the field is singular, and its voltage depends on the mesh.

    Args:
        mesh (Mesh3D): The mesh
        itri_port (np.ndarray): The triangles of the port face
        island1 (list[int]): The nodes of conductor 1 (the start, positive)
        island2 (list[int]): The nodes of conductor 2
        rel_tol (float): Points of conductor 1 within (1 + rel_tol) of the smallest distance face conductor 2
        nsub (int): Points per conductor edge

    Returns:
        np.ndarray: The start and end point of the path, shape (3, 2)
    """
    from scipy.spatial import cKDTree

    edges = np.unique(mesh.tri_to_edge[:, np.asarray(itri_port)].ravel())

    def sample(island: list[int], n: int = nsub) -> np.ndarray:
        nodes = set(int(n) for n in island)
        e = [i for i in edges if int(mesh.edges[0, i]) in nodes and int(mesh.edges[1, i]) in nodes]
        if not e:
            return mesh.nodes[:, list(nodes)]
        a, b = mesh.nodes[:, mesh.edges[0, e]], mesh.nodes[:, mesh.edges[1, e]]
        t = np.linspace(0, 1, n + 1)
        return (a[:, :, None] * (1 - t) + b[:, :, None] * t).reshape(3, -1)

    p1, p2 = sample(island1), sample(island2, 4 * nsub)
    tree2 = cKDTree(p2.T)
    d, _ = tree2.query(p1.T)
    facing = p1[:, d <= d.min() * (1 + rel_tol) + 1e-15]
    centre = facing.mean(axis=1, keepdims=True)
    start = facing[:, np.argmin(np.linalg.norm(facing - centre, axis=0))]
    _, i2 = tree2.query(start)
    return np.stack([start, p2[:, i2]], axis=1)


def construct_pec_contour(
    mesh: "Mesh3D",
    surface_tri_ids: np.ndarray,
    pec_vertices: set[int],
    normal_vector: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """Constructs a closed contour around a pec island

    Args:
        mesh (Mesh3D): The mesh data
        surface_tri_ids (np.ndarray): A list of surface triangle indices for the port boundary
        pec_vertices (set[int]): A list of vertices inside the PEC island
        normal_vector (np.ndarray): A vector normal to the boundary
        alpha (float, optional): The relative distance from PEC vertex to edge. Defaults to 0.2.

    Returns:
        np.ndarray: _description_
    """
    normal_vector = np.asarray(normal_vector, dtype=float)
    normal_vector = normal_vector / np.linalg.norm(normal_vector)

    tris = mesh.tris
    nodes = mesh.nodes

    patch_tri_indices = []
    for j in surface_tri_ids:
        v0, v1, v2 = int(tris[0, j]), int(tris[1, j]), int(tris[2, j])
        if v0 in pec_vertices or v1 in pec_vertices or v2 in pec_vertices:
            patch_tri_indices.append(j)

    if not patch_tri_indices:
        raise ValueError(
            f"No patch triangles found. {len(pec_vertices)} PEC vertices, "
            f"{len(surface_tri_ids)} surface triangles."
        )

    edge_to_tris = defaultdict(list)
    for j in patch_tri_indices:
        v0, v1, v2 = int(tris[0, j]), int(tris[1, j]), int(tris[2, j])
        verts = (v0, v1, v2)
        for k in range(3):
            va, vb = verts[k], verts[(k + 1) % 3]
            edge_key = (min(va, vb), max(va, vb))
            edge_to_tris[edge_key].append(j)

    boundary_edges = []
    edge_to_patch_tri = {}
    for edge_key, patch_tris_list in edge_to_tris.items():
        if len(patch_tris_list) == 1:
            boundary_edges.append(edge_key)
            edge_to_patch_tri[edge_key] = patch_tris_list[0]

    if not boundary_edges:
        raise ValueError(
            f"No boundary edges. Patch has {len(patch_tri_indices)} triangles."
        )

    vert_to_edges = defaultdict(list)
    for edge_key in boundary_edges:
        vert_to_edges[edge_key[0]].append(edge_key)
        vert_to_edges[edge_key[1]].append(edge_key)

    used = set()
    start_edge = boundary_edges[0]
    used.add(start_edge)
    ordered_edges = [start_edge]

    current_vertex = start_edge[1]
    start_vertex = start_edge[0]

    while current_vertex != start_vertex:
        neighbors = vert_to_edges[current_vertex]
        next_edge = None
        for e in neighbors:
            if e not in used:
                next_edge = e
                break
        if next_edge is None:
            break
        used.add(next_edge)
        ordered_edges.append(next_edge)
        if next_edge[0] == current_vertex:
            current_vertex = next_edge[1]
        else:
            current_vertex = next_edge[0]

    if len(ordered_edges) < 3:
        raise ValueError(f"Contour has only {len(ordered_edges)} edges.")

    contour_points = np.empty((3, len(ordered_edges)))
    for i, edge_key in enumerate(ordered_edges):
        tri_idx = edge_to_patch_tri[edge_key]
        tri_verts = [
            int(tris[0, tri_idx]),
            int(tris[1, tri_idx]),
            int(tris[2, tri_idx]),
        ]

        pec_verts = [v for v in tri_verts if v in pec_vertices]
        non_pec_verts = [v for v in tri_verts if v not in pec_vertices]
        n_pec = len(pec_verts)

        if n_pec == 1:
            P = nodes[:, pec_verts[0]]
            A = nodes[:, non_pec_verts[0]]
            B = nodes[:, non_pec_verts[1]]
            pa = P + alpha * (A - P)
            pb = P + alpha * (B - P)
            contour_points[:, i] = 0.5 * (pa + pb)

        elif n_pec == 2:
            A = nodes[:, pec_verts[0]]
            B = nodes[:, pec_verts[1]]
            Q = nodes[:, non_pec_verts[0]]
            pec_mid = 0.5 * (A + B)
            contour_points[:, i] = pec_mid + alpha * (Q - pec_mid)

        else:
            contour_points[:, i] = (
                nodes[:, tri_verts[0]] + nodes[:, tri_verts[1]] + nodes[:, tri_verts[2]]
            ) / 3.0

    center = contour_points.mean(axis=1, keepdims=True)
    rel = contour_points - center
    n_pts = contour_points.shape[1]
    signed_area = 0.0
    for i in range(n_pts):
        j = (i + 1) % n_pts
        cross = np.cross(rel[:, i], rel[:, j])
        signed_area += np.dot(cross, normal_vector)

    if signed_area > 0:
        contour_points = contour_points[:, ::-1]

    contour_points = np.hstack([contour_points, contour_points[:, 0:1]])
    return contour_points


############################################################
#                      MICROWAVE CLASS                     #
############################################################
"""
The Microwave class is quite verbose and contains a lot of large business logic.

"""


class Microwave3D(GenericPhysics3D):
    """The Electrodynamics time harmonic physics class.

    This class contains all physics dependent features to perform EM simuation in the time-harmonic
    formulation.

    Args:
        state (SimState): The simulation state
        mesher (Mesher): The mesher
        settings (Settings): The simulation settings
        order (int, optional): The discretization order. Defaults to 2.
    """

    def __init__(
        self, state: SimState, mesher: Mesher, settings: Settings, order: int = 2
    ):

        self._settings: Settings = settings

        self.frequencies: list[float] = []
        self.current_frequency = 0

        self.dofset: DoFSet = ElementSpace.SECOND_MIXED_VOLAKIS.get_set()

        self.resolution: float = (
            0.33  # Resolution of the mesh as the fraction of the wavelength
        )

        self.mesher: Mesher = mesher  # A reference to the Mesher object
        self._state: SimState = state  # A reference to the Simulation stat object

        self.assembler: Assembler = Assembler(self._settings)  # The assembler class
        self.bc: MWBoundaryConditionSet = MWBoundaryConditionSet(
            None
        )  # The boundary condition set class.
        self.basis: Nedelec2 | None = None  # The Basis function class

        self.solveroutine: SolveRoutine = AutomaticRoutine()

        self.cache_matrices: bool = True

        self.mat_assy: MaterialAssignment | None = None

        self.solve_method: Literal['iterative','direct'] = 'direct'
        ## States
        self._default_bcs_initialized: bool = False
        self._bc_data_initialized = False
        self._simstart: float = 0.0
        self._simend: float = 0.0
        self._container: dict[str, Any] = dict()
        self._completed: bool = False

    ############################################################
    #                          PROPERTIES                     #
    ############################################################

    @property
    def _params(self) -> dict[str, float]:
        """Returns a dict of string->float values of the current parameter sweep
        variation set. Needed when storing the simulation solution to a specific point

        """
        return self._state.params

    @property
    def _iterative(self) -> bool:
        """ If iterative solvers are to be used"""
        return self.solve_method == 'iterative'

    @property
    def _direct(self) -> bool:
        """ If direct solvers are to be used"""
        return self.solve_method == 'direct'

        
    @property
    def mesh(self) -> Mesh3D:
        """A shorthand alias for the Mesh. May be removed at some point"""
        return self._state.mesh

    @property
    def data(self) -> MWData:
        """A shorthand alias for the Microwave simulation data. May be removed at some point"""
        return self._state.data.mw

    def reset(self, _reset_bc: bool = True):
        """Resets the Boundary condition and Microwave physics state

        Resets the Finite element basis definition, solveroutine settings and assembler settings.
        Optionally also resets the boundary conditions.

        Args:
            _reset_bc (bool, optional): If the boundary conditions should be reset. Defaults to True.
        """
        if _reset_bc:
            logger.info('Clearning Microwave boundaryconditions.')
            self.bc = MWBoundaryConditionSet(None)
            self._default_bcs_initialized = False
            self._bc_data_initialized = False
        else:
            logger.info('Reset boundary condition states.')
            for bc in self.bc.oftype(ModalPort):
                bc.reset()

        self.mat_assy = None

        self.basis: FEMBasis = None
        self.solveroutine.reset()
        self.assembler.reset_cache()

    @property
    def nports(self) -> int:
        """The number of ports in the physics.

        Returns:
            int: The number of ports
        """
        return self.bc.count(PortBC)

    def ports(self) -> list[PortBC]:
        """A list of all port boundary conditions.

        Returns:
            list[PortBC]: A list of all port boundary conditions
        """
        return sorted(self.bc.oftype(PortBC), key=lambda x: x.number)  # type: ignore

    ############################################################
    #                            SETTERS                       #
    ############################################################
    def set_method(self, method: Literal['iterative','direct']) -> None:
        """Configure the use of an iterative or direct solver. (Iterative is experimental with CORVID)

        Args:
            method (Literal[&#39;iterative&#39;,&#39;direct&#39;]): _description_
        """
        self.solve_method = method
        
    def set_basis_space(self,
                    element_order: Literal[1,2] = 2,
                    complete: bool = False,
                    elementspace: ElementSpace | None = None,
                    dof_set: DoFSet | None = None) -> None:
        """Define the finite element basis order or element space.

        Choices for order that are supported are:
         1 - First order
         2 - Second order (Anders and Volakis by default)

        Complete:
         False - Use Mixed Order basis functions. 20 total. Best for most applications
         True - Use a Complete Order basis functions. 30 total. Slower but better for models with strong
                gradient fields usually associated with fringe fields of capacitors. Examples of models
                that benefit are Patch antennas and Capacitive waveguide irises.

        Args:
            element_order (Literal[1,2]): The order of basis functions
            complete (bool, optional): If complete over mixed set of basis function is to be used. Defaults to False.
            elementspace (ElementSpace | None, optional): Manually specify the ElementSpace. Defaults to None.
            dof_set (DoFSet | None, optional): A user defined DoF set.
        """
        if dof_set is not None:
            self.dofset = dof_set
            return
        
        if elementspace is not None:
            self.dofset = elementspace.get_set()
            return

        if element_order == 1:
            if complete:
                self.dofset = ElementSpace.FIRST_ORDER_COMPLETE.get_set()
            else:
                self.dofset = ElementSpace.FIRST_ORDER_MIXED.get_set()
        elif element_order == 2:
            if complete:
                self.dofset = ElementSpace.SECOND_COMPLETE_VOLAKIS.get_set()
            else:
                self.dofset = ElementSpace.SECOND_MIXED_VOLAKIS.get_set()

    def set_frequency(self, frequency: float | list[float] | np.ndarray) -> None:
        """Define the frequencies for the frequency sweep

        Args:
            frequency (float | list[float] | np.ndarray): The frequency points.
        """
        logger.info(f"Setting frequency as {frequency}Hz.")
        if isinstance(frequency, (tuple, list, np.ndarray)):
            self.frequencies = list(frequency)
        else:
            self.frequencies = [frequency]

        self.mesher.max_size = self.resolution * 299792458 / max(self.frequencies)
        self.mesher.min_size = 0.1 * self.mesher.max_size

        logger.debug(
            f"Setting global mesh size range to: {self.mesher.min_size * 1000:.3f}mm - {self.mesher.max_size * 1000:.3f}mm"
        )

    set_frequencies = set_frequency

    def set_frequency_range(self, fmin: float, fmax: float, Npoints: int) -> None:
        """Set the frequency range using the np.linspace syntax

        Args:
            fmin (float): The starting frequency
            fmax (float): The ending frequency
            Npoints (int): The number of points
        """
        self.set_frequency(np.linspace(fmin, fmax, Npoints))

    def set_resolution(self, resolution: float) -> None:
        """Define the simulation resolution as the fraction of the wavelength.

        To define the wavelength as ¼λ, call .set_resolution(0.25)

        Args:
            resolution (float): The desired wavelength fraction.

        """
        if resolution > 0.5:
            logger.warning(
                "Resolutions greater than 0.5 cannot yield accurate results, capping resolution to 0.4"
            )
            resolution = 0.4
        elif resolution > 0.334:
            logger.warning("A resolution greater than 0.33 may cause accuracy issues.")

        self.resolution = resolution
        logger.trace(f"Resolution set to {self.resolution}")

    def get_discretizer(self) -> Callable:
        """Returns a discretizer function that defines the maximum mesh size.

        Returns:
            Callable: The discretizer function
        """

        def disc(material: Material):
            fmax = max(self.frequencies)
            neff = np.max(np.real(np.asarray(material.neff(fmax))))
            return 299792458 / (fmax * neff)

        return disc

    def _initialize_field(self):
        """Initializes the physics basis to the correct FEMBasis object.

        Currently it defaults to Nedelec2. Mixed basis are used for modal analysis.
        This function does not have to be called by the user. Its automatically invoked.
        """
        if self.basis is not None:
            return
        logger.info(f'Using {self.dofset} basis functions.')
        self.basis = Nedelec2(self.mesh, self.dofset)

    ############################################################
    #                        PRIVATE METHODS                   #
    ############################################################

    def _get_frequency_groups(self, n_groups: int) -> list[list[float]]:
        """Returns the simulation frequencies in groups of n_groups frequency points.
        Used by the solve functions to bundle frequencies to be pre-assembled before solving.

        Args:
            n_groups (int): The number of frequencies per group.

        Returns:
            list[list[float]]: A list of List of simulation frequencies
        """
        freq_groups: list[list[float]] = []

        if n_groups == -1:
            freq_groups = [self.frequencies]
        else:
            n = n_groups
            freq_groups = [
                self.frequencies[i : i + n] for i in range(0, len(self.frequencies), n)
            ]

        return freq_groups

    def _check_frequency_sanity(self) -> None:
        """Warns about frequency lists that look like unit mistakes or that
        may cause slow simulations. Shared by every solve entry point that
        iterates self.frequencies.
        """
        if len(self.frequencies) > 200:
            _GlobalHandler.active().debugcollector.add_report(
                f"More than 200 frequency points are detected ({len(self.frequencies)}). This may cause slow simulations. Consider using Vector Fitting to subsample S-parameters."
            )
        if min(self.frequencies) < 1e6:
            _GlobalHandler.active().debugcollector.add_report(
                f"A frequency smaller than 1MHz has been detected ({min(self.frequencies)} Hz). Perhaps you forgot to include usints like 1e6 for MHz etc."
            )
        if max(self.frequencies) > 1e12:
            _GlobalHandler.active().debugcollector.add_report(
                f"A frequency greater than THz has been detected ({min(self.frequencies)} Hz). Perhaps you double counted frequency units like twice 1e6 for MHz etc."
            )

    def _autogenerate_bcs(self) -> None:
        """Initializes the boundary conditions to set PEC as all exterior boundaries."""
        if self._default_bcs_initialized:
            return

        logger.info("  Generating default boundary conditions.")

        # These tags are all faces that actually terminate the simulation domain.
        external_tags = self.mesher.domain_boundary_face_tags

        # Assign PEC to all unassigned external boundaries.
        external_tags = [tag for tag in external_tags if tag not in self.bc.assigned(2)]

        if len(external_tags) > 0:
            self.bc.no_overwrite().PEC(FaceSelection(external_tags))

        if self.mesher.periodic_cell is not None:
            self.mesher.periodic_cell.generate_bcs()
            for bc in self.mesher.periodic_cell.bcs:
                self.bc.assign(bc)

        # Assign SurfaceImpedance to all conducting volume_boundaries
        material_map = defaultdict(set)

        for geometry in self._state.all2d:

            # Thin Condutor from PCB Traces
            if geometry.properties.get_attr(Material, 'name')=='PEC':
                self.bc.no_overwrite().PEC(geometry.selection)
                continue

            if geometry.properties.get_attr(Material, 'cond.value', default=0.0) > self.assembler.settings.mw_3d_surfimplim:
                surface_roughness = geometry.properties.get_value(SurfaceRoughness, 0.0)
                thickness = geometry.properties.get_value(FiniteThickness, 1.0)

                tags_ext = [tag for tag in geometry.tags if tag in external_tags]
                tags_int = [tag for tag in geometry.tags if tag not in external_tags]

                if len(tags_ext) > 0:
                    self.bc.no_overwrite().SurfaceImpedance(
                        FaceSelection(tags_ext), geometry.material, thickness=thickness, surface_roughness=surface_roughness
                    )
                if len(tags_int) > 0:
                    self.bc.no_overwrite().ThinConductor(
                        FaceSelection(tags_int), geometry.material, thickness=thickness, surface_roughness=surface_roughness
                    )
                for attr in geometry.properties:
                    logger.info(f'   - {attr}')

            if wpattr := geometry.properties.get(WavePortAttribute):
                modal_port = self.bc.ModalPort(geometry, wpattr.port_number, modetype=wpattr.mode_type,
                                               assume_homogeneous=getattr(wpattr, 'assume_homogeneous', False),
                                               target_neff=getattr(wpattr, 'target_neff', None))
                # [Written by Claude] The trace of a PCB port is its positive terminal (_find_two_pec_islands)
                modal_port._signal_point = getattr(wpattr, 'signal_point', None)
                for attr in geometry.properties:
                    logger.info(f'   - {attr}')

            if wpattr := geometry.properties.get(LumpedPortAttribute):
                self.bc.LumpedPort(geometry, wpattr.port_number, width=wpattr.width, height=wpattr.height, direction=wpattr.direction, Z0=wpattr.z0)
                for attr in geometry.properties:
                    logger.info(f'   - {attr}')

            if wpattr := geometry.properties.get(LumpedElementAttribute):
                self.bc.LumpedElement(geometry, wpattr.impedance_function, width=wpattr.width, height=wpattr.height)
                for attr in geometry.properties:
                                    logger.info(f'   - {attr}')

        for geometry in self._state.all3d:
            material = geometry.material
            if material.cond.value > self.assembler.settings.mw_3d_surfimplim and material.name != 'PEC':
                for attr in geometry.properties:
                    logger.info(f'   - {attr}')
                thickness = geometry.properties.get_value(FiniteThickness, 1.0)
                surface_roughness = geometry.properties.get_value(SurfaceRoughness, 0.0)

                self.bc.no_overwrite().SurfaceImpedance(geometry.boundary(), material=material)
                material_map[material].update(set(geometry.boundary().tags))

            if wpattr := geometry.properties.get(VoidAttribute):
                self.bc.no_overwrite().Void(geometry)
                self.bc.no_overwrite().PEC(geometry.boundary())

        for material, assignment in material_map.items():
            self.bc.no_overwrite().SurfaceImpedance(FaceSelection(list(assignment)), material=material)

        self._default_bcs_initialized = True

    def _initialize_bc_data(self):
        """Initializes auxilliary required boundary condition information before running simulations."""
        if not self._bc_data_initialized:
            logger.debug("(Microwave) Initializing boundary condition data")

            self._autogenerate_bcs()
            # Removes non-assigned boundary conditions.
            # This happens for example if the initial boundary PEC gets overwritten.
            self.bc.cleanup()

            for port in self.bc.oftype(LumpedPort):
                self._define_lumped_port_integration_points(port)

            self.bc._selections_post_boolean_fragment()

            self._bc_data_initialized = True

        # Thin conductor DOF split. This belongs to the basis, which is rebuilt for every new mesh
        # (e.g. after an adaptive mesh refinement pass), so it is not part of the one-time setup above.
        thin_conductor_bcs = self.bc.oftype(ThinConductor)
        if len(thin_conductor_bcs) > 0 and not getattr(self.basis, "_partitioned", False):
            logger.debug("Processing thin conductors")
            self.basis.partition_dof([x.tags for x in thin_conductor_bcs])
            self.basis._partitioned = True

        self._initialize_curved_elements()

    # [Written by Claude]
    def _initialize_curved_elements(self) -> None:
        """Selects the curved elements: those on curved faces where the field sees the exact shape, i.e. with a
        boundary condition, another material on the other side or nothing on the other side.

        The faces whose boundary condition is defined on the flat facets stay straight: lumped ports and elements,
        absorbing boundaries, scattered field excitations and periodic boundaries (Floquet ports included). An edge
        of such a face stays straight as well, so the elements next to it still fit.
        """
        mesh = self.mesh
        self.basis.curved = None
        if not self.assembler.settings.higher_order_elements or mesh.curved_edges.size == 0:
            return

        self._generate_material_assignment()
        tet1, tet2 = mesh.tri_to_tet
        outside = tet2 == mesh._MISSING_ID
        materials = self.mat_assy.tet_to_matid
        needed = outside | (materials[tet1] != materials[np.where(outside, tet1, tet2)])
        straight_edges = np.zeros(mesh.n_edges, dtype=bool)
        for bc in self.bc.boundary_conditions:
            if isinstance(bc, Periodic):
                straight_tags = bc.face1.tags + bc.face2.tags
            elif isinstance(bc, (LumpedPort, LumpedElement, AbsorbingBoundary, ScatteredField, FloquetPort)):
                straight_tags = bc.tags
            else:
                if bc.dim == 2 and len(bc.tags) > 0:
                    needed[mesh.get_triangles(bc.tags)] = True
                continue
            if len(straight_tags) > 0:
                straight_edges[mesh.tri_to_edge[:, mesh.get_triangles(straight_tags)]] = True

        used = np.zeros(mesh.n_edges, dtype=bool)
        used[mesh.tri_to_edge[:, needed]] = True
        keep = (used & ~straight_edges)[mesh.curved_edges]
        if not np.any(keep):
            return
        # The tets that the assembly leaves out at every frequency
        cond = np.zeros((3, 3, mesh.n_tets), dtype=np.complex128)
        for mat, centers, ids in self.mat_assy.iter_materials():
            if not mat.frequency_dependent:
                cond = mat.cond(1e9, cond, centers, ids)
        conductors = self.assembler._find_conductor_tets(self.basis, self.bc.boundary_conditions, cond)
        self.basis.curved = CurvedGeometry(
            mesh, mesh.curved_edges[keep], mesh.curved_displacements[:, keep], conductors
        )
        logger.info(f"Using {self.basis.curved.tets.size:,} curved elements (of {mesh.n_tets:,}).")

    def _check_meshed(self) -> None:
        """Checks if a mesh is generated"""
        if not self.mesh.defined:
            raise SimulationError("Mesh is not defined. Call generate_mesh() first!")

    def _check_physics(self, check_excitation: bool = True, check_port_placement: bool = True) -> None:
        """Executes a physics check before a simulation can be run.

        Each check can be toggled independently so callers can pick the
        subset that applies to them, like items on a menu -- e.g. eigenmode
        analyses have no driven excitation to validate.

        Args:
            check_excitation (bool, optional): Verify at least one BC is
                excited and that ports are individually well-formed. Defaults
                to True.
            check_port_placement (bool, optional): Verify lumped ports sit
                strictly inside the domain and non-lumped ports sit strictly
                on the exterior boundary. Defaults to True.

        Raises:
           BoundaryConditionError: If any boundary condition is not setup correctly

        """
        if check_excitation:
            self.bc._is_excited()
            self.bc._check_ports()

        if check_port_placement:
            exterior_tags = set(self.mesher.domain_boundary_face_tags)
            for geo in self._state.all3d:
                if geo.properties.get(VoidAttribute):
                    exterior_tags.update(geo.boundary().tags)


            for lumped_port in self.bc.oftype(LumpedPort):
                if not set(lumped_port.selection.tags).isdisjoint(exterior_tags):
                    _GlobalHandler.active().debugcollector.add_report(
                        f"Lumped port {lumped_port} is assigned to face tags that are part of the exterior boundary. Lumped ports must be strictly inside the domain. Otherwise unexpected behavior may occur."
                    )

            for port in self.bc.oftype(PortBC):
                if isinstance(port, LumpedPort):
                    continue
                if not set(port.selection.tags).issubset(exterior_tags):
                    _GlobalHandler.active().debugcollector.add_report(
                        f"Port {port} is partially not on the exterior boundary of the simulation domain. This may cause unexpected behavior. Ports should be strictly part of the exterior boundary."
                    )

    def _define_lumped_port_integration_points(self, port: LumpedPort) -> None:
        """Sets the integration points on Lumped Port objects for voltage integration

        Args:
            port (LumpedPort): The LumpedPort object

        Raises:
            SimulationError: An error if there are no nodes associated with the port.
        """
        if len(port.voltage_integration_line) > 0:
            return
        logger.debug(" - Finding Lumped Port integration points")
        field_axis = port.Vdirection.np

        points = self.mesh.get_nodes(port.tags)

        if points.size == 0:
            raise SimulationError(
                f"The lumped port {port} has no nodes associated with it"
            )

        xs = self.mesh.nodes[0, points]
        ys = self.mesh.nodes[1, points]
        zs = self.mesh.nodes[2, points]

        dotprod = xs * field_axis[0] + ys * field_axis[1] + zs * field_axis[2]

        # [Written by Claude] The nodes of the start edge of the port. An exact comparison missed nodes that lie
        # on it within the round-off of the mesh (the corners of a rectangular port).
        on_edge = dotprod <= np.min(dotprod) + 1e-6 * port.height
        start_id = np.argwhere(on_edge).flatten()

        # [Written by Claude] Each line stands for the part of the start edge around its node: half of every port
        # triangle edge along the start edge that ends in the node. The port voltage is the width weighted mean
        # of the line voltages, so a mesh refined near the corners does not bias it.
        start_nodes = points[start_id]
        local = {int(n): i for i, n in enumerate(start_nodes)}
        tris = self.mesh.tris[:, self.mesh.get_triangles(port.tags)]
        weights = np.zeros(start_nodes.shape[0])
        seen: set[tuple[int, int]] = set()
        for c0, c1 in ((0, 1), (1, 2), (2, 0)):
            for n0, n1 in zip(tris[c0], tris[c1]):
                n0, n1 = int(n0), int(n1)
                if n0 in local and n1 in local:
                    key = (min(n0, n1), max(n0, n1))
                    if key in seen:
                        continue
                    seen.add(key)
                    length = np.linalg.norm(self.mesh.nodes[:, n0] - self.mesh.nodes[:, n1])
                    weights[local[n0]] += length / 2
                    weights[local[n1]] += length / 2
        if weights.sum() > 0:
            port.voltage_integration_weights = list(weights / weights.sum())
        else:
            port.voltage_integration_weights = None

        xs = xs[start_id]
        ys = ys[start_id]
        zs = zs[start_id]

        # multiple integration lines are used and eventually averaged over when computing the
        # port voltage. A unique voltage is not guaranteed in the time-harmonic fomulation
        # A multi line average numerically more accurate than a single arbitrary integration line.
        # This also removes the potential problem of arbitrarily choosing a line.

        for x, y, z in zip(xs, ys, zs):
            start = np.array([x, y, z])
            end = start + port.Vdirection.np * port.height
            port.voltage_integration_line.append(Line.from_points(start, end, 21))
            logger.trace(
                f" - Port[{port.port_number}] integration line {start} -> {end}."
            )

        port.v_integration = True

    # [Written by Claude]
    def _orthogonalize_degenerate_modes(
        self,
        nlf,
        eigen_values: np.ndarray,
        eigen_modes: np.ndarray,
        solve_ids: np.ndarray,
        k0: float,
        ur: np.ndarray,
        inward_normal: np.ndarray,
        rtol: float = 1e-6,
    ) -> np.ndarray:
        """Makes the port modes of one eigenvalue orthogonal in the power product.

        Modes with the same propagation constant (for example the TEM modes of several conductors in a
        homogeneous dielectric) are any basis of one eigenspace, and the eigen solver may return two almost
        equal ones. A port with such modes cannot represent all fields of the eigenspace, and the power of
        one mode leaks into the other. The modes of each eigenvalue are replaced by their symmetric
        orthogonalization in the cross power P_ij = 1/2 ∬ (E_i × H_j*) · n dS: combinations that span the
        same eigenspace and carry no cross power.

        Args:
            nlf: The port face field
            eigen_values (np.ndarray): The eigenvalues (-beta²)
            eigen_modes (np.ndarray): The eigenvectors, one column per mode
            solve_ids (np.ndarray): The degrees of freedom of the eigenvectors
            k0 (float): The free space propagation constant
            ur (np.ndarray): The permeability tensors of the port triangles
            inward_normal (np.ndarray): The inward normal of the port face
            rtol (float): Relative difference of beta below which two modes are degenerate

        Returns:
            np.ndarray: The eigenvectors with the modes of each eigenvalue orthogonalized
        """
        betas = np.emath.sqrt(-eigen_values)
        nmodes = betas.shape[0]
        eigen_modes = eigen_modes.copy()
        grouped = np.zeros(nmodes, dtype=bool)
        for i in range(nmodes):
            if grouped[i]:
                continue
            group = [j for j in range(i, nmodes)
                     if not grouped[j] and abs(betas[j] - betas[i]) <= rtol * abs(betas[i])]
            grouped[group] = True
            if len(group) < 2:
                continue

            Efuncs = []
            Hfuncs = []
            is_xy = solve_ids < nlf.n_xy
            for j in group:
                # The eigenvectors have arbitrary phases. Taking out the phase of the largest transverse entry
                # makes lossless modes real, so their combinations stay real modes (with a complex T a
                # combination of two real modes is not real up to one phase).
                v_xy = eigen_modes[is_xy, j]
                eigen_modes[:, j] *= np.exp(-1j * np.angle(v_xy[np.argmax(np.abs(v_xy))]))
            eigen_modes[:, group] = self._real_basis(eigen_modes[:, group])
            for j in group:
                Emode = np.zeros((nlf.n_field,), dtype=np.complex128)
                Emode[solve_ids] = eigen_modes[:, j]
                Emode[: nlf.n_xy] = Emode[: nlf.n_xy] / betas[j]
                Emode[nlf.n_xy :] = Emode[nlf.n_xy :] * 1j
                Efuncs.append(nlf.interpolate_Ef(Emode))
                Hfuncs.append(nlf.interpolate_Hf(Emode, k0, ur, betas[j]))

            P = np.array([[compute_cross_power_flux(nlf, Ea, Hb, inward_normal) for Hb in Hfuncs] for Ea in Efuncs])
            # The new modes m'_k = sum_j T_jk m_j have the cross powers T^T P conj(T), which is the identity
            # for T = conj(P)^(-1/2).
            P = 0.5 * (P + P.conj().T).conj()
            w, V = np.linalg.eigh(P)
            if w[0] <= 1e-9 * abs(w[-1]):
                # Evanescent modes, or modes with power against the normal: leave them as they are.
                logger.debug(f"Degenerate modes {group} (beta = {betas[i]:.3f} rad/m) not orthogonalized, powers {w}")
                continue
            T = V @ np.diag(w**-0.5) @ V.conj().T
            eigen_modes[:, group] = eigen_modes[:, group] @ T
            logger.debug(
                f"Orthogonalized degenerate modes {group} (beta = {betas[i]:.3f} rad/m), "
                f"largest cross power before: {np.max(np.abs(P - np.diag(np.diag(P)))) / np.max(np.abs(np.diag(P))):.3f}"
            )
        return eigen_modes

    # [Written by Claude]
    @staticmethod
    def _real_basis(V: np.ndarray, rtol: float = 1e-6) -> np.ndarray:
        """A real basis of the span of the eigenvectors V of one eigenvalue, if the span has one.

        The eigenspace of a lossless port has a real basis, but the complex eigen solver may return complex
        combinations of it (e.g. r1 + j r2), which no phase factor makes real. Their real and imaginary parts
        then span the same space with rank len(V): the leading left singular vectors of [Re V, Im V] are a
        real basis of it. A lossy eigenspace (rank above len(V)) is returned unchanged.

        Args:
            V (np.ndarray): The eigenvectors, one column per mode
            rtol (float): Relative singular value below which [Re V, Im V] counts as rank deficient

        Returns:
            np.ndarray: The real basis (as complex array), or V
        """
        g = V.shape[1]
        U, sv, _ = np.linalg.svd(np.concatenate([V.real, V.imag], axis=1), full_matrices=False)
        if sv[g] > rtol * sv[0]:
            return V
        return U[:, :g].astype(np.complex128)

    # [Written by Claude]
    def _port_islands(self, port: ModalPort, sigtri: np.ndarray) -> tuple[list[int] | None, list[int] | None, bool]:
        """The two TEM conductors of a port (_find_two_pec_islands), searched once per port and mesh.

        Returns:
            tuple: The node lists of the two conductors (None if not found), and whether this call did the search
        """
        key = (id(self.mesh), self.mesh.n_tris)
        cache = getattr(port, "_island_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1], cache[2], False
        g1, g2 = self._find_two_pec_islands(port, sigtri=sigtri)
        port._island_cache = (key, g1, g2)
        return g1, g2, True

    # [Written by Claude]
    def _single_conductor_impedance(self, port: ModalPort, mode, itri_port: np.ndarray, cond: np.ndarray,
                                    inward_normal: np.ndarray) -> None:
        """Z0 of a propagating mode of a port with a single conductor (a hollow waveguide), which has no voltage
        between two conductors. Zpi = 2P/I² of the 1 W mode, with I the longitudinal wall current that flows in one
        direction: the integral of the positive part of J_z = (n x H)·z over the conductor boundary of the port face
        (for TE10 of a rectangular guide the current on one broad wall, Zpi = π²b/(8a)·Z_TE). Zpv and Zvi need a
        voltage integration line (port.voltage_integration_line); without one, Zpi is used.

        Args:
            port (ModalPort): The port
            mode: The port mode, normalized to 1 W
            itri_port (np.ndarray): The triangles of the port face
            cond (np.ndarray): The conductivity per triangle
            inward_normal (np.ndarray): The inward normal of the port face
        """
        kind = port.impedance_definition
        voltage = None
        if "V" in kind and len(port.voltage_integration_line) > 0:
            voltage = abs(port.voltage_integration_line[0].line_integral(mode.E_function))
        current = self._wall_current(port, mode, itri_port, cond, inward_normal) if "I" in kind or voltage is None \
            else None
        if voltage is not None and kind == "PV":
            mode.Z0 = voltage ** 2 / 2
        elif voltage is not None and kind == "VI" and current:
            mode.Z0 = voltage / current
        elif current:
            if kind != "PI":
                logger.info(f"{port}: Z0 of mode {mode.modetype} as PI ({kind} needs a voltage integration line)")
            mode.Z0 = 2 / current ** 2
        else:
            logger.warning(f"{port}: no wall current found, Z0 of the {mode.modetype} mode is not computed.")
            return
        logger.info(f"Port Z0 = {mode.Z0:.1f} Ω ({kind if voltage is not None else 'PI'}, {mode.modetype} mode)")

    # [Written by Claude]
    def _wall_current(self, port: ModalPort, mode, itri_port: np.ndarray, cond: np.ndarray,
                      inward_normal: np.ndarray) -> float | None:
        """The longitudinal wall current of a port mode that flows in one direction: the mean of the integrals of
        the positive and of the negative part of J_z = (n x H)·z over the conductor edges of the port face, with n
        the normal of the conductor into the field. H is evaluated inside the field triangle next to each edge."""
        mesh = self.mesh
        itri_port = np.asarray(itri_port)
        limit = 1e6
        conductor_tri = np.abs(cond[itri_port]) > limit
        pec_edges = set()
        for bc in self.bc.get_conductors():
            if len(bc.tags) > 0:
                pec_edges.update(mesh.tri_to_edge[:, mesh.get_triangles(bc.tags)].ravel().tolist())
        pec_edges.update(mesh.tri_to_edge[:, itri_port[conductor_tri]].ravel().tolist())
        z = np.asarray(inward_normal, dtype=float)
        z = z / np.linalg.norm(z)
        gauss_t = np.array([0.5 - np.sqrt(15) / 10, 0.5, 0.5 + np.sqrt(15) / 10])
        gauss_w = np.array([5, 8, 5]) / 18
        pts, tang, wts = [], [], []
        for itri, is_conductor in zip(itri_port, conductor_tri):
            if is_conductor:
                continue
            tri_nodes = mesh.tris[:, itri]
            centroid = mesh.nodes[:, tri_nodes].mean(axis=1)
            for ie in mesh.tri_to_edge[:, itri]:
                if int(ie) not in pec_edges:
                    continue
                a, b = mesh.nodes[:, mesh.edges[0, ie]], mesh.nodes[:, mesh.edges[1, ie]]
                d = b - a
                length = float(np.linalg.norm(d))
                inward = centroid - (a + b) / 2
                n_in = inward - d * (inward @ d) / length ** 2
                n_in = n_in / np.linalg.norm(n_in)
                t = np.cross(z, n_in)            # J_z = (n x H)·z = H·(z x n)
                for gt, gw in zip(gauss_t, gauss_w):
                    p = a + gt * d
                    pts.append(p + 1e-3 * (centroid - p))
                    tang.append(t)
                    wts.append(gw * length)
        if not pts:
            return None
        P = np.array(pts).T
        H = np.asarray(mode.H_function.calcHxy(P[0], P[1], P[2]))
        ht = np.sum(H * np.array(tang).T, axis=0)
        jz = np.real(ht * np.exp(-1j * np.angle(ht[np.argmax(np.abs(ht))])))   # the mode's phase
        w = np.array(wts)
        i_plus = float(np.sum(w * np.clip(jz, 0, None)))
        i_minus = float(-np.sum(w * np.clip(jz, None, 0)))
        current = (i_plus + i_minus) / 2
        logger.debug(f".. wall current {i_plus:.4g} / {i_minus:.4g} A (positive / negative)")
        return current if current > 0 else None

    def _find_two_pec_islands(
        self, port: ModalPort, sigtri: np.ndarray
    ) -> tuple[list[int], list[int]]:
        """Returns two lists of global node indices corresponding to the TEM port conductors.

        This method is invoked during modal analysis with TEM modes. It looks at all edges
        exterior to the boundary face triangulation and finds two small subsets of nodes that
        lie on different exterior boundaries of the boundary face.

        Args:
            port (ModalPort): The modal port object.

        Returns:
            list[int]: A list of node integers of island 1.
            list[int]: A list of node integers of island 2.
        """
        if self.basis is None:
            raise ValueError("The field basis is not yet defined.")

        logger.debug(" - Finding PEC TEM conductors")
        mesh = self.mesh

        # Find all BC conductors
        pecs: list[PEC] = self.bc.get_conductors()  # type: ignore

        # Process all PEC Boundary Conditions
        pec_edges = []
        for pec in pecs:
            face_tags = pec.tags
            tri_ids = mesh.get_triangles(face_tags)
            edge_ids = list(mesh.tri_to_edge[:, tri_ids].flatten())
            pec_edges.extend(edge_ids)

        # Process conductivity
        for itri in mesh.get_triangles(port.tags):
            if sigtri[itri] > 1e6:
                edge_ids = list(mesh.tri_to_edge[:, itri].flatten())
                pec_edges.extend(edge_ids)

        # All PEC edges
        pec_edges = list(set(pec_edges))

        # Port mesh data
        tri_ids = mesh.get_triangles(port.tags)
        edge_ids = set(list(mesh.tri_to_edge[:, tri_ids].flatten()))

        port_pec_edges = np.array([i for i in pec_edges if i in edge_ids])
        if len(port_pec_edges) == 0:
            # [Written by Claude] No conductor on the port face (for example a guide with PMC walls)
            return None, None
        
        pec_islands = mesh.find_edge_groups(port_pec_edges)

        logger.debug(f" - Found {len(pec_islands)} PEC islands.")

        # [Written by Claude] The order of the islands sets the sign of the voltage and so of the mode: the voltage
        # is integrated from the positive island (first) to the negative one. The terminals of .set_terminals come
        # first. Without them the positive island is the one closest to the signal point of a PCB port (the trace)
        # or, for two islands, the one with the shortest boundary (the inner or signal conductor).
        pec_island_tags = {
            i: self.mesh._get_dimtags(edges=pec_edge_group)
            for i, pec_edge_group in enumerate(pec_islands)
        }

        # Objects that touch several islands (e.g. the port face itself) do not identify a terminal
        tag_count = Counter(dt for dimtags in pec_island_tags.values() for dt in set(dimtags))

        def terminal_island(terminal: list[tuple[int, int]]) -> int | None:
            for i, dimtags in pec_island_tags.items():
                if not {dt for dt in dimtags if tag_count[dt] == 1}.isdisjoint(terminal):
                    return i
            return None

        def island_nodes(i: int) -> np.ndarray:
            return mesh.nodes[:, np.unique(mesh.edges[:, list(pec_islands[i])])]

        def island_distance(i: int, j: int) -> float:
            from scipy.spatial import cKDTree
            return float(np.min(cKDTree(island_nodes(j).T).query(island_nodes(i).T)[0]))

        def closest_other(i: int) -> int:
            return min((j for j in range(len(pec_islands)) if j != i), key=lambda j: island_distance(i, j))

        plus_term = terminal_island(port.plus_terminal)
        min_term = terminal_island(port.minus_terminal)
        if plus_term is None and min_term is None:
            if port._signal_point is not None and len(pec_islands) >= 2:
                point = np.asarray(port._signal_point, dtype=float)[:, None]
                plus_term = int(np.argmin([np.min(np.linalg.norm(island_nodes(i) - point, axis=0))
                                           for i in range(len(pec_islands))]))
            elif len(pec_islands) == 2:
                lengths = [np.sum(mesh.edge_lengths[list(island)]) for island in pec_islands]
                plus_term = int(np.argmin(lengths))
        # One terminal known: the other one is the closest other conductor (with more than two conductors, e.g.
        # the ground next to a CPW trace)
        if plus_term is not None and min_term is None and len(pec_islands) >= 2:
            min_term = closest_other(plus_term)
        elif min_term is not None and plus_term is None and len(pec_islands) >= 2:
            plus_term = closest_other(min_term)

        if len(pec_islands) < 2:
            # [Written by Claude] A single conductor (a hollow waveguide): no voltage between conductors
            logger.debug(f" - Found {len(pec_islands)} PEC island(s): a single conductor port.")
            return None, None
        if plus_term is None or min_term is None or plus_term == min_term:
            logger.error(
                f" - Found {len(pec_islands)} PEC islands without a terminal definition. Please use .set_terminals() to define which conductors are which polarity, or define the integration line manually."
            )
            return None, None
        logger.debug(f"Positive island = {pec_island_tags[plus_term]}")
        logger.debug(f"Negative island = {pec_island_tags[min_term]}")
        pec_islands = [pec_islands[plus_term], pec_islands[min_term]]

        groups = []
        for island in pec_islands:
            group = set()
            for edge in island:
                group.add(mesh.edges[0, edge])
                group.add(mesh.edges[1, edge])
            groups.append(sorted(list(group)))

        group1 = groups[0]
        group2 = groups[1]

        return group1, group2

    def _compute_modes(self, freq: float):
        """Compute the modal port modes for a given frequency. Used internally by the frequency domain study.

        Args:
            freq (float): The simulation frequency
        """
        # [Written by Claude] Floquet ports: select the Floquet modes at the highest frequency and scan angle
        for bc in self.bc.oftype(FloquetPort):
            bc._prepare(2 * np.pi * max(max(self.frequencies), freq) / 299792458, self.mesh)
        for bc in self.bc.oftype(ModalPort):
            self._port_modes(bc, freq)

    ############################################################
    #               PORT MODE SET OVER FREQUENCY               #
    ############################################################

    # [Written by Claude]
    def _port_modes(self, port: ModalPort, freq: float) -> None:
        """Make sure a ModalPort or WavePort has its modes at freq. One routine for both port types:

        1. The mode set is fixed once, at a reference frequency (_select_port_modes): for a ModalPort the frequency
           of its first modal analysis (the mean of the sweep, or the user's .modal_analysis), for a WavePort the
           highest frequency.
        2. A homogeneous port face (_port_scalable) scales those modes to every other frequency (_scale_port_modes).
           Otherwise they are followed by solving, one sweep frequency at a time (_track_port_step), so every
           S-matrix index belongs to the same physical mode, with a continuous phase.

        Args:
            port (ModalPort): The port
            freq (float): The frequency at which the modes are needed
        """
        k0 = 2 * np.pi * freq / 299792458
        new = not port._tracks or k0 not in port.available_modes
        if not port._tracks:
            self._select_port_modes(port, freq)
        if k0 not in port.available_modes:
            if port._scalable:
                self._scale_port_modes(port, k0, freq)
            else:
                start = min(port.solved_frequencies, key=lambda f: abs(f - freq))
                lo, hi = sorted((start, freq))
                path = sorted({f for f in self.frequencies if lo < f < hi} | {freq}, key=lambda f: abs(f - start))
                for f in path:
                    if 2 * np.pi * f / 299792458 not in port.available_modes:
                        self._track_port_step(port, f)
        if not isinstance(port, WavePort):
            self._check_modal_port_count(port, freq)
        if new:
            for i, mode in enumerate(port.get_modes(k0)):
                Z0 = f", Z0 = {mode.Z0:.1f} Ω" if mode.modetype == "TEM" else ""
                logger.info(f"Port {port.port_number} at {freq / 1e9:.4g} GHz uses mode {i + 1}: {mode.modetype}, "
                            f"β = {complex(port.get_beta(k0, i + 1)):.2f} rad/m{Z0}")

    # [Written by Claude]
    def _select_port_modes(self, port: ModalPort, freq: float) -> None:
        """Fixes the mode set of a port (ModalPort._fix_mode_set) and decides whether it is scaled.

        ModalPort: the modes of the user's modal analysis if there is one, else solved at freq, propagating modes
        only. If none propagates there (below cutoff), the analysis is repeated at 1.5, 2.25, ... (at most 25.6)
        times freq; frequencies below cutoff then keep the mode shape with the decaying β = -jα.

        WavePort: solved at the highest frequency for more modes, and further below in β², until the candidates
        contain number_of_modes modes (or every propagating mode and an evanescent one).
        """
        if isinstance(port, WavePort):
            freq = max(max(self.frequencies), freq)
            port.available_modes = dict()
            N = port._desired_number_of_modes
            shifts = [np.inf]
            for attempt in range(8):
                nreq = (8 if port._all_propagating else N) + 4 + 4 * attempt
                self.modal_analysis(port, nreq, direct=False, freq=freq, neff2_shifts=shifts)
                if port._has_mode_set(2 * np.pi * freq / 299792458):
                    break
                shifts = shifts + [-(0.5 + 1.5 * attempt) * port._ermur_max]
            k0 = 2 * np.pi * freq / 299792458
            nfound = len(port.available_modes.get(k0, []))
            if nfound < (1 if port._all_propagating else N):
                raise SimulationError(f"{port}: found {nfound} port modes at {freq / 1e9:.3f} GHz, {N} were requested.")
        elif port.available_modes:
            k0 = port._last_k0
        else:
            nmodes, TEM, f = port._desired_number_of_modes, port.forced_modetype == "TEM", freq
            for i in range(9):
                if self.modal_analysis(port, nmodes, direct=False, freq=f, TEM=TEM) > 0:
                    break
                if i == 8:
                    raise BoundaryConditionError(
                        f"ModalPort {port.port_number} could find no propagating mode up to {f / 1e9:.4g} GHz. "
                        "Check the materials and the geometry of the port face."
                    )
                f *= 1.5
            if f != freq:
                logger.warning(f"Port {port.port_number}: no propagating mode at {freq / 1e9:.4g} GHz (below cutoff); "
                               f"mode shape from {f / 1e9:.4g} GHz, decaying with its dispersion")
            k0 = 2 * np.pi * f / 299792458
        port._scalable = self._port_scalable(port, k0)
        port._fix_mode_set(k0)
        port._check_mode_betas()
        logger.debug(f"{port}: modes {'scaled from' if port._scalable else 'solved at every frequency, tracked from'} "
                     f"{k0 * 299792458 / (2 * np.pi) / 1e9:.3f} GHz")

    # [Written by Claude]
    def _track_port_step(self, port: ModalPort, freq: float, halvings: int = 2) -> None:
        """Solves the modes of a port at freq around the β² it predicts from the nearest solved frequencies, and
        matches them to the tracked modes (ModalPort._continue_tracks).

        The first prediction only knows the mean εr·μr of the port face, and far from it the solver finds other modes.
        If a tracked mode is not among them, the step is repeated through its middle, at most halvings times one inside
        the other. A mode continues a tracked one with an overlap of more than one half: modes are orthogonal, so there
        is only one.

        A ModalPort only holds propagating modes: if a tracked mode is below cutoff at freq, the port keeps the modes
        of the nearest frequency, whose β decays there (PortMode.beta_at). The prediction alone does not decide this: β²
        is a convex function of k0², so below the computed frequencies its secant is too low. The mode is searched, but
        no more at the frequencies below one where it was not found.
        """
        N = len(port._tracks)
        k0 = 2 * np.pi * freq / 299792458
        preds = port._predict_beta2(k0)
        lines = port._predict_line_beta2(k0, preds)
        modal = not isinstance(port, WavePort)
        cutoff = modal and bool(np.any(np.real(preds) <= 0))
        near = min(port.available_modes, key=lambda k: abs(k - k0))
        if not (cutoff and k0 < near and near not in port._tracks[0]):
            # N modes asked: the candidates are all valid modes among the N + 6 vectors of the Arnoldi solve (follow).
            # Asking for more makes this solve larger and, where fewer modes exist near the predictions, adds others.
            shifts = lines if modal else np.concatenate([preds, lines[lines != preds]])
            self.modal_analysis(port, N, direct=False, freq=freq, neff2_shifts=list(np.real(shifts) / k0**2),
                                follow=0.5 if halvings > 0 or cutoff else 0.0)
            if len(port.available_modes.get(k0, [])) >= N:
                port._continue_tracks(k0, preds)
                return
            if halvings > 0:
                port._discard_modes_at(k0)
                start = min(port.solved_frequencies, key=lambda f: abs(f - freq))
                self._track_port_step(port, float(np.sqrt((start**2 + freq**2) / 2)), halvings - 1)
                self._track_port_step(port, freq, halvings - 1)
                return
            if not modal:
                raise SimulationError(f"{port}: lost track of the port modes at {freq / 1e9:.3f} GHz.")
        port._discard_modes_at(k0)
        port.available_modes[k0] = port.get_modes(k0)
        logger.debug(f"Port {port.port_number}: no propagating mode at {freq / 1e9:.4g} GHz, the modes of the nearest "
                     "frequency decay with the propagation constant of their dispersion")

    # [Written by Claude]
    def _check_modal_port_count(self, port: ModalPort, freq: float) -> None:
        """Raises an error if a ModalPort has fewer propagating modes at freq than it has S-matrix indices.

        A ModalPort keeps only propagating modes. Without this check the missing modes surface after the whole
        sweep as a division by zero in the power normalization.

        Args:
            port (ModalPort): The port
            freq (float): The frequency of the modal analysis
        """
        k0 = 2 * np.pi * freq / 299792458
        found = len(port.available_modes.get(k0, []))
        requested = port._desired_number_of_modes
        if found >= requested:
            return
        raise BoundaryConditionError(
            f"ModalPort {port.port_number}: {found} propagating mode(s) found at {freq / 1e9:.4g} GHz, but "
            f"number_of_modes={requested}. A ModalPort only supports propagating modes. Lower number_of_modes, "
            f"or use a WavePort, which also includes modes below cutoff."
        )

    # [Written by Claude]
    def _port_field_triangles(self, itri_port: np.ndarray, cond: np.ndarray) -> np.ndarray:
        """The port triangles that carry the mode field: all but the conductors, which the port eigenproblem treats
        as PEC (Assembler.assemble_bma_matrices).

        Args:
            itri_port (np.ndarray): The triangles of the port face
            cond (np.ndarray): The conductivity of every surface triangle (_tri_materials)

        Returns:
            np.ndarray: The triangles of the port face that are not a conductor (all if every one is)
        """
        itri_port = np.asarray(itri_port)
        limit = min(self._settings.mw_3d_peclim, self._settings.mw_3d_surfimplim)
        field = np.abs(cond[itri_port]) <= limit
        return itri_port[field] if np.any(field) else itri_port

    # [Written by Claude]
    def _port_scalable(self, port: ModalPort, k0: float) -> bool:
        """Whether the modes of a ModalPort or WavePort at k0 hold at every frequency, so they are scaled to the
        other frequencies (_scale_port_modes) instead of solved.

        That requires a homogeneous port face (_port_face_homogeneous) and modes of a pure type, TE, TM or TEM:
        a degenerate group of mixed TE and TM modes is split into pure ones first (_split_te_tm_modes). With
        port.assume_homogeneous() the materials are not checked and modes of no pure type are kept and scaled
        by the type of the modal analysis.

        Args:
            port (ModalPort): The port, with its modes at k0
            k0 (float): The free space phase constant of the modes

        Returns:
            bool: Whether the modes are scaled
        """
        if not (port._assume_homogeneous or self._port_face_homogeneous(port)):
            return False
        if self._split_te_tm_modes(port, k0):
            return True
        if port._assume_homogeneous:
            logger.debug(f"{port}: modes of no pure TE/TM/TEM type, scaled as the port is assumed homogeneous.")
            return True
        return False

    # [Written by Claude]
    def _port_face_homogeneous(self, port: ModalPort) -> bool:
        """Whether a port face is of one isotropic, lossless (σ = 0) and non-dispersive material. Then
        β² = εr·μr·k0² - kc² and the mode shapes do not change with frequency.

        A constant loss tangent keeps εr·μr frequency independent and is allowed. The walls of the port face
        are PEC in the port eigenproblem at every frequency, also when they carry a surface impedance.
        """
        if not port._homogeneous:
            return False
        fmin, fmax = min(self.frequencies), max(self.frequencies)
        mats = [self._tri_materials(f) for f in ((fmin, fmax) if fmin < fmax else (fmax,))]
        tris = self._port_field_triangles(self.mesh.get_triangles(port.tags), mats[0][2])
        if any(np.any(np.abs(cond[tris]) > 0) for _, _, cond, _ in mats):
            return False
        if len(mats) == 2:
            (er1, ur1, _, _), (er2, ur2, _, _) = mats
            if not (np.allclose(er1[:, :, tris], er2[:, :, tris]) and np.allclose(ur1[:, :, tris], ur2[:, :, tris])):
                return False
        return True

    # [Written by Claude]
    def _align_degenerate_modes(self, port: ModalPort, k0: float) -> None:
        """Rotates every group of degenerate TE or TM modes at k0 onto the alignment vectors of the port.

        The eigen solver returns any basis of a degenerate group (TE10/TE01 of a square guide, the TE11 pair of a
        round guide), so picking modes by alignment alone cannot set their polarization. Here the first alignment
        vector gets the combination of the group with the largest inner product ∬ E·a dS, the next vector the best
        one orthogonal to it, and so on. The rotation is orthogonal, so the modes stay power normalized and
        orthogonal. TEM groups are left alone: their combinations change the terminal voltages (Z0).
        """
        modes = port.available_modes.get(k0, [])
        if not port.alignment_vectors or len(modes) < 2 or port._mode_basis is None:
            return
        tol = 1e-3 * port._ermur_max * k0**2
        X, Y, Z = (c.flatten() for c in port.selection.sample(5))
        done: set[int] = set()
        for i, m in enumerate(modes):
            if i in done or m.modetype == "TEM":
                continue
            group = [j for j in range(i, len(modes)) if j not in done and modes[j].modetype == m.modetype
                     and abs(modes[j].beta**2 - m.beta**2) < tol]
            done.update(group)
            if len(group) < 2:
                continue
            g = len(group)
            A = np.array([[np.real(_inner_product(modes[j].E_function, X, Y, Z, ax)) for j in group]
                          for ax in port.alignment_vectors])
            cols: list[np.ndarray] = []
            for row in A:
                v = row - sum((c @ row) * c for c in cols)
                if len(cols) == g or np.linalg.norm(v) < 0.1 * np.linalg.norm(row) or not np.any(row):
                    continue
                cols.append(v / np.linalg.norm(v))
            if not cols:
                continue
            Q, _ = np.linalg.qr(np.column_stack(cols + [np.eye(g)[:, k] for k in range(g)]))
            R = Q[:, :g].copy()  # orthonormal; its first columns span cols, the rest completes the group
            R[:, :len(cols)] = np.column_stack(cols)
            F = np.array([modes[j].modefield * modes[j].E_function.constant for j in group]).T
            for k, j in enumerate(group):
                old = modes[j]
                new = self._make_port_mode(port, F @ R[:, k], old.beta, k0, old.freq, old.modetype)
                new.Z0 = old.Z0
                modes[j] = new
            logger.debug(f"{port}: degenerate {m.modetype} modes {group} rotated onto the alignment vectors")

    # [Written by Claude]
    def _gauge_mode_field(
        self, port: ModalPort, nlf, field: np.ndarray, normal: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """The mode coefficients in the canonical gauge (bcs/mode_gauge.py) and the gauge quality."""
        quad = port_face_quadrature(*self.basis.face_geometry(self.mesh.get_triangles(port.tags)), normal)
        factor, quality = canonical_mode_factor(nlf.interpolate_Ef(field)(*quad.points), quad)
        return field * factor, quality

    # [Written by Claude]
    def _make_port_mode(
        self, port: ModalPort, field: np.ndarray, beta: complex, k0: float, freq: float, modetype: str
    ) -> PortMode:
        """A port mode from its (transverse E, E_z) coefficients on the surface basis of the port solve, with the
        E and H functions and the normalization of modal_analysis: |1/2 ∬ (e × h)·n dS| = 1 for a WavePort,
        a time-averaged power of 1 W for a ModalPort."""
        nlf, urp, normal = port._mode_basis
        portfE = nlf.interpolate_Ef(field)
        portfH = nlf.interpolate_Hf(field, k0, urp, beta)
        mode = PortMode(field, portfE, portfH, k0, beta, freq=freq)
        mode.modetype = modetype
        mode._nxy = nlf.n_xy
        if isinstance(port, WavePort):
            mode.normalize_power(np.abs(compute_modal_power_flux(nlf, portfE, portfH, normal)))
        else:
            mode.normalize_power(np.abs(compute_avg_power_flux(nlf, portfE, portfH, normal)))
        return mode

    # [Written by Claude]
    def _split_te_tm_modes(self, port: ModalPort, k0: float) -> bool:
        """Makes every candidate mode of a homogeneous port pure TE (E_z = 0), TM (H_z = 0) or TEM.

        The eigen solver returns an arbitrary basis of a degenerate group (TE11/TM11 of a rectangular guide).
        The TE and TM parts of such a mix scale differently with frequency (E_t of a TM mode is proportional
        to β), so each group is split into its TE and its TM combinations, and modes of one type are made
        orthogonal in ∬ (e_m × h_n)·n dS.

        Returns:
            bool: False if a mode is not of a pure type (the modes are then solved at every frequency)
        """
        nlf, urp, normal = port._mode_basis
        kmax2 = port._ermur_max * k0**2
        centers = self.mesh.tri_centers[:, self.mesh.get_triangles(port.tags)]

        def samples(mode, which):
            if which == "Ez":
                v = mode.E_function.calcEz(*centers)
            elif which == "Exy":
                v = mode.E_function.calcExy(*centers)
            elif which == "Hz":
                v = mode.H_function.calcHz(*centers)
            else:
                v = mode.H_function.calcHxy(*centers)
            return v.ravel()

        def ratio(mode, part, whole):
            return np.linalg.norm(samples(mode, part)) / np.linalg.norm(samples(mode, whole))

        def kind(mode):
            te, tm = ratio(mode, "Ez", "Exy") < 1e-2, ratio(mode, "Hz", "Hxy") < 1e-2
            return "TEM" if te and tm else "TE" if te else "TM" if tm else None

        def small_combinations(group, part, whole):
            """Combinations c of the group, orthonormal in the whole-norm, with |part·c| < 1e-2 |whole·c|."""
            W = np.array([samples(m, whole) for m in group]).T
            P = np.array([samples(m, part) for m in group]).T
            _, R = np.linalg.qr(W)
            _, sv, Vh = np.linalg.svd(P @ np.linalg.inv(R))
            sv = np.concatenate([sv, np.zeros(len(group) - len(sv))])
            return [np.linalg.solve(R, Vh[k].conj()) for k in range(len(group)) if sv[k] < 1e-2]

        def real_basis(fields, beta, nxy):
            """A basis of the span of fields of real-shaped modes. With the E_z block multiplied by -jβ/|β|
            (E_t of a TM mode is -jβ/kc² ∇E_z) a TE or TM mode is real up to one phase, so the span of the real
            and imaginary parts of the fields has the dimension of the subspace and a real basis."""
            rot = -1j * beta / abs(beta)
            T = np.array(fields).T.copy()
            T[nxy:] *= rot
            U, sv, _ = np.linalg.svd(np.concatenate([T.real, T.imag], axis=1), full_matrices=False)
            B = U[:, : len(fields)].astype(complex)
            B[nxy:] /= rot
            return [B[:, k] for k in range(len(fields))]

        cands = sorted(port.available_modes.get(k0, []), key=lambda m: -np.real(m.beta**2))
        groups: list[list[PortMode]] = []
        for m in cands:
            if groups and abs(m.beta**2 - groups[-1][0].beta**2) < 1e-3 * kmax2:
                groups[-1].append(m)
            else:
                groups.append([m])

        pure: list[PortMode] = []
        for group in groups:
            kinds = [kind(m) for m in group]
            if all(k is not None for k in kinds):
                # Every mode is of one type already: keep the basis of the eigen solver
                for m, k in zip(group, kinds):
                    m.modetype = k
                pure += group
                continue
            # A mix of degenerate TE and TM modes: split it into its TE and its TM combinations
            te = small_combinations(group, "Ez", "Exy")
            tm = small_combinations(group, "Hz", "Hxy")
            if len(te) + len(tm) != len(group):
                logger.debug(f"{port}: a mode with β = {complex(group[0].beta):.2f} is not pure TE/TM/TEM.")
                return False
            beta = np.emath.sqrt(np.mean([m.beta**2 for m in group]))
            beta = np.conj(beta) if np.imag(beta) > 0 else beta
            F = np.array([m.modefield * m.E_function.constant for m in group]).T
            nxy = group[0]._nxy
            for modetype, combos in (("TE", te), ("TM", tm)):
                made: list[PortMode] = []
                if not combos:
                    continue
                for field in real_basis([F @ c for c in combos], beta, nxy):
                    # Orthogonal to the modes of this type made so far, in ∬ (e_m × h_n)·n dS
                    for prev in made:
                        mode = self._make_port_mode(port, field, beta, k0, prev.freq, modetype)
                        overlap = compute_modal_power_flux(nlf, prev.E_function, mode.H_function, normal) / mode.norm_factor
                        self_product = compute_modal_power_flux(nlf, prev.E_function, prev.H_function, normal)
                        field = field - overlap / self_product * prev.modefield * prev.E_function.constant
                    field, _ = self._gauge_mode_field(port, nlf, field, normal)
                    made.append(self._make_port_mode(port, field, beta, k0, group[0].freq, modetype))
                pure += made
        port.available_modes[k0] = pure
        return True

    # [Written by Claude]
    def _scale_port_modes(self, port: ModalPort, k0: float, freq: float) -> None:
        """The modes of a homogeneous ModalPort or WavePort at k0 from its modes at k0 = port._k0_ref.

        β² = β_ref² + εr·μr (k0² - k0_ref²) for TE and TM modes and β = β_ref·k0/k0_ref for TEM modes, the
        same for a homogeneous port face and for a quasi-TEM mode of a port that is assumed homogeneous, whose
        effective permittivity is kept. TE and TEM modes keep their fields; the transverse E of a TM mode
        scales with β (E_t = -jβ/kc² ∇_t E_z). The modes are normalized again at k0.

        A WavePort keeps modes below cutoff as evanescent modes. A ModalPort only has propagating modes, so a
        mode below cutoff at k0 is left out (_check_modal_port_count reports a missing mode).
        """
        k_ref = port._k0_ref
        modes = []
        for ref in port.available_modes[k_ref]:
            beta = ref.beta_at(k0, port._ermur)
            if not isinstance(port, WavePort) and not np.real(beta**2) > 0:
                # [Written by Claude] Below cutoff a ModalPort keeps the propagating reference mode: its power
                # normalization holds, and ModalPort.get_beta gives the decaying β = -jα at k0.
                modes.append(ref)
                continue
            field = ref.modefield * ref.E_function.constant
            if ref.modetype == "TM":
                field = field.copy()
                field[: ref._nxy] *= beta / ref.beta
            mode = self._make_port_mode(port, field, beta, k0, freq, ref.modetype)
            mode.Z0 = ref.Z0
            modes.append(mode)
        port.available_modes[k0] = modes

    ############################################################
    #             SHARED JOB DISPATCH / ORCHESTRATION          #
    ############################################################

    def _dispatch_jobs(
        self,
        jobs: list[SimJob],
        parallel: bool,
        multi_processing: bool,
        n_workers: int,
        pool: "mp.pool.Pool | None" = None,
        nthreads: int | None = None,
    ) -> list[SimJob]:
        """Runs a batch of already-assembled SimJobs, choosing between
        single-threaded, multi-threaded, and multi-process dispatch. This is
        the shared core of run_sweep / run_scattered's group-solve step.

        For multi-processing, `pool` is normally supplied by the caller (see
        `_run_frequency_domain`) so that the same worker processes - and the
        per-worker `_worker_routine` they cache (e.g. AASDS's symbolic
        factorization) - are reused across every frequency group of a sweep
        instead of being torn down and rebuilt after each one. If no pool is
        supplied, a one-off pool is created for just this batch of jobs.
        """

        def run_job_single(job: SimJob) -> SimJob:
            A, bmat, ids, aux = job.get_Ab()
            solution, report = self.solveroutine.solve(
                A, bmat, ids, matrix_type=job.mtype, id=job.id, precon_dataset=job._precon, k0=job.k0, direct=self._direct,
                nthreads=nthreads,
            )
            report.add(**aux)
            job.submit_solution(solution, report)
            return job

        if not parallel:
            logger.info(f"Starting serial solve of {len(jobs)} jobs.")
            return [run_job_single(job) for job in jobs]

        if not multi_processing:
            thread_local = threading.local()

            def get_routine() -> SolveRoutine:
                if not hasattr(thread_local, "routine"):
                    worker_nr = int(threading.current_thread().name.split("_")[1]) + 1
                    thread_local.routine = self.solveroutine.duplicate()._configure_routine(
                        "MT", thread_nr=worker_nr
                    )
                return thread_local.routine

            def run_job(job: SimJob) -> SimJob:
                routine = get_routine()
                A, bmat, ids, aux = job.get_Ab()
                solution, report = routine.solve(
                    A, bmat, ids, matrix_type=job.mtype, id=job.id, precon_dataset=job._precon, k0=job.k0,
                    nthreads=nthreads,
                )
                report.add(**aux)
                job.submit_solution(solution, report)
                return job

            logger.info(
                f"Starting distributed solve of {len(jobs)} jobs with {n_workers} threads."
            )
            # [Written by Claude] Reset each worker's routine on the worker thread itself. scipy's SuperLU
            # frees a factorization only in the thread that created it, so a routine that is dropped or
            # reset in another thread keeps one factorization per worker allocated after every batch.
            def release_routine(barrier: threading.Barrier) -> None:
                try:
                    barrier.wait(timeout=60)  # one release task per worker thread
                except threading.BrokenBarrierError:
                    pass
                routine = thread_local.__dict__.pop("routine", None)
                if routine is not None:
                    routine.reset()

            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="WKR") as executor:
                try:
                    results = list(executor.map(run_job, jobs))
                finally:
                    barrier = threading.Barrier(n_workers)
                    for _ in range(n_workers):
                        executor.submit(release_routine, barrier)
            thread_local.__dict__.clear()
            return results

        logger.info(
            f"Starting distributed solve of {len(jobs)} jobs with {n_workers} processes in parallel"
        )
        run_job = partial(run_job_multi, nthreads=nthreads, device=self.solveroutine.device)
        if pool is not None:
            return pool.map(run_job, jobs)

        with self._open_worker_pool(n_workers) as owned_pool:
            return owned_pool.map(run_job, jobs)

    def _open_worker_pool(self, n_workers: int) -> "mp.pool.Pool":
        """Opens a multiprocessing pool for solving SimJobs.

        Callers that dispatch multiple batches of jobs (e.g. several
        frequency groups in one sweep) should open one pool here and reuse
        it across all batches, rather than opening/closing a pool per batch.
        Worker processes cache their own SolveRoutine (see `_worker_routine`
        in `run_job_multi`), so keeping the pool alive across batches lets
        that per-worker state - including a solver's cached symbolic
        factorization - survive between them.
        """
        if not _called_from_main_function():
            raise SimulationError(
                "Multiprocess support must be launched from your "
                "if __name__ == '__main__' guard in the top-level script."
            )
        # Worker processes start a fresh EMerge, so they get the thread count set with em.set_threads() here
        return mp.Pool(processes=n_workers, initializer=_init_worker_threads, initargs=(_threads._NTHREADS,))

    def _run_frequency_domain(
        self,
        assemble_fn: Callable,
        parallel: bool,
        n_workers: int,
        harddisc_path: str,
        frequency_groups: int,
        cache_harddisk: bool,
        multi_processing: bool,
        automatic_modal_analysis: bool,
        nthreads: int | None = None,
        post_process: Callable | None = None,
    ) -> tuple[list[SimJob], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """Shared assemble-then-solve loop used by run_sweep and run_scattered.

        [Written by Claude] post_process (optional) is called as post_process(jobs, materials) with every
        solved group. The group's right hand sides and material tensors are released right after it, so
        that a long sweep holds only one group of them at a time; the returned material list is then empty.

        assemble_fn is a bound assembler method (assemble_freq_matrix or
        assemble_scattering_matrix), called as:
            assemble_fn(self.basis, self.mat_assy, self.bc.boundary_conditions,
                        freq, cache_matrices=self.cache_matrices)

        Frequencies are grouped (per frequency_groups) so only one group's
        worth of matrices is held in memory at a time; each group is
        assembled, then solved via _dispatch_jobs, before moving to the next.
        """
        simulation_jobs: list[SimJob] = []
        material_set: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        job_counter = 1

        freq_groups = self._get_frequency_groups(frequency_groups)
        for i, group in enumerate(freq_groups):
            group_GHz = [f"{f / 1e9:.3f}GHz" for f in group]
            logger.trace(f"Frequency group ({i}): {group_GHz}")

        # I am not sure if this is supposed to be there
        self._compute_modes(sum(self.frequencies) / len(self.frequencies))

        # Frequency groups only exist to cap peak memory (one group's worth of
        # assembled matrices is held at a time); the solve side should still
        # behave like one continuous sweep. So for multi-processing, open a
        # single worker pool that spans every group instead of one per group -
        # otherwise the worker processes (and any per-worker solver state they
        # cache, e.g. AASDS's symbolic factorization) get discarded and
        # rebuilt from scratch after every group.
        pool_ctx = (
            self._open_worker_pool(n_workers)
            if parallel and multi_processing
            else nullcontext()
        )
        with pool_ctx as pool:
            for i_group, fgroup in enumerate(freq_groups):
                logger.info(f"Precomputing group {i_group}.")
                jobs = []

                for freq in fgroup:
                    logger.debug(f"Simulation frequency = {_format_freq(freq)}")

                    if automatic_modal_analysis:
                        self._compute_modes(freq)

                    job, mats = assemble_fn(
                        self.basis,
                        self.mat_assy,
                        self.bc.boundary_conditions,
                        freq,
                        cache_matrices=self.cache_matrices,
                        iterative=self._iterative
                    )
                    if cache_harddisk:
                        job.store_if_needed(harddisc_path)

                    job.id = job_counter
                    job_counter += 1
                    jobs.append(job)
                    material_set.append(mats)

                group_results = self._dispatch_jobs(
                    jobs, parallel, multi_processing, n_workers, pool=pool, nthreads=nthreads
                )
                simulation_jobs.extend(group_results)
                if post_process is not None:
                    self._post_process_group(post_process, group_results, material_set)

        return simulation_jobs, material_set

    # [Written by Claude]
    @staticmethod
    def _post_process_group(
        post_process: Callable,
        jobs: list[SimJob],
        material_set: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        """Post-processes one solved frequency group and releases what only the post-processing needed: the
        right hand sides of its jobs (one vector per port) and its material tensors (432 bytes per
        tetrahedron and frequency). Before, every frequency of a sweep kept them until the end of the sweep.
        """
        mats = material_set[-len(jobs):]
        del material_set[-len(jobs):]
        post_process(jobs, mats)
        for job in jobs:
            job.release_inputs()

    def _log_sim_reports(self) -> None:
        """Trace-logs every stored solve report. Shared tail of run_sweep /
        run_scattered / _run_adaptive_mesh."""
        for dataentry in self.data.sim.iterate():
            logger.trace(f"Sim variable: {dataentry.vars}")
            for item in dataentry.reports:
                item.logprint(logger.trace)

    ############################################################
    #                   MAIN SIMULATION FUNCTIONS              #
    ############################################################

    def _tri_materials(self, freq: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The material properties at freq on every surface triangle, taken from an adjacent tetrahedron.

        Returns:
            tuple: εr (with the loss tangent) and μr as (3, 3, n_tris), the conductivity (n_tris,) and the void
            flag (n_tets,)
        """
        self._generate_material_assignment()

        ertet = np.zeros((3, 3, self.mesh.n_tets), dtype=np.complex128)
        tandtet = np.zeros((3, 3, self.mesh.n_tets), dtype=np.complex128)
        urtet = np.zeros((3, 3, self.mesh.n_tets), dtype=np.complex128)
        condtet = np.zeros((3, 3, self.mesh.n_tets), dtype=np.complex128)
        void = np.zeros((self.mesh.n_tets), dtype=np.int8)

        for geo in self._state.all3d:
            if geo.properties.get(VoidAttribute):
                void[self.mesh.get_tetrahedra(geo.tags)] = 1

        # Evaluating the relavant function er, tand etc on these functions automatically
        # only assigned these material values to those arrays where they are valid.
        # The materials know (high coupling, I know) which tet-indices they are assigned to.
        # Take the material properties from the materials list.

        for mat, centers, ids in self.mat_assy.iter_materials():
            ertet = mat.er(freq, ertet, centers, ids)
            urtet = mat.ur(freq, urtet, centers, ids)
            tandtet = mat.tand(freq, tandtet, centers, ids)
            condtet = mat.cond(freq, condtet, centers, ids)

        # Compute the complex dielectric constant with the loss tangent.
        ertet = ertet * (1 - 1j * tandtet)

        # For boundary modes we need to know the material properties on the surfaces instead of in the tets.
        # We can use tri_to_tet to "ask" which tetrahedra are connected to the boundary triangle
        # and then use that value for our material assignment
        # Modal ports may only be connected to one tetrahedron so we can safely assume that the only
        # Assigned tet index is in array index 0.

        first, second = self.mesh.tri_to_tet
        itet = np.where(void[first] == 1, second, first)
        er, ur, cond = ertet[:, :, itet], urtet[:, :, itet], condtet[0, 0, itet]
        return er, ur, cond, void

    def modal_analysis(
        self,
        port: ModalPort,
        nmodes: int = 6,
        direct: bool = True,
        TEM: bool = False,
        target_kz: float | None = None,
        target_neff: float | None = None,
        freq: float | None = None,
        neff2_shifts: list[float] | None = None,
        follow: float | None = None,
    ) -> int:
        """Execute a modal analysis on a given ModalPort boundary condition.

        The modes found are stored on the port at this frequency, in the order of the port (ModalPort: by β, or by
        the distance to target_neff, the modes that match .align_modes(...) first). The sweep fixes its mode set
        from them (Microwave3D._port_modes).

        Args:
            port (ModalPort): The port object to execute the analysis for.
            nmodes (int, optional): The number of modes to solve for. Defaults to 6.
            direct (bool, optional): Whether to use the direct solver (LAPACK) if True. Otherwise it uses the iterative
                ARPACK solver, which requires an estimate of the propagation constant and is faster for a large number
                of degrees of freedom. Defaults to True.
            TEM (bool, optional): Whether to estimate the propagation constant assuming its a TEM transmission line.
                Defaults to False.
            target_kz (float | None, optional): The expected propagation constant to find a mode for (direct = False).
                Defaults to None.
            target_neff (float | None, optional): The expected effective mode index defined as kz/k0 (1.0 = free space,
                <1 = TE/TM, >1 = slow waves). Defaults to None.
            freq (float | None, optional): The desired frequency at which the mode is solved. If None then it uses the
                lowest frequency of the provided range. Defaults to None.
            neff2_shifts (list[float] | None, optional): Search for the modes closest to these values of
                neff² = β²/k0² (negative for evanescent modes, np.inf for the largest εr·μr of the port face)
                instead of around target_kz. Evanescent modes are kept. Used by the mode tracking of WavePort.
                Defaults to None.
            follow (float | None, optional): Keep, of all modes found around neff2_shifts, those that continue the
                tracked modes of the port with at least this overlap (ModalPort._pick_candidates), instead of the
                closest nmodes. Defaults to None.

        Returns:
            int: The number of modes found (propagating modes only for a ModalPort)
        """
        T0 = time.time()
        logger.info(f"Port {port.port_number}: Starting Mode Analysis for port {port}.")

        # First check if the boundary conditions are initialized.

        if self.bc._initialized_with_defaults is False:
            raise SimulationError(
                "Cannot run a modal analysis because no boundary conditions have been assigned."
            )

        # Initialize the FEM field and boundary condition data
        self._check_meshed()
        self._initialize_field()
        self._initialize_bc_data()

        if self.basis is None:
            raise SimulationError(
                "Cannot proceed, the current basis class is undefined."
            )

        logger.debug(" - retreiving material properties.")

        # If no simulation frequency is provided, use the lowest frequency
        if freq is None:
            freq = self.frequencies[0]

        # Materials is now a list of materials and in the materials themselves
        # They know what values are assigned to which index. This is not uniform
        # because coordinate dependent material properties/materials are possible.

        # Er, Tand, ur, and conductivity parameters are always 3 by 3 full
        # material property tensors per tetrahedron.
        # They are assumed constant within each tetrahedron.
        er, ur, cond, void = self._tri_materials(freq)

        # Align the port z-axis with the inward normal (into the non-void side), computed once for this analysis.
        inward_normal = self.mesh.inward_normal(port.tags, exclude_tets=void == 1)
        if sum(port.cs.zax.np * inward_normal) < 0:
            port.cs.flip_z()

        # A list of all the triangles that are part of the Port.
        itri_port = self.mesh.get_triangles(port.tags)
        # [Written by Claude] The triangles that carry the mode field: conductors (e.g. the inner conductor of a coax)
        # are PEC in the port eigenproblem, so their material does not count.
        itri_field = self._port_field_triangles(itri_port, cond)

        # Compute mean values for each material property.
        # These values are used to coarsely estimate what the
        # out of plane propagation constant may be.
        erp = er[:,:,itri_field]
        urp = ur[:,:,itri_field]
        ermean = np.mean(erp[erp > 0].flatten())
        urmean = np.mean(urp[urp > 0].flatten())
        ermax = np.max(erp.flatten())
        urmax = np.max(urp.flatten())
        # [Written by Claude] From the diagonal: the zero off-diagonal entries of an isotropic tensor are no minimum.
        # With them ermin = 0 and the mode search started at k0/sqrt(2), where an overmoded guide (WR-90 at
        # 40 GHz) returned two high order modes instead of TE10 and TE20.
        ermin = np.min(erp[[0, 1, 2], [0, 1, 2], :].flatten())
        urmin = np.min(urp[[0, 1, 2], [0, 1, 2], :].flatten())

        # [Written by Claude] A port face of one isotropic material (and one conductivity) has pure TE/TM/TEM modes
        # with β² = εr·μr·k0² - kc².
        er_iso = np.allclose(erp, erp[0, 0][None, None, :] * np.eye(3)[:, :, None])
        ur_iso = np.allclose(urp, urp[0, 0][None, None, :] * np.eye(3)[:, :, None])
        port._homogeneous = bool(
            er_iso and ur_iso
            and np.allclose(erp[0, 0], erp[0, 0, 0]) and np.allclose(urp[0, 0], urp[0, 0, 0])
            and np.allclose(cond[itri_field], cond[itri_field][0])
        )
        port._ermur = complex(np.mean(erp[0, 0] * urp[0, 0]))
        port._ermur_max = float(np.real(ermax * urmax))

        # Compute k0
        k0 = 2 * np.pi * freq / 299792458

        logger.debug(
            f" - mean(max): εr = {ermean:.2f}({ermax:.2f}), μr = {urmean:.2f}({urmax:.2f})"
        )

        # Assemble matrix A and B for the generalized eigenvalue problem: Ax = λBx
        Amatrix, Bmatrix, solve_ids, nlf = self.assembler.assemble_bma_matrices(
            self.basis, er, ur, cond, k0, port, self.bc, self.dofset
        )

        # [Written by Claude] to rebuild the modes of a homogeneous port at other frequencies
        port._mode_basis = (nlf, ur[:, :, itri_port], inward_normal)

        logger.debug(f"Total of {Amatrix.shape[0]} Degrees of freedom.")
        logger.debug(f"Applied frequency: {freq / 1e9:.2f}GHz")
        logger.debug(f"K0 = {k0} rad/m")

        # neff is the effective index for the port mode defined as kz = k0*neff
        # If specified, the search kz is k0*neff
        if target_neff is not None:
            target_kz = k0 * target_neff

        # If no target kz is provided, we first ask the port. In case of prior
        # Solves, the port can better estimate the port mote for this new frequency.
        # If there is no estimate we use a different value for TEM modes than TE modes
        # Which are fast modes as is the case with Waveguides for example.
        if target_kz is None:
            neff_estimate = port.neff_estimate(k0)
            if neff_estimate is not None:
                target_kz = neff_estimate * k0
            elif port.target_neff is not None:
                target_kz = port.target_neff * k0
            else:
                target_kz = ((ermax * urmax + ermin * urmin) / 2) ** 0.5 * 1.0 * k0

        logger.debug(f"Solving for {solve_ids.shape[0]} degrees of freedom.")

        # Only look at the real value
        target_kz = target_kz.real

        # Execute a boundary mode eigenvalue calculation (λ = -β²). [Written by Claude] Without neff2_shifts: the
        # propagating modes closest to target_kz. With them: the modes closest to the given β², evanescent modes
        # included (the mode tracking of WavePort).
        kmax2 = (k0**2 * ermax * urmax).real
        if neff2_shifts is None:
            eigen_values, eigen_modes, report = self.solveroutine.eig_boundary(
                Amatrix, Bmatrix, solve_ids, nmodes, [-(target_kz**2)], kmax2, direct, keep_evanescent=False,
            )
        else:
            lam_shifts = [-(kmax2 if np.isinf(n2) else n2 * k0**2) for n2 in neff2_shifts]
            eigen_values, eigen_modes, report = self.solveroutine.eig_boundary(
                Amatrix, Bmatrix, solve_ids, nmodes, lam_shifts, kmax2, direct,
                descending=bool(np.any(np.isinf(neff2_shifts))), every=follow is not None,
            )
            if follow is not None:
                is_xy = np.flatnonzero(solve_ids < nlf.n_xy)
                keep = port._pick_candidates(k0, -eigen_values, eigen_modes[is_xy], solve_ids[is_xy], follow)
                eigen_values, eigen_modes = eigen_values[keep], eigen_modes[:, keep]

        logger.debug(f"Eigenvalues: {np.sqrt(-eigen_values)} rad/m")

        # Store the material properties in the port.
        # Can't remember where this was used again.
        # I think nowhere.

        # port._er = er
        # port._ur = ur

        nmodes_found = eigen_values.shape[0]

        # [Written by Claude] The eigen solver returns an arbitrary basis of the modes of one eigenvalue.
        eigen_modes = self._orthogonalize_degenerate_modes(
            nlf, eigen_values, eigen_modes, solve_ids, k0, ur[:, :, itri_port], inward_normal
        )

        # [Written by Claude] A repeated analysis at the same frequency replaces the modes found before.
        port._discard_modes_at(k0)

        # [Written by Claude] A tracking step or a WavePort asks for more modes than the port has. The port picks its
        # modes from these candidates afterwards, so what is logged here is only of interest for debugging.
        user_level = "INFO" if neff2_shifts is None else "DEBUG"
        n_evanescent = 0

        # For each found mode
        for i in range(nmodes_found):
            # The E-field must
            Emode = np.zeros((nlf.n_field,), dtype=np.complex128)
            eigenmode = eigen_modes[:, i]
            Emode[solve_ids] = np.squeeze(eigenmode)

            # Compute the out of plane propagation constant
            beta = np.emath.sqrt(-eigen_values[i])
            # [Written by Claude] The branch with Im(β) <= 0: an evanescent mode (β = -jα) decays along its
            # direction of propagation, as a lossy mode does.
            if np.imag(beta) > 0:
                beta = np.conj(beta)
            # beta = min(k0 * np.sqrt(ermax * urmax), beta_base)

            # [Written by Claude] A ModalPort only holds propagating modes. In a lossy port face an evanescent mode has
            # a small Re(β), and so a tiny power of either sign: normalized to 1 W it had an impedance of many kΩ.
            if not isinstance(port, WavePort) and np.real(beta**2) <= 0:
                n_evanescent += 1
                continue
            logger.debug(f"Candidate mode {i + 1}/{nmodes_found}: β = {beta:.3f} rad/m")

            # The eigenproblem is solved for e_t = beta E_t and e_z = -j E_z (fields ~ exp(-j beta z)),
            # so E_t = e_t / beta and E_z = j e_z.
            Emode[: nlf.n_xy] = Emode[: nlf.n_xy] / beta
            Emode[nlf.n_xy :] = Emode[nlf.n_xy :] * 1j

            # [Written by Claude] The sign and phase of the eigenvector are arbitrary: the canonical gauge fixes them
            # mesh independently. A positive terminal voltage (TEM, below), the alignment vectors of the port (the
            # mode set, ModalPort._order_candidates) and the phase of a tracked mode (_continue_tracks) take precedence.
            Emode, quality = self._gauge_mode_field(port, nlf, Emode, inward_normal)
            if quality < GAUGE_QUALITY_WARNING and neff2_shifts is None and not port.alignment_vectors:
                logger.warning(
                    f"{port}: mode {i + 1} has a very small overlap with the gauge test field "
                    f"(quality {quality:.1e}); its sign may not be consistent between meshes. "
                    "Define the polarization with port.align_modes(...) to be sure."
                )

            # These return field interpolation class objects.
            portfE = nlf.interpolate_Ef(Emode)
            portfH = nlf.interpolate_Hf(Emode, k0, ur[:, :, itri_port], beta)

            logger.debug("Inferring port mode type...")

            tri_centers = self.mesh.tri_centers[
                :, self.mesh.get_triangles(port.selection.tags)
            ]

            Efxy = portfE.calcExy(
                tri_centers[0, :], tri_centers[1, :], tri_centers[2, :]
            )
            Efz = portfE.calcEz(tri_centers[0, :], tri_centers[1, :], tri_centers[2, :])
            Hfxy = portfH.calcHxy(
                tri_centers[0, :], tri_centers[1, :], tri_centers[2, :]
            )
            Hfz = portfH.calcHz(tri_centers[0, :], tri_centers[1, :], tri_centers[2, :])

            Exy = np.max(np.abs(Efxy))
            Ez = np.max(np.abs(Efz))
            Hxy = np.max(np.abs(Hfxy))
            Hz = np.max(np.abs(Hfz))

            logger.debug(f".. Ez/Exy = {Ez / Exy:.3f}")
            logger.debug(f".. Hz/Hxy = {Hz / Hxy:.3f}")

            TE = False
            TM = False
            if Ez / Exy < self._settings.qtem_limit:
                TE = True
            if Hz / Hxy < self._settings.qtem_limit:
                TM = True

            if TE and TM:
                mode_type = "TEM"
            elif TE:
                mode_type = "TE"
            elif TM:
                mode_type = "TM"
            else:
                mode_type = "TEM"

            logger.debug(f".. Mode type = {mode_type}")

            # Figure out if TE, TM, or TEM mode
            if port.forced_modetype is not None and port.forced_modetype.lower().strip() != 'any':
                if port.forced_modetype == "TEM" and not isinstance(port, WavePort):
                    # [Written by Claude] A ModalPort forced to TEM treats its modes as (quasi-)TEM, also when
                    # Ez or Hz exceeds settings.qtem_limit (e.g. a dispersive microstrip mode)
                    if mode_type != "TEM":
                        logger.debug(f".. Treating the {mode_type} mode as quasi-TEM (modetype='TEM').")
                        mode_type = "TEM"
                elif port.forced_modetype != mode_type and follow is None:
                    # A mode that is followed was selected at the reference frequency. Its type may change on the way:
                    # Ez and Hz of a microstrip mode rise with frequency.
                    logger.debug(
                        f".. Ignoring port mode({mode_type}) because its not a {port.forced_modetype} mode."
                    )
                    continue

            # Finally add the mode to the port as a valid port mode.
            mode = port.try_add_mode(Emode, portfE, portfH, beta, k0, freq=freq)

            # Mode is None if the mode energy is considered too.
            if mode is None:
                continue

            mode.modetype = mode_type
            mode._nxy = nlf.n_xy
            evanescent = abs(np.imag(beta)) > abs(np.real(beta))

            # Port power normalization. Rescaling or flipping the mode cannot change the sign of its power,
            # so a non-positive flux into the model means E and H (or the normal) are inconsistent.
            if isinstance(port, WavePort):
                # [Written by Claude] |1/2 ∬ (e × h)·n dS| = 1, which is the power of a lossless propagating mode and
                # also normalizes evanescent modes (whose power is 0). It is the normalization of the projection
                # WavePort uses for the S-parameters.
                power = compute_modal_power_flux(nlf, portfE, portfH, inward_normal)
                logger.debug(f".. Port mode flux = {power:.3e} [W], beta = {beta:.3f}, inward normal = {inward_normal}")
                if abs(np.imag(beta)) < 1e-3 * abs(np.real(beta)):  # clearly propagating
                    p_real = compute_avg_power_flux(nlf, portfE, portfH, inward_normal)
                    if p_real <= 0.0:
                        logger.error(
                            f"{port}: mode {i + 1} ({mode_type}, beta = {beta:.3f} rad/m) carries {p_real:.3e} W "
                            f"along the inward normal {inward_normal}. Its fields or the port orientation are inconsistent."
                        )
                mode.normalize_power(np.abs(power))
                if evanescent:
                    # No characteristic impedance for a mode without power
                    continue
            else:
                power = compute_avg_power_flux(nlf, portfE, portfH, inward_normal)
                logger.debug(f".. Port power flux = {power:.3e} [W], inward normal = {inward_normal}")
                # [Written by Claude] An evanescent candidate (the mode tracking of a sweep solves around predicted
                # β² and keeps evanescent modes) carries no power: no error, and no characteristic impedance.
                if power <= 0.0 and not evanescent:
                    logger.error(
                        f"{port}: mode {i + 1} ({mode_type}, beta = {beta:.3f} rad/m) carries {power:.3e} W "
                        f"along the inward normal {inward_normal}. Its fields or the port orientation are inconsistent."
                    )
                mode.normalize_power(np.abs(power))
                if evanescent:
                    continue
            # After normalization the mode carries 1 W.
            power = 1.0

            # [Written by Claude] A propagating mode between two conductors that is not labelled TEM (a dispersive
            # quasi-TEM mode, e.g. microstrip at high frequency, where Hz exceeds settings.qtem_limit) gets its Z0
            # from the integration lines like a TEM mode; it keeps its label.
            between_conductors = (
                not (mode_type == "TEM" or TEM) and not evanescent
                and self._port_islands(port, cond)[1] is not None
            )
            if not (mode_type == "TEM" or TEM or between_conductors):
                if not evanescent:
                    self._single_conductor_impedance(port, mode, itri_port, cond, inward_normal)
                continue

            # Final port post processing. If the port is to be considered a TEM mode port:
            if mode_type == "TEM" or TEM or between_conductors:
                if not between_conductors:
                    mode.modetype = "TEM"

                impedance_type = port.impedance_definition

                voltage = 0.0
                current = 0.0

                # Find so called conductor islands. For TEM modes these are groups of vertices that make up the
                # different port conductors.
                island_group_1 = None
                island_group_2 = None

                if "V" in impedance_type:
                    # Voltage needs to be calculated. Either find an integration line or take the predefined one.
                    if len(port.voltage_integration_line) > 0:
                        line = port.voltage_integration_line[0]
                    else:
                        island_group_1, island_group_2, fresh = self._port_islands(port, cond)
                        if island_group_1 is None or island_group_2 is None:
                            if fresh:
                                logger.warning(
                                    "Skipping characteristic impedance calculation."
                                )
                            continue

                        nodes1 = self.mesh.nodes[:, island_group_1]
                        nodes2 = self.mesh.nodes[:, island_group_2]
                        path = centre_voltage_path(self.mesh, itri_port, island_group_1, island_group_2)
                        line = Line.from_points(path[:, 0], path[:, 1], 101)
                        port.voltage_integration_line.append(line)

                    line_centers = np.array(line.cmid)

                    logger.debug(
                        f"Integrating portmode from {line_centers[:, 0]} to {line_centers[:, -1]}"
                    )
                    voltage = line.line_integral(mode.E_function)

                # If the Current needs to be computed, either find the integration line or use the predefined one.
                if "I" in impedance_type:
                    if len(port.current_integration_line) > 0:
                        intline = port.current_integration_line[0]
                    else:
                        if island_group_1 is None or island_group_2 is None:
                            island_group_1, island_group_2, fresh = self._port_islands(port, cond)
                        else:
                            fresh = False
                        if island_group_1 is None or island_group_2 is None:
                            if fresh:
                                logger.warning(
                                    "Skipping characteristic impedance calculation."
                                )
                            continue
                        path = construct_pec_contour(
                            self.mesh,
                            itri_port,
                            set(island_group_1),
                            inward_normal,
                            alpha=0.2,
                        )
                        intline = (
                            Line(path[0, :], path[1, :], path[2, :])
                            .subsample(20)
                            .smooth(5)
                        )
                        port.current_integration_line.append(intline)
                    current = intline.line_integral(mode.H_function.calcHxy)

                # Align mode polarity to positive voltage
                if voltage < 0:
                    mode.flip_polarity()
                mode.voltage_signed = "V" in impedance_type

                logger.debug(
                    f".. U={voltage:.3f}[V], I={1000 * current:.3f}[mA], Power={power:.3F}[W]"
                )
                voltage = np.abs(voltage)
                current = np.abs(current)
                power = np.abs(power)

                if impedance_type == "PV":
                    mode.Z0 = abs(voltage**2 / (2 * power))
                elif impedance_type == "PI":
                    mode.Z0 = 2 * np.abs(power) / (np.abs(current) ** 2)
                elif impedance_type == "VI":
                    mode.Z0 = np.abs(voltage) / np.abs(current)

                logger.log(user_level, f"Candidate mode {i + 1}: Z0 = {mode.Z0:.1f} Ω ({impedance_type})")

        # [Written by Claude] In the order of the port; a user's analysis (no shifts) also by the alignment vectors
        self._align_degenerate_modes(port, k0)
        port._order_candidates(k0, align=neff2_shifts is None)

        # [Written by Claude] Z0 of the TEM modes on an adaptively refined 2D mesh of the port face (optional),
        # after the port ordered its modes: it takes the first modes the port wants (hertzon).
        if self._settings.mw_port_zo_refine:
            # hertzon: the number of modes of a user's analysis, which refine_port_impedance converges (main no longer
            # keeps it on the port since 3.0.8)
            if neff2_shifts is None:
                port._nmodes_solved = max(getattr(port, "_nmodes_solved", 0), nmodes)
            try:
                from .port_impedance import refine_port_impedance
                refine_port_impedance(self, port, k0, itri_port, er, ur, cond, inward_normal)
            except Exception as err:  # the 3D-mesh Z0 stays
                logger.opt(exception=err).warning(
                    f"{port}: refined port impedance failed ({err}); keeping Z0 of the 3D mesh.")
        found = len(port.available_modes.get(k0, []))
        if found == 0 and follow is None and not isinstance(port, WavePort):
            logger.warning(f"Port {port.port_number}: no propagating mode at {freq / 1e9:.4g} GHz.")
        if n_evanescent:
            logger.debug(f"Port {port.port_number}: ignored {n_evanescent} evanescent mode(s), not used by a ModalPort.")
        logger.log(user_level, f"Port {port.port_number}: modal analysis found {found} candidate mode(s).")

        T2 = time.time()
        logger.info(f"Elapsed time = {(T2 - T0):.2f} seconds.")
        return found

    # [Written by Claude] run_sweep / run_scattered solve one frequency point at a time; the *_distributed versions
    # solve several at once. The old positional order of both, for scripts that still pass parallel=True.
    _LEGACY_SWEEP_ARGS = (
        "parallel", "n_workers", "harddisc_path", "frequency_groups", "cache_harddisk", "multi_processing",
        "automatic_modal_analysis", "nthreads",
    )
    _LEGACY_SCATTERED_ARGS = (
        "parallel", "n_workers", "cache_harddisk", "harddisc_path", "frequency_groups", "multi_processing",
        "automatic_modal_analysis", "nthreads",
    )

    @staticmethod
    def _legacy_parallel_options(
        method: str, order: tuple[str, ...], args: tuple, kwargs: dict[str, Any], opts: dict[str, Any]
    ) -> dict[str, Any]:
        """Maps the deprecated parallel, n_workers and multi_processing arguments of run_sweep / run_scattered
        onto the options of the shared driver, and warns with the replacement call."""
        if len(args) > len(order):
            raise TypeError(f"{method}() takes at most {len(order)} positional arguments")
        unknown = set(kwargs) - {"parallel", "n_workers", "multi_processing", "_reset_solvers"}
        if unknown:
            raise TypeError(f"{method}() got an unexpected keyword argument '{min(unknown)}'")
        opts = {"parallel": False, "n_workers": 2, "multi_processing": False, **opts}
        opts.update(zip(order, args))
        opts.update(kwargs)

        if opts["parallel"]:
            process = ", worker_type='process'" if opts["multi_processing"] else ""
            logger.warning(
                f"{method}(parallel=True) is deprecated: the solver already uses several threads for each frequency. "
                f"To solve several frequency points at the same time, use "
                f"{method}_distributed(n_workers={opts['n_workers']}{process})."
            )
        else:
            logger.warning(
                f"{method}() no longer takes parallel, n_workers or multi_processing, they are ignored. "
                f"To solve several frequency points at the same time, use {method}_distributed()."
            )
        return opts

    @staticmethod
    def _check_worker_type(worker_type: str) -> bool:
        """Returns whether the workers are processes."""
        if worker_type not in ("thread", "process"):
            raise ValueError(f"worker_type must be 'thread' or 'process', not {worker_type!r}.")
        return worker_type == "process"

    def run_sweep(
        self,
        *_legacy_args: Any,
        nthreads: int | None = None,
        frequency_groups: int = -1,
        cache_harddisk: bool = False,
        harddisc_path: str = "EMergeSparse",
        automatic_modal_analysis: bool = True,
        **_legacy_kwargs: Any,
    ) -> MWData:
        """Executes a frequency domain study, solving the frequency points one after another.

        Each solve uses nthreads CPU threads (for solvers that support it). To solve several frequency
        points at the same time, use run_sweep_distributed().

        The matrices of all frequency points are assembled before they are solved. frequency_groups limits
        how many are held in memory at once: with 11 frequencies in groups of 4, the frequency indices
        [[1,2,3,4],[5,6,7,8],[9,10,11]] are assembled and solved in turn. cache_harddisk writes the
        assembled matrices to disk instead.

        Args:
            nthreads (int | None, optional): The number of CPU threads of the solver, for solvers that
                support it (see Solver.set_nthreads). None keeps the solver's own setting. Defaults to None.
            frequency_groups (int, optional): The number of frequency points in a solve group. -1 is all. Defaults to -1.
            cache_harddisk (bool, optional): Cache the assembled matrices on disk instead of in memory. Defaults to False.
            harddisc_path (str, optional): The cached matrix path name. Defaults to 'EMergeSparse'.
            automatic_modal_analysis (bool, optional): Automatically compute port modes. Defaults to True.

        Raises:
            SimulationError: An error associated witha a problem during the simulation.

        Returns:
            MWData: The dataset.
        """
        opts: dict[str, Any] = {
            "harddisc_path": harddisc_path, "frequency_groups": frequency_groups, "cache_harddisk": cache_harddisk,
            "automatic_modal_analysis": automatic_modal_analysis, "nthreads": nthreads,
        }
        if _legacy_args or _legacy_kwargs:
            opts = self._legacy_parallel_options(
                "run_sweep", self._LEGACY_SWEEP_ARGS, _legacy_args, _legacy_kwargs, opts
            )
        return self._run_sweep(**opts)

    def run_sweep_distributed(
        self,
        n_workers: int = 2,
        nthreads: int | None = None,
        frequency_groups: int = -1,
        cache_harddisk: bool = False,
        harddisc_path: str = "EMergeSparse",
        worker_type: Literal["thread", "process"] = "thread",
        automatic_modal_analysis: bool = True,
    ) -> MWData:
        """Executes a frequency domain study, solving n_workers frequency points at the same time.

        Each worker solves one frequency point with nthreads CPU threads (for solvers that support it), so the
        sweep uses up to n_workers * nthreads threads in total. Every worker holds its own factorization, so
        the memory use grows with n_workers. This is faster than run_sweep() when one solve does not use all
        cores efficiently, e.g. for small models with many frequency points.

        The matrices of all frequency points are assembled before they are solved. frequency_groups limits
        how many are held in memory at once: with 11 frequencies in groups of 4, the frequency indices
        [[1,2,3,4],[5,6,7,8],[9,10,11]] are assembled and solved in turn. cache_harddisk writes the
        assembled matrices to disk instead.

        Args:
            n_workers (int, optional): The number of frequency points solved at the same time. Defaults to 2.
            nthreads (int | None, optional): The number of CPU threads of each worker's solver, for solvers that
                support it (see Solver.set_nthreads). None keeps the solver's own setting. Defaults to None.
            frequency_groups (int, optional): The number of frequency points in a solve group. -1 is all. Defaults to -1.
            cache_harddisk (bool, optional): Cache the assembled matrices on disk instead of in memory. Defaults to False.
            harddisc_path (str, optional): The cached matrix path name. Defaults to 'EMergeSparse'.
            worker_type (Literal["thread", "process"], optional): Whether the workers are threads or separate
                processes (slower on most machines). Defaults to "thread".
            automatic_modal_analysis (bool, optional): Automatically compute port modes. Defaults to True.

        Raises:
            SimulationError: An error associated witha a problem during the simulation.

        Returns:
            MWData: The dataset.
        """
        return self._run_sweep(
            True, n_workers, harddisc_path, frequency_groups, cache_harddisk, self._check_worker_type(worker_type),
            automatic_modal_analysis, nthreads,
        )

    def _run_sweep(
        self,
        parallel: bool = False,
        n_workers: int = 2,
        harddisc_path: str = "EMergeSparse",
        frequency_groups: int = -1,
        cache_harddisk: bool = False,
        multi_processing: bool = False,
        automatic_modal_analysis: bool = True,
        nthreads: int | None = None,
        _reset_solvers: bool = True,
    ) -> MWData:
        """The frequency domain study behind run_sweep (parallel=False) and run_sweep_distributed (parallel=True)."""
        self._completed = False
        self._simstart = time.time()
        self.solveroutine.symmetry_limit = self._settings.sim_symmetry_limit

        harddisc_path = str(self._state.modelpath / harddisc_path)

        self._check_frequency_sanity()

        logger.info(
            f"Starting frequency domain simulation (#tets = {self.mesh.n_tets:,})"
        )
        self._initialize_field()
        self._initialize_bc_data()

        self._check_meshed()
        self._check_physics()

        if self.basis is None:
            raise SimulationError(
                "Cannot proceed, the simulation basis class is undefined."
            )

        if self._settings.check_ram:
            _check_ram(self.mesh.n_tets, n_workers, parallel)

        logger.debug("Resolving material assingments.")
        self._generate_material_assignment()

        # [Written by Claude] Each frequency group is post-processed as soon as it is solved (see
        # _post_process_group), so a sweep no longer holds the right hand sides and material tensors of all
        # its frequencies until the end.
        # The port powers are computed for each group, from the port modes its frequencies were solved with.
        conservation = _SweepConservation()
        simulation_jobs, _ = self._run_frequency_domain(
            self.assembler.assemble_freq_matrix,
            parallel,
            n_workers,
            harddisc_path,
            frequency_groups,
            cache_harddisk,
            multi_processing,
            automatic_modal_analysis,
            nthreads,
            post_process=partial(self._post_process_sweep_group, conservation),
        )

        if _reset_solvers:
            self.solveroutine.reset()

        logger.info("Solving complete")

        for freq, job in zip(self.frequencies, simulation_jobs):
            self.data.setreport(job.reports, freq=freq, **self._params)
        self._log_sim_reports()

        self._finish_post_process(conservation.not_conserved, conservation.margin)
        self._completed = True
        return self.data

    # [Written by Claude]
    def _post_process_sweep_group(
        self,
        conservation: "_SweepConservation",
        jobs: list[SimJob],
        materials: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        """_post_process of one frequency group of _run_sweep. With settings.mw_sweep_fields off, the field
        solutions of the group are dropped afterwards and only the S-parameters and port data are kept."""
        fields = self._post_process(jobs, materials, finish=False, _conservation=conservation)
        if not self._settings.mw_sweep_fields:
            for fielddata in fields:
                fielddata._fields = dict()

    def solve_cnosdd(
        self,
        frequency: float,
        domains: list[GeoVolume],
        ports: list[int | float] | None = None,
        solver: SolverName = 'gmres',
    ) -> MWData:
        """Conformal, Non-overlapping Schwarz Domain Decomposition solve

        Args:
            frequency (float): The simulation frequency.
            domains (list[GeoVolume]): The domain partition.
            ports (list[int | float] | None, optional): Which driven ports'
                smat_index values to excite and solve for. Each requested port
                costs one full DD/GMRES solve (subdomain factorizations are
                reused across ports, but the Krylov solve itself is not).
                Defaults to None, meaning every driven port -- equivalent to a
                full port sweep, so pass an explicit subset to avoid that cost
                during DD development/testing.
            solver (SolverName, optional): The Krylov solver of the interface problem. Defaults to 'gmres'.

        Returns:
            MWData: The dataset.
        """

        self._completed = False
        self._simstart = time.time()
        self.solveroutine.symmetry_limit = self._settings.sim_symmetry_limit

        logger.info(
            f"Starting frequency domain simulation (#tets = {self.mesh.n_tets:,})"
        )
        self._initialize_field()
        self._initialize_bc_data()

        self._check_meshed()
        self._check_physics()

        if self.basis is None:
            raise SimulationError(
                "Cannot proceed, the simulation basis class is undefined."
            )

        logger.debug("Resolving material assingments.")
        self._generate_material_assignment()

        all_ports = self.bc.oftype(PortBC)
        for port in all_ports:
            port.active = False

        # I am not sure if this is supposed to be there
        self._compute_modes(frequency)

        driven = [(p, i, m) for p, i, m in self.bc.iter_port_modes() if p.driven]
        if ports is not None:
            driven = [(p, i, m) for p, i, m in driven if i in ports]
        if not driven:
            raise SimulationError(
                "solve_cnosdd: no driven ports match the requested `ports` selection."
            )

        from .assembly.cnosdd_assembler import CNOSDDAssembler
        from scipy.sparse.linalg import LinearOperator, gmres

        assembler = CNOSDDAssembler(self._settings)

        cnosdata, er, ur, cond = assembler.assemble_freq_matrix(
            self.basis, self.mat_assy, self.bc.boundary_conditions, frequency, domains
        )

        logger.info('Starting domain decomposition routine.')

        from ...solvers.domain_decomposition import Factorization

        As = [cnosdata.get_matrix(i) for i in range(cnosdata.n_doms)]
        Zs = [cnosdata.get_zmat(i) for i in range(cnosdata.n_intf)]

        facts: list[Factorization] = []
        for i, Amat in enumerate(As):
            logger.info(f'Factorizing submatrix A{i}')
            F = Factorization()
            F.factorize(Amat, None)
            facts.append(F)

        Rm_cache: dict[tuple[int, int], object] = {}
        for idom in range(cnosdata.n_doms):
            for id2 in cnosdata.domlink[idom]:
                i_itf = cnosdata.itfmap[(idom, id2)]
                Rm_cache[(idom, id2)] = cnosdata.get_Rm(idom, i_itf)

        keys = list(cnosdata.gs.keys())
        sizes = [cnosdata.get_g(key).shape[0] for key in keys]
        offsets = np.cumsum([0] + sizes)
        n_total = offsets[-1]

        def pack(gdict: dict) -> np.ndarray:
            z = np.zeros(n_total, dtype=np.complex128)
            for key, o0, o1 in zip(keys, offsets[:-1], offsets[1:]):
                z[o0:o1] = gdict[key]
            return z

        def unpack(z: np.ndarray) -> dict:
            return {key: z[o0:o1] for key, o0, o1 in zip(keys, offsets[:-1], offsets[1:])}

        def sweep(g_local: dict, bs: list[np.ndarray], include_b: bool) -> dict:
            g_out = {}
            for idom in range(cnosdata.n_doms):
                bsolve = bs[idom].copy() if include_b else np.zeros_like(bs[idom])

                for id2 in cnosdata.domlink[idom]:
                    Rm = Rm_cache[(idom, id2)]
                    bsolve = bsolve + Rm.T @ g_local[(idom, id2)]

                xsolve, _ = facts[idom].solve(bsolve)

                for id2 in cnosdata.domlink[idom]:
                    Rm = Rm_cache[(idom, id2)]
                    i_itf = cnosdata.itfmap[(idom, id2)]
                    g_out[(id2, idom)] = -g_local[(idom, id2)] + 2 * Zs[i_itf] * (Rm @ xsolve)

            return g_out

        g0 = {key: np.zeros_like(cnosdata.get_g(key)) for key in keys}

        solutions: dict[int | float, np.ndarray] = {}

        for active_port, smat_index, mode_nr in driven:
            logger.info(f'DD solve for port smat_index={smat_index}')
            bs = [cnosdata.get_b(smat_index, i) for i in range(cnosdata.n_doms)]

            c_dict = sweep(g0, bs, include_b=True)
            c = pack(c_dict)

            def matvec(z: np.ndarray, bs=bs) -> np.ndarray:
                g_local = unpack(z)
                Mg = sweep(g_local, bs, include_b=False)
                return z - pack(Mg)

            op = LinearOperator((n_total, n_total), matvec=matvec, dtype=np.complex128)

            iteration_counter = {'n': 0}
            total_solve_time = 0.0
            g_star, info, solve_time = _solve_krylov(
                op, c,
                solver=solver,
                rtol=1e-8,
                maxiter=200,
                restart=30,
            )
            logger.info(f'Total DD Krylov solve time across {len(driven)} port(s): {total_solve_time:.3f}s')

            if info != 0:
                logger.warning(f'GMRES did not fully converge for port {smat_index} (info={info}).')
            else:
                logger.info(f'GMRES converged in {iteration_counter["n"]} iterations for port {smat_index}.')

            gs = unpack(g_star)

            xsolves: list[np.ndarray] = []
            for idom in range(cnosdata.n_doms):
                bsolve = bs[idom].copy()
                for id2 in cnosdata.domlink[idom]:
                    Rm = Rm_cache[(idom, id2)]
                    bsolve = bsolve + Rm.T @ gs[(idom, id2)]
                xsolve, _ = facts[idom].solve(bsolve)
                xsolves.append(xsolve)

            x_global = np.zeros(cnosdata.dof_all.shape[0], dtype=np.complex128)
            dof_count = np.zeros(cnosdata.dof_all.shape[0], dtype=np.complex128)

            for idom in range(cnosdata.n_doms):
                local_full = np.zeros(cnosdata.Rsd[idom].shape[0], dtype=np.complex128)
                local_full[cnosdata.dof_solve_dom[idom]] = xsolves[idom]
                x_global += cnosdata.Rsd[idom].T @ local_full

                local_mask = np.zeros(cnosdata.Rsd[idom].shape[0], dtype=np.complex128)
                local_mask[cnosdata.dof_solve_dom[idom]] = 1.0
                dof_count += cnosdata.Rsd[idom].T @ local_mask

            dof_count[dof_count == 0] = 1.0
            x_global = x_global / dof_count

            solutions[smat_index] = x_global

        job = CNOSDDSimJob(A=None, b_vectors=None, freq=frequency, symmetric=True)
        job.freq = frequency
        job._solutions_dict = solutions

        self.data.setreport(job.reports, freq=frequency, **self._params)
        self._log_sim_reports()

        self._post_process([job], [(er, ur, cond)], excited_smat_indices=list(solutions.keys()))
        self._completed = True
        return self.data

    def _store_cnosdd_solution(
        self,
        x_global: np.ndarray,
        frequency: float,
        materials: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Stores a single CNOSDD solve result as one MWScalar + MWField entry.

        Uses the _mode_field storage path (same as eigenmode()) rather than the
        _fields/port_modes/excitation machinery, since CNOSDD currently produces
        one fixed field vector with no per-port recombination needed.
        """
        if self.basis is None:
            raise SimulationError("Cannot store CNOSDD solution: basis is undefined.")

        k0 = 2 * np.pi * frequency / C0

        scalardata = self.data.scalar.new(freq=frequency, **self._params)
        scalardata.k0 = k0
        scalardata.freq = frequency

        fielddata = self.data.field.new(freq=frequency, **self._params)
        fielddata.freq = frequency
        fielddata.basis = self.basis
        fielddata._mode_field = x_global   # <-- bypasses _fields/excitation entirely

        if materials is not None:
            er, ur, cond = materials
            fielddata._der = np.squeeze(er[0, 0, :])
            fielddata._dur = np.squeeze(ur[0, 0, :])
            fielddata._dsig = np.squeeze(cond[0, 0, :])

        self._state.set_modified()
        logger.info(f"Stored CNOSDD solution at {_format_freq(frequency)}.")

    # [Written by Claude]
    def run_adaptive_sweep(
        self,
        parallel: bool = False,
        n_workers: int = 2,
        n_initial: int = 5,
        tol: float = 5e-3,
        max_samples: int = 100,
        harddisc_path: str = "EMergeSparse",
        frequency_groups: int = -1,
        cache_harddisk: bool = False,
        multi_processing: bool = False,
        automatic_modal_analysis: bool = True,
        nthreads: int | None = None,
    ) -> MWData:
        """Executes an adaptive frequency domain study over the range of the set frequencies.

        The S-matrix is modelled by a rational (AAA) fit through the samples. Each iteration
        compares the new model with the previous one and adds samples where they disagree
        most, until the estimated error is below tol for two consecutive iterations.
        With parallel=True, every interval whose estimated error exceeds tol is refined
        at once, in batches of up to n_workers frequencies.

        Use .model_S(i,j) / .model_Smat() on the resulting data for a dense frequency response.

        Args:
            parallel (bool, optional): Solve batches of frequencies in parallel. Defaults to False.
            n_workers (int, optional): The number of workers. Defaults to 2.
            n_initial (int, optional): The number of equidistant initial samples. Defaults to 5.
            tol (float, optional): Absolute tolerance on the S-parameters. Defaults to 5e-3.
            max_samples (int, optional): Maximum total number of samples. Defaults to 100.
            harddisc_path (str, optional): The cached matrix path name. Defaults to 'EMergeSparse'.
            frequency_groups (int, optional): The number of frequency points in a solve group. Defaults to -1.
            cache_harddisk (bool, optional): Cache the matrices on the hard disk. Defaults to False.
            multi_processing (bool, optional): Whether to use multiprocessing instead of multi-threaded (slower on most machines).
            automatic_modal_analysis (bool, optional): Automatically compute port modes. Defaults to True.
            nthreads (int | None, optional): The preferred number of CPU threads of the solver, for solvers that
                support it (see Solver.set_nthreads). None keeps the solver's own setting. Defaults to None.

        Returns:
            MWData: The dataset.
        """
        f_target = list(self.frequencies)
        sampler = AdaptiveFrequencySampler(
            min(f_target),
            max(f_target),
            tol,
            batch_size=n_workers if parallel else 1,
            max_samples=max_samples,
        )

        freqs = sampler.initial(max(n_initial, n_workers if parallel else 0))
        while freqs:
            logger.info(f"Adaptive sweep: solving at {[_format_freq(f) for f in freqs]}")
            n_before = self.data.scalar.n
            self.frequencies = freqs
            self._run_sweep(
                parallel,
                n_workers=n_workers,
                harddisc_path=harddisc_path,
                frequency_groups=frequency_groups,
                cache_harddisk=cache_harddisk,
                multi_processing=multi_processing,
                automatic_modal_analysis=automatic_modal_analysis,
                nthreads=nthreads,
                _reset_solvers=False,
            )
            entries = list(self.data.scalar.iter())[n_before:]
            for e in entries:
                e._aaa_tol = sampler.fit_tol
            sampler.add([e.freq for e in entries], np.array([e.Sp for e in entries]))
            freqs = sampler.propose()

        self.frequencies = f_target
        self.solveroutine.reset()
        return self.data

    def run_scattered(
        self,
        *_legacy_args: Any,
        nthreads: int | None = None,
        frequency_groups: int = -1,
        cache_harddisk: bool = False,
        harddisc_path: str = "EMergeSparse",
        automatic_modal_analysis: bool = True,
        **_legacy_kwargs: Any,
    ) -> MWData:
        """Executes a scattered field simulation, solving the frequency points one after another.

        Each solve uses nthreads CPU threads (for solvers that support it). To solve several frequency
        points at the same time, use run_scattered_distributed().

        The matrices of all frequency points are assembled before they are solved. frequency_groups limits
        how many are held in memory at once: with 11 frequencies in groups of 4, the frequency indices
        [[1,2,3,4],[5,6,7,8],[9,10,11]] are assembled and solved in turn. cache_harddisk writes the
        assembled matrices to disk instead.

        Args:
            nthreads (int | None, optional): The number of CPU threads of the solver, for solvers that
                support it (see Solver.set_nthreads). None keeps the solver's own setting. Defaults to None.
            frequency_groups (int, optional): The number of frequency points in a solve group. -1 is all. Defaults to -1.
            cache_harddisk (bool, optional): Cache the assembled matrices on disk instead of in memory. Defaults to False.
            harddisc_path (str, optional): The cached matrix path name. Defaults to 'EMergeSparse'.
            automatic_modal_analysis (bool, optional): Automatically compute port modes. Defaults to True.

        Raises:
            SimulationError: An error associated witha a problem during the simulation.

        Returns:
            MWData: The dataset.
        """
        opts: dict[str, Any] = {
            "harddisc_path": harddisc_path, "frequency_groups": frequency_groups, "cache_harddisk": cache_harddisk,
            "automatic_modal_analysis": automatic_modal_analysis, "nthreads": nthreads,
        }
        if _legacy_args or _legacy_kwargs:
            opts = self._legacy_parallel_options(
                "run_scattered", self._LEGACY_SCATTERED_ARGS, _legacy_args, _legacy_kwargs, opts
            )
        return self._run_scattered(**opts)

    def run_scattered_distributed(
        self,
        n_workers: int = 2,
        nthreads: int | None = None,
        frequency_groups: int = -1,
        cache_harddisk: bool = False,
        harddisc_path: str = "EMergeSparse",
        worker_type: Literal["thread", "process"] = "thread",
        automatic_modal_analysis: bool = True,
    ) -> MWData:
        """Executes a scattered field simulation, solving n_workers frequency points at the same time.

        Each worker solves one frequency point with nthreads CPU threads (for solvers that support it), so the
        simulation uses up to n_workers * nthreads threads in total. Every worker holds its own factorization,
        so the memory use grows with n_workers. This is faster than run_scattered() when one solve does not use
        all cores efficiently, e.g. for small models with many frequency points.

        Args:
            n_workers (int, optional): The number of frequency points solved at the same time. Defaults to 2.
            nthreads (int | None, optional): The number of CPU threads of each worker's solver, for solvers that
                support it (see Solver.set_nthreads). None keeps the solver's own setting. Defaults to None.
            frequency_groups (int, optional): The number of frequency points in a solve group. -1 is all. Defaults to -1.
            cache_harddisk (bool, optional): Cache the assembled matrices on disk instead of in memory. Defaults to False.
            harddisc_path (str, optional): The cached matrix path name. Defaults to 'EMergeSparse'.
            worker_type (Literal["thread", "process"], optional): Whether the workers are threads or separate
                processes (slower on most machines). Defaults to "thread".
            automatic_modal_analysis (bool, optional): Automatically compute port modes. Defaults to True.

        Raises:
            SimulationError: An error associated witha a problem during the simulation.

        Returns:
            MWData: The dataset.
        """
        return self._run_scattered(
            True, n_workers, cache_harddisk, harddisc_path, frequency_groups, self._check_worker_type(worker_type),
            automatic_modal_analysis, nthreads,
        )

    def _run_scattered(
        self,
        parallel: bool = False,
        n_workers: int = 2,
        cache_harddisk: bool = False,
        harddisc_path: str = "EMergeSparse",
        frequency_groups: int = -1,
        multi_processing: bool = False,
        automatic_modal_analysis: bool = True,
        nthreads: int | None = None,
        _reset_solvers: bool = True,
    ) -> MWData:
        """The scattered field simulation behind run_scattered (parallel=False) and run_scattered_distributed
        (parallel=True)."""
        self._completed = False
        self._simstart = time.time()
        self.solveroutine.symmetry_limit = self._settings.sim_symmetry_limit

        harddisc_path = str(self._state.modelpath / harddisc_path)

        self._check_frequency_sanity()

        logger.info(
            f"Starting frequency domain simulation (#tets = {self.mesh.n_tets:,})"
        )
        self._initialize_field()
        self._initialize_bc_data()

        self._check_meshed()
        self._check_physics()
        if self.basis is None:
            raise SimulationError(
                "Cannot proceed, the simulation basis class is undefined."
            )

        if self._settings.check_ram:
            _check_ram(self.mesh.n_tets, n_workers, parallel)

        logger.debug("Resolving material assingments.")
        self._generate_material_assignment()

        results, material_set = self._run_frequency_domain(
            self.assembler.assemble_scattering_matrix,
            parallel,
            n_workers,
            harddisc_path,
            frequency_groups,
            cache_harddisk,
            multi_processing,
            automatic_modal_analysis,
            nthreads,
        )

        if _reset_solvers:
            self.solveroutine.reset()

        logger.info("Solving complete")

        for freq, job in zip(self.frequencies, results):
            self.data.setreport(job.reports, freq=freq, **self._params)
        self._log_sim_reports()

        self._post_process_scatter(results, material_set)
        self._completed = True
        return self.data

    def _run_adaptive_mesh(
        self, iteration: int, frequency: float, automatic_modal_analysis: bool = True, nthreads: int | None = None
    ) -> tuple[MWData, FaceResidualData]:
        """Executes a frequency domain study

        The study is distributed over "n_workers" workers.
        As optional parameter you may set a harddisc_threshold as integer. This determines the maximum
        number of degrees of freedom before which the jobs will be cahced to the harddisk. The
        path that will be used to cache the sparse matrices can be specified.
        Additionally the term frequency_groups may be specified. This number will define in how
        many groups the matrices will be pre-computed before they are send to workers. This can minimize
        the total amound of RAM memory used. For example with 11 frequencies in gruops of 4, the following
        frequency indices will be precomputed and then solved: [[1,2,3,4],[5,6,7,8],[9,10,11]]

        Args:
            iteration (int): The iteration number
            frequency (float): The simulation frequency
            nthreads (int | None, optional): The preferred number of CPU threads of the solver. Defaults to None.

        Raises:
            SimulationError: An error associated witha a problem during the simulation.

        Returns:
            tuple[MWData, FaceResidualData]: The dataset and the face conditions for the error estimate.

        Note: this intentionally never sets self._completed. That flag means
        "a simulation actually finished" and gates whether saved files may be
        overwritten -- AMR refinement passes don't count as a finished
        simulation.
        """

        self._simstart = time.time()

        if self.bc._initialized_with_defaults is False:
            raise SimulationError(
                "Cannot run a modal analysis because no default boundary conditions have been assigned."
            )

        # --------------------------------------------------------------------
        # Initialization
        # --------------------------------------------------------------------

        logger.info(
            f"Starting AMR Solve (#tets = {self.mesh.n_tets:,})"
        )
        self._initialize_field()
        self._initialize_bc_data()

        # --------------------------------------------------------------------
        # Checks
        # --------------------------------------------------------------------

        self._check_meshed()
        self._check_physics()

        if self.basis is None:
            raise SimulationError(
                "Cannot proceed, the simulation basis class is undefined."
            )

        if self._settings.check_ram:
            _check_ram(self.mesh.n_tets, 1, False)

        self._generate_material_assignment()

        logger.debug("Initializing single frequency settings.")

        def run_job_single(job: SimJob):
            A, bmat, ids, aux = job.get_Ab()
            solution, report = self.solveroutine.solve(
                A, bmat, ids, matrix_type=job.mtype, id=job.id, precon_dataset=job._precon, k0=job.k0,
                direct=self._direct, nthreads=nthreads,
            )
            report.add(**aux)
            job.submit_solution(solution, report)
            return job

        # --------------------------------------------------------------------
        # Compute the Modal port Modes
        # --------------------------------------------------------------------

        self._compute_modes(frequency)

        logger.debug(f"Simulation frequency = {frequency / 1e9:.3f} GHz")

        job, mats = self.assembler.assemble_freq_matrix(
            self.basis,
            self.mat_assy,
            self.bc.boundary_conditions,
            frequency,
            cache_matrices=self.cache_matrices,
            iterative=self._iterative,
        )

        job.id = 0

        logger.info("Starting solve")
        job = run_job_single(job)

        logger.info("Solving complete")

        self.data.setreport(job.reports, freq=frequency, **self._params)
        self._log_sim_reports()

        self.solveroutine.reset()
        ### Compute S-parameters and return
        self._post_process([job], [mats])
        faces = FaceResidualData(
            self.data.field[-1], self.bc.boundary_conditions, job._pec_dofs, job._conductor_tets, *mats[:2]
        )
        return self.data, faces

    def eigenmode(
        self,
        search_frequency: float,
        nmodes: int = 6,
        k0_limit: float = 1,
        direct: bool = False,
        mode: Literal["LM", "LR", "SR", "LI", "SI"] = "LM",
    ) -> MWData:
        """Executes an eigenmode study



        Args:
            search_frequency (float): The frequency around which you would like to search
            nmodes (int, optional): The number of modes. Defaults to 6.
            k0_limit (float, optional): The lowest k0 value before which a mode is considered part of the null space. Defaults to 1.
            direct (bool, optional): Use a direct solver for the shift-invert step. Defaults to False.
            mode (Literal["LM", "LR", "SR", "LI", "SI"], optional): Which eigenvalues to find (ARPACK convention). Defaults to "LM".
        Raises:
            SimulationError: An error associated witha a problem during the simulation.

        Returns:
            MWData: The dataset.
        """

        self._simstart = time.time()


        # --------------------------------------------------------------------
        # Initialization
        # --------------------------------------------------------------------

        logger.info(
            f"Starting frequency domain simulation (#tets = {self.mesh.n_tets:,})"
        )
        self._initialize_field()
        self._initialize_bc_data()

        # --------------------------------------------------------------------
        # Checks
        # --------------------------------------------------------------------

        self._check_meshed()

        if self.basis is None:
            raise SimulationError(
                "Cannot proceed. The simulation basis class is undefined."
            )

        self._generate_material_assignment()

        # --------------------------------------------------------------------
        # Matrix Assembly
        # --------------------------------------------------------------------

        logger.info(
            f"Pre-assembling matrices of {len(self.frequencies)} frequency points."
        )

        job, matset = self.assembler.assemble_eig_matrix(
            self.basis, self.mat_assy, self.bc.boundary_conditions, search_frequency
        )

        er, ur, cond = matset
        logger.info("Solving complete")

        A, C, solve_ids = job.get_AC()

        target_k0 = 2 * np.pi * search_frequency / 299792458

        eigen_values, eigen_modes, report = self.solveroutine.eig(
            A, C, solve_ids, nmodes, direct, target_k0, which=mode
        )

        eigen_modes = job.unpermute_solutions(eigen_modes)

        logger.debug(f"Eigenvalues: {np.sqrt(eigen_values)} rad/m")

        nmodes_found = eigen_values.shape[0]

        for i in range(nmodes_found):
            eig_k0 = np.sqrt(eigen_values[i])
            if eig_k0 < k0_limit:
                logger.debug(f"Ignoring mode due to low k0: {eig_k0} < {k0_limit}")
                continue
            eig_freq = eig_k0 * 299792458 / (2 * np.pi)
            Q = 0.5 * eig_freq.real / eig_freq.imag
            logger.debug(
                f"Found k0={eig_k0:.2f}, f0={eig_freq / 1e9:.2f} GHz (Q = {Q:.1f})"
            )
            Emode = eigen_modes[:, i]

            scalardata = self.data.scalar.new(**self._params)
            scalardata.k0 = eig_k0
            scalardata.Q = Q
            scalardata.freq = eig_freq

            fielddata = self.data.field.new(**self._params)
            fielddata.freq = eig_freq
            fielddata.Q = Q
            fielddata._der = np.squeeze(er[0, 0, :])
            fielddata._dur = np.squeeze(ur[0, 0, :])
            fielddata._dsig = np.squeeze(cond[0, 0, :])
            fielddata._mode_field = Emode
            fielddata.basis = self.basis
        ### Compute S-parameters and return

        return self.data

    def _check_port_powers(self) -> dict[int | float, float]:
        """Performs a port mode power check.

        If all is correct, the port powers should add up to 1W.
        If it doesn't we need to correct for it during S-parameter computation.

        Returns:
            dict[int | float, float]: Dict mapping S-matrix indices to poewr normalization constants.
        """
        freq = self.frequencies[0]
        k0 = 2 * np.pi * freq / C0

        p_constants = dict()
        for active_port, smat_index, mode_nr in self.bc.iter_port_modes():
            if isinstance(active_port, (LumpedPort,UserDefinedPort) ):
                p_constants[smat_index] = 1.0
                continue
            if active_port._self_normalized:
                # [Written by Claude] normalized at every frequency (by the modal analysis or analytically)
                p_constants[smat_index] = 1.0
                continue


            inward_normal = self.mesh.inward_normal(active_port.tags)

            def portfE(x, y, z):
                E = active_port.port_mode_3d_global(
                    x, y, z, k0=k0, which="E", mode_nr=mode_nr
                )
                return E[0, :], E[1, :], E[2, :]

            def portfH(x, y, z):
                H = active_port.port_mode_3d_global(
                    x, y, z, k0=k0, which="H", mode_nr=mode_nr
                )
                return H[0, :], H[1, :], H[2, :]

            tris = self.mesh.get_triangles(active_port.tags)
            power = compute_port_power_flux(
                *self.basis.face_geometry(tris), portfE, portfH, inward_normal
            )

            p_constants[smat_index] = 1 / (abs(power)) ** 0.5
            logger.debug(f"Port {active_port} power = {power:.4f} [W]")
        return p_constants

    @staticmethod
    def _average_material_tensor(tensor: np.ndarray) -> np.ndarray:
        """Trace/3 average of a (3,3,N) material tensor -> (N,) scalar.
        Shared by _post_process / _post_process_scatter.
        """
        return (tensor[0, 0, :] + tensor[1, 1, :] + tensor[2, 2, :]) / 3

    def _materials_to_tris(
        self, er: np.ndarray, ur: np.ndarray, cond: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Broadcasts per-tet material tensors onto the mesh's triangles via
        tri_to_tet. Shared by _post_process / _post_process_scatter.
        """
        tet_of_tri = self.mesh.tri_to_tet[0, :]
        ertri = er[:, :, tet_of_tri]
        urtri = ur[:, :, tet_of_tri]
        condtri = cond[0, 0, tet_of_tri]
        return ertri, urtri, condtri

    def _post_process(
        self,
        results: list[SimJob],
        materials: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        excited_smat_indices: list[int | float] | None = None,
        finish: bool = True,
        _conservation: "_SweepConservation | None" = None,
    ) -> list:
        """Compute the S-parameters after Frequency sweep

        [Written by Claude] finish and _conservation let _run_sweep post-process its frequency groups one
        at a time: the closing check and log (_finish_post_process) run once at the end of the sweep.
        Returns the new field data entries.

        Args:
            results (list[SimJob]): The set of simulation results
            materials: per-job (er, ur, cond) tensors
            excited_smat_indices (list[int|float] | None, optional): If given,
                restricts S-parameter column computation to these smat_index
                values instead of every driven port. Ports outside this set keep
                their init_sp-initialized zero column -- i.e. "not yet solved",
                not "physically zero". Reciprocity/energy/single-value
                corrections (mw_recip_sp / mw_cap_sp_col / mw_cap_sp_single) mix
                solved and unsolved columns when this is a strict subset, so
                those corrections should generally stay off for a partial solve.
                Defaults to None (process every driven port, matching prior
                behavior).
        """

        if self.basis is None:
            raise SimulationError(
                "Cannot post-process. Simulation basis function is undefined."
            )

        port_mode_powers = self._check_port_powers()

        mesh = self.mesh
        matrix_indices = [smati for port, smati, modenr in self.bc.iter_port_modes()]
        new_fields = []

        logger.info("Computing S-parameters")

        not_conserved = False
        conserve_margin = 0.0
        single_corr = self._settings.mw_cap_sp_single
        col_corr = self._settings.mw_cap_sp_col
        recip_corr = self._settings.mw_recip_sp

        for job, mats in zip(results, materials):
            job.load_solutions()
            freq = job.freq
            er, ur, cond = mats

            er_scal = self._average_material_tensor(er)
            ur_scal = self._average_material_tensor(ur)
            cond_scal = self._average_material_tensor(cond)
            ertri, urtri, condtri = self._materials_to_tris(er, ur, cond)

            k0 = 2 * np.pi * freq / 299792458

            scalardata = self.data.scalar.new(freq=freq, **self._params)
            scalardata.k0 = k0
            scalardata.freq = freq
            scalardata.init_sp(matrix_indices)  # type: ignore
            scalardata.vars = self._params

            fielddata = self.data.field.new(freq=freq, **self._params)
            new_fields.append(fielddata)
            fielddata.freq = freq
            fielddata._der = np.squeeze(er_scal)
            fielddata._dur = np.squeeze(ur_scal)
            fielddata._dsig = np.squeeze(cond_scal)
            fielddata.vars = self._params

            logger.info(f"Post Processing simulation frequency = {freq / 1e9:.3f} GHz")

            for active_port, smat_index_j, mode_nr_j in self.bc.iter_port_modes():
                if not active_port.driven:
                    continue
                if excited_smat_indices is not None and smat_index_j not in excited_smat_indices:
                    continue

                port_tets = self.mesh.get_face_tets(active_port.tags)
                # [Written by Claude] The incident power wave of the driven port: lumped ports drive their power P,
                # the mode of the other ports is normalized to 1 W.
                a_incident_j = np.sqrt(active_port.power) if isinstance(active_port, LumpedPort) else 1.0

                port_beta = active_port.mode_beta(k0, mode_nr_j)
                port_Z0 = active_port.mode_Z0(k0, mode_nr_j)
                # [Written by Claude] The power the port drives: the modes of a ModalPort are normalized to 1 W
                port_power = 1.0 if isinstance(active_port, ModalPort) else active_port.power

                fielddata.add_port_properties(
                    active_port.port_number,
                    mode_number=mode_nr_j,
                    smat_index=smat_index_j,
                    k0=k0,
                    beta=port_beta,
                    Z0=port_Z0,
                    Pout=port_power,
                )

                scalardata.add_port_properties(
                    active_port.port_number,
                    mode_number=mode_nr_j,
                    smat_index=smat_index_j,
                    k0=k0,
                    beta=port_beta,
                    Z0=port_Z0,
                    Pout=port_power,
                )

                solution = job._solutions_dict[smat_index_j]
                fielddata._fields = job._solutions_dict
                fielddata.basis = self.basis

                # [Written by Claude] The solution field on a port face is the same for all modes of the port:
                # interpolate it once per port (and set of integration points), not once per mode pair.
                port_fields: dict[int, Callable] = {}

                for passive_port, smat_index_i, mode_nr_i in self.bc.iter_port_modes():
                    if smat_index_i == smat_index_j:
                        active = True
                        func = "(F-E)"
                    else:
                        active = False
                        func = "F"

                    if id(passive_port) not in port_fields:
                        port_tets = self.mesh.get_face_tets(passive_port.tags)
                        port_fields[id(passive_port)] = _reuse_last_evaluation(
                            self.basis.interpolate_Ef(solution, tetids=port_tets)
                        )
                    fieldf = port_fields[id(passive_port)]
                    tris = mesh.get_triangles(passive_port.tags)
                    face_nodes, tri_vertices = self.basis.face_geometry(tris)
                    EdotF_pas, EdotE_pas = self._compute_s_data(
                        passive_port,
                        mode_nr_i,
                        active,
                        fieldf,
                        face_nodes,
                        tri_vertices,
                        k0,
                        ertri[:, :, tris],
                        urtri[:, :, tris],
                        a_incident=a_incident_j,
                    )
                    bi = EdotF_pas / (EdotE_pas)
                    logger.debug(
                        f"[{smat_index_i},{smat_index_j}] ∬ ({func} · E*) ds = {np.abs(EdotF_pas):.3f}, ∬ (E · E*) ds = {np.abs(EdotE_pas):.3f}, (ampl={np.abs(bi):.3f})"
                    )

                    Sij = bi * np.abs(port_mode_powers[smat_index_j])
                    scalardata.write_S(smat_index_i, smat_index_j, Sij)
                    if abs(Sij) > 1.0:
                        logger.debug(
                            f"S-parameter ({smat_index_i},{smat_index_j}) > 1.0 detected: {np.abs(Sij)}"
                        )
                        not_conserved = True
                        conserve_margin = abs(Sij) - 1.0
                active_port.active = False

            fielddata.set_field_vector()

            N = scalardata.Sp.shape[1]

            if recip_corr:
                scalardata.Sp = (scalardata.Sp + scalardata.Sp.T) / 2

            # [Written by Claude] Power conservation only holds between propagating modes: the S-parameters of
            # evanescent WavePort modes are amplitude ratios and may exceed 1, so they are left out of the caps.
            prop = [
                port.is_propagating(k0, mode_nr)
                for port, _, mode_nr in self.bc.iter_port_modes()
            ]
            if col_corr:
                for j in range(N):
                    if not prop[j]:
                        continue
                    scalardata.Sp[:, j] = scalardata.Sp[:, j] / max(
                        1.0, np.sum(np.abs(scalardata.Sp[prop, j]) ** 2)
                    )

            if single_corr:
                for i, j in product(range(N), range(N)):
                    if not (prop[i] and prop[j]):
                        continue
                    scalardata.Sp[i, j] = scalardata.Sp[i, j] / max(
                        1.0, np.abs(scalardata.Sp[i, j])
                    )

            fielddata._Sp = scalardata.Sp.copy()
            job.clear_solutions()

        if _conservation is not None:
            _conservation.add(not_conserved, conserve_margin)
        if finish:
            self._finish_post_process(not_conserved, conserve_margin)
        return new_fields

    # [Written by Claude] The closing part of _post_process, split off so that _run_sweep runs it once.
    def _finish_post_process(self, not_conserved: bool, conserve_margin: float) -> None:
        if not_conserved and conserve_margin > 0.01:
            _GlobalHandler.active().debugcollector.add_report(
                f"S-parameters with an amplitude greater than 1.0 detected. ({20 * np.log10(conserve_margin):.2f}dB error. This could be due to a ModalPort with the wrong mode type.\n"
                + "Specify the type of mode (TE/TM/TEM) in the constructor using ModalPort(..., modetype='TE') for example."
            )

        logger.info("Simulation Complete!")
        self._simend = time.time()
        logger.info(f"Elapsed time = {(self._simend - self._simstart):.2f} seconds.")
        self._state.set_modified()

    def _post_process_scatter(
        self,
        results: list[SimJob],
        materials: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ):
        """Compute the S-parameters after Frequency sweep

        Args:
            results (list[SimJob]): The set of simulation results
            er (np.ndarray): The domain εᵣ
            ur (np.ndarray): The domain μᵣ
            cond (np.ndarray): The domain conductivity
        """

        if self.basis is None:
            raise SimulationError(
                "Cannot post-process. Simulation basis function is undefined."
            )
        logger.info("Post processing Scattered Field solutions")

        scatter_bc: ScatteredField = self.bc.oftype(ScatteredField)[0]

        for job, mats in zip(results, materials):
            job.load_solutions()
            freq = job.freq
            er, ur, cond = mats

            er_scal = self._average_material_tensor(er)
            ur_scal = self._average_material_tensor(ur)
            cond_scal = self._average_material_tensor(cond)

            k0 = 2 * np.pi * freq / 299792458

            scalardata = self.data.scalar.new(freq=freq, **self._params)
            scalardata.k0 = k0
            scalardata.freq = freq
            scalardata.vars = self._params
            
            fielddata = self.data.field.new(freq=freq, **self._params)
            fielddata.freq = freq
            fielddata._der = np.squeeze(er_scal)
            fielddata._dur = np.squeeze(ur_scal)
            fielddata._dsig = np.squeeze(cond_scal)
            fielddata._fields = job._solutions_dict
            fielddata.basis = self.basis
            fielddata.vars = self._params
            logger.info(f"Post Processing simulation frequency = {freq / 1e9:.3f} GHz")

            # Recording port information
            for bf in scatter_bc._iter_fields(k0):
                fielddata.add_field_properties(bf)

            fielddata.set_field_vector()
            job.clear_solutions()

        logger.info("Simulation Complete!")
        self._simend = time.time()
        logger.info(f"Elapsed time = {(self._simend - self._simstart):.2f} seconds.")
        self._state.set_modified()

    def _compute_s_data(
        self,
        bc: PortBC,
        mode_nr: int,
        active: bool,
        fieldfunction: Callable,
        nodes: np.ndarray,
        tri_vertices: np.ndarray,
        k0: float,
        erp: np.ndarray,
        urp: np.ndarray,
        a_incident: complex = 1.0,
    ) -> tuple[complex, complex]:
        """Computes the S-parameter data for a given boundary condition and field function.

        Args:
            bc (PortBC): The port boundary condition
            fieldfunction (Callable): The field function that interpolates the solution field.
            nodes (np.ndarray): The nodes of the triangles
            tri_vertices (np.ndarray): The triangle vertex indices of the port face
            k₀ (float): The simulation phase constant
            erp (np.ndarray): The εᵣ of the port face triangles
            urp (np.ndarray): The μᵣ of the port face triangles.
            a_incident (complex, optional): The incident power wave √P of the driven port, the reference of the
                S-parameters of a passive lumped port. Defaults to 1.

        Returns:
            tuple[complex, complex]: _description_
        """
        from .sparam import sparam_field_power, sparam_mode_power

        if not bc.v_integration:
            # [Written by Claude] ports with their own mode projection (WavePort, FloquetPort)
            projection = bc.sparam_projection(nodes, tri_vertices, mode_nr, active, k0, fieldfunction)
            if projection is not None:
                return projection

        if bc.v_integration:
            if bc.voltage_integration_line is None:
                raise SimulationError(
                    "Trying to compute characteristic impedance but no integration line is defined."
                )
            if bc.Z0 is None:
                raise SimulationError(
                    "Trying to compute the impedance of a boundary condition with no characteristic impedance."
                )

            # Compute all integration points
            xs = np.concat([line.xs for line in bc.voltage_integration_line])
            ys = np.concat([line.ys for line in bc.voltage_integration_line])
            zs = np.concat([line.zs for line in bc.voltage_integration_line])

            # Evaluate the E-field
            Ex, Ey, Ez = fieldfunction(xs, ys, zs)

            ctr = 0
            V = 0
            Nlines = len(bc.voltage_integration_line)
            weights = getattr(bc, "voltage_integration_weights", None)
            if weights is None or len(weights) != Nlines:
                weights = [1 / Nlines] * Nlines
            for line, weight in zip(bc.voltage_integration_line, weights):
                npts = line.xs.shape[0]
                slc = slice(ctr, ctr + npts)
                ctr += npts
                V += line.line_integral_precalc(Ex[slc], Ey[slc], Ez[slc]) * weight

            # [Written by Claude] Power waves: S_ij = b_i / a_j, with a_j the incident wave of the driven port
            a_own, b_sig = bc.power_waves(V, active)
            return b_sig, (a_own if active else a_incident)
        else:
            const = np.ones_like(erp[0, 0, :].squeeze(), dtype=np.complex128)

            field_p = sparam_field_power(
                nodes,
                tri_vertices,
                bc,
                mode_nr,
                active,
                k0,
                fieldfunction,
                const,
                5,
            )
            mode_p = sparam_mode_power(
                nodes, tri_vertices, bc, mode_nr, k0, const, 7
            )

            return field_p, mode_p


    ############################################################
    #                       SELECTION HELPERS                  #
    ############################################################

    def conducting_surfaces(self) -> FaceSelection:
        """Returns a list of all surfaces that are in some way considered conducing by the
        boundary conditions.

        Returns:
            FaceSelection: The conducting faces
        """
        tags = set()
        for bc in self.bc.get_conductors():
            tags.update(bc.tags)
        return FaceSelection(tags)


# [Written by Claude]
class _SweepConservation:
    """The S-parameter power check of a sweep whose frequency groups are post-processed one at a time
    (Microwave3D._run_sweep)."""

    def __init__(self):
        self.not_conserved = False
        self.margin = 0.0

    def add(self, not_conserved: bool, margin: float) -> None:
        if not_conserved:
            self.not_conserved = True
            self.margin = margin
