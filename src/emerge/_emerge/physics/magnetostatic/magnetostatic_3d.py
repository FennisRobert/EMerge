# [Written by Claude] All code in this module was written by Claude (AI).
"""Magnetostatic physics: the magnetic vector potential A with Nedelec-2 elements.

Formulation
-----------
With B = ∇ × A and the material law B = μ0 μr H + Br (Br: remanence of permanent magnets), Ampère's law
∇ × H = J becomes

    ∇ × (μr⁻¹ ∇ × A) = μ0 J + ∇ × (μr⁻¹ Br).

The weak form with Nedelec-2 test functions N_i is

    ∫ μr⁻¹ (∇ × A) · (∇ × N_i) dV + δ ∫ A · N_i dV = μ0 ∫ J · N_i dV + ∫ μr⁻¹ Br · (∇ × N_i) dV.

The curl-curl operator has the gradients in its null space (gauge freedom of A). The small mass term δ (relative
to 1/L², L the model size) makes the system positive definite. It only fixes the gradient part of A, which has no
curl; B changes by a relative amount of order δ.

Boundary conditions: n × A = 0 on all exterior faces (magnetic insulation, B · n = 0), unless they have a
MagneticSymmetry (natural condition n × H = 0).

Coils: the current density J of every coil is computed for 1 A per turn. The system is solved for one right hand
side per coil (and one for all magnets together). The inductance matrix is L_ij = ∫ A_i · J_j dV, which is
symmetric and includes the turns of both coils.
"""
from __future__ import annotations
import time
import numpy as np
from loguru import logger
from scipy.sparse import coo_matrix, csc_matrix

from ...mesher import Mesher
from ...mesh3d import Mesh3D
from ...settings import Settings
from ...simstate import SimState
from ...solveroutine import SolveRoutine, AutomaticRoutine
from ...solvers import MatrixType
from ...const import MU0
from ...elements import Nedelec2
from ...elements.leg2 import Legrange2
from ...elements.dofsets import DoFSet, ElementSpace
from ...mth.optimized import gaus_quad_tet
from ...compiled import MATHLIB
from ..physics_generic import SimulationError, GenericPhysics3D
from ..material_assignment import MaterialAssignment
from .magnetostatic_bc import MSBoundaryConditionSet, Coil, MagneticInsulation, MagneticSymmetry
from .magnetostatic_data import MSData, MSField

# Quadrature of the load vectors (Keast rule of order 4, as in the heat conduction volume source)
_DPTS = gaus_quad_tet(4)


# [Written by Claude]
def _quad_points(mesh: Mesh3D, tet_ids: np.ndarray) -> np.ndarray:
    """The (3, nq, n) global coordinates of the quadrature points of the tets tet_ids."""
    verts = mesh.nodes[:, mesh.tets[:, tet_ids]]  # (3, 4, n)
    return np.einsum("cvn,vq->cqn", verts, _DPTS[1:5, :])


# [Written by Claude]
def _tet_volumes(mesh: Mesh3D, tet_ids: np.ndarray) -> np.ndarray:
    """The (unsigned) volumes of the tets tet_ids."""
    v = mesh.nodes[:, mesh.tets[:, tet_ids]]
    a, b, c = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]
    return np.abs(np.einsum("in,in->n", a, np.cross(b, c, axis=0))) / 6.0


# [Written by Claude]
def _leg2_grads(mesh: Mesh3D, tet_ids: np.ndarray):
    """Yields (global Lagrange-2 DoF (n,), gradient (3, nq, n)) of the ten quadratic basis functions of the tets
    tet_ids at the quadrature points _DPTS. Vertex DoFs are the node ids, edge DoFs n_nodes + edge id (Legrange2)."""
    tets = mesh.tets[:, tet_ids]  # (4, n)
    verts = mesh.nodes[:, tets]  # (3, 4, n)
    T = np.ones((tet_ids.size, 4, 4))
    T[:, 1:, :] = np.moveaxis(verts, 2, 0)
    gl = np.linalg.inv(T)[:, :, 1:]  # (n, 4, 3): ∇λ_v = gl[:, v, :]
    gl = np.moveaxis(gl, 0, 2)  # (4, 3, n)
    lam = _DPTS[1:5, :]  # (4, nq)
    for v in range(4):
        g = (4 * lam[v][None, :, None] - 1) * gl[v][:, None, :]
        yield tets[v], g
    for e in range(6):
        eid = mesh.tet_to_edge[e, tet_ids]
        a, b = mesh.edges[0, eid], mesh.edges[1, eid]
        ia = np.argmax(tets == a[None, :], axis=0)
        ib = np.argmax(tets == b[None, :], axis=0)
        cols = np.arange(tet_ids.size)
        la = lam[ia].T  # (nq, n)
        lb = lam[ib].T
        ga = gl[ia, :, cols].T  # (3, n)
        gb = gl[ib, :, cols].T
        g = 4 * (lb[None] * ga[:, None, :] + la[None] * gb[:, None, :])
        yield mesh.n_nodes + eid, g


# [Written by Claude]
class Magnetostatic3D(GenericPhysics3D):
    def __init__(self, state: SimState, mesher: Mesher, settings: Settings):
        """The magnetostatic physics. Access it through Simulation.ms.

        Args:
            state (SimState): The simulation state
            mesher (Mesher): The mesher
            settings (Settings): The simulation settings
        """
        self._settings: Settings = settings
        self.mesher: Mesher = mesher
        self._state: SimState = state
        self.bc: MSBoundaryConditionSet = MSBoundaryConditionSet()
        self.dofset: DoFSet = ElementSpace.SECOND_MIXED_VOLAKIS.get_set()
        self.basis: Nedelec2 | None = None
        self.mat_assy: MaterialAssignment | None = None
        self.solveroutine: SolveRoutine = AutomaticRoutine()
        self.regularization: float = 1e-8
        self._completed: bool = False

    def reset(self) -> None:
        """Forget the mesh-dependent state (basis, material assignment) after the mesh changed.

        The boundary conditions and sources are kept.
        """
        self.basis = None
        self.mat_assy = None

    @property
    def _params(self) -> dict[str, float]:
        return self._state.params

    @property
    def mesh(self) -> Mesh3D:
        """The mesh of the simulation."""
        return self._state.mesh

    @property
    def data(self) -> MSData:
        """The magnetostatic dataset of the simulation."""
        ds = self._state.data
        if getattr(ds, "ms", None) is None:
            ds.ms = MSData()
        return ds.ms

    ############################################################
    #                        CURRENT DENSITY                   #
    ############################################################

    def _coil_tets(self, coil: Coil) -> np.ndarray:
        tets = np.asarray(self.mesh.get_tetrahedra(coil.tags), dtype=np.int64)
        if tets.size == 0:
            raise SimulationError(f"Coil {coil.name} has no tetrahedra. Assign it to a volume of the model.")
        return tets

    def _conductivity(self, tet_ids: np.ndarray) -> np.ndarray:
        """The (isotropic) electric conductivity of the tets tet_ids in S/m."""
        cond = np.zeros((3, 3, self.mesh.n_tets), dtype=np.complex128)
        for mat, centers, ids in self.mat_assy.iter_materials():
            cond = mat.cond(1.0, cond, centers, ids)
        return np.real(cond[0, 0, tet_ids])

    def _coil_density(self, coil: Coil) -> tuple[np.ndarray, np.ndarray]:
        """The current density (3, nq, n) of the coil for 1 A per turn at the quadrature points of its tets.

        Returns:
            tuple[np.ndarray, np.ndarray]: The coil tets and the current density in A/m²
        """
        mesh = self.mesh
        tets = self._coil_tets(coil)
        pts = _quad_points(mesh, tets)
        nq, n = pts.shape[1], pts.shape[2]
        vols = _tet_volumes(mesh, tets)
        w = _DPTS[0, :]

        if coil.mode == "axis":
            rel = pts - coil.axis_origin[:, None, None]
            ax = coil.axis_direction[:, None, None]
            rperp = rel - ax * np.einsum("cqn,cqn->qn", rel, np.broadcast_to(ax, rel.shape))[None]
            rho = np.linalg.norm(rperp, axis=0)
            if np.any(rho < 1e-12):
                raise SimulationError(f"Coil {coil.name} touches its axis. An axis coil must be a ring around it.")
            phi = np.cross(np.broadcast_to(ax, rel.shape), rperp, axis=0) / rho[None]
            # Cross section area of the winding: ∫ dV / (2π ρ)
            area = float(np.sum(vols[None, :] * w[:, None] / (2 * np.pi * rho)))
            J = phi / area
        elif coil.mode == "function":
            x, y, z = (pts[i].ravel() for i in range(3))
            Jx, Jy, Jz = coil.current_density(x, y, z)
            J = np.array([np.broadcast_to(np.asarray(c, dtype=np.float64), x.shape).reshape(nq, n) for c in (Jx, Jy, Jz)])
        else:
            J = self._terminal_density(coil, tets, pts)
        return tets, J * coil.turns

    def _terminal_density(self, coil: Coil, tets: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """DC conduction between the terminals in the coil volume, scaled to 1 A (J = -∇V / ∫|∇V|² for ΔV = 1)."""
        from emr import heat_grad

        mesh = self.mesh
        leg = Legrange2(mesh)
        cond = np.zeros((3, 3, mesh.n_tets), dtype=np.float64)
        cond[0, 0, tets] = cond[1, 1, tets] = cond[2, 2, tets] = 1.0
        vals, rows, cols = heat_grad._stiff_matrix_builder(mesh.nodes, mesh.tets, leg.tet_to_field, cond)
        K = coo_matrix((vals, (rows, cols)), shape=(leg.n_field, leg.n_field)).tocsc()

        active = np.unique(leg.tet_to_field[:, tets])
        fixed = {}
        for sel, value in ((coil.terminal_out, 0.0), (coil.terminal_in, 1.0)):
            tris = mesh.get_triangles(sel.tags)
            if len(tris) == 0:
                raise SimulationError(f"A terminal of coil {coil.name} has no triangles.")
            for i in np.unique(leg.tri_to_field[:, tris]):
                fixed[int(i)] = value
        fixed_ids = np.array(sorted(fixed), dtype=np.int64)
        if not np.all(np.isin(fixed_ids, active)):
            raise SimulationError(f"The terminals of coil {coil.name} must be faces of the coil volume.")
        V = np.zeros(leg.n_field)
        V[fixed_ids] = [fixed[i] for i in fixed_ids]
        free = np.setdiff1d(active, fixed_ids)
        rhs = -K[free, :][:, fixed_ids] @ V[fixed_ids]
        sol, _ = self.solveroutine.solve(K[free, :][:, free].tocsc(), rhs.reshape(-1, 1), np.arange(free.size),
                                         direct=True, matrix_type=MatrixType.SPD)
        V[free] = np.real(np.asarray(sol)).ravel()

        nq, n = pts.shape[1], pts.shape[2]
        flat = pts.reshape(3, -1)
        mapping = np.repeat(tets[None, :], nq, axis=0).ravel()
        gx, gy, gz = MATHLIB.leg2_tet_interp_grad(flat, V, mesh.tets, mesh.edges, mesh.nodes, leg.tet_to_field,
                                                  tets, mapping)
        grad = np.array([gx, gy, gz]).reshape(3, nq, n)
        vols = _tet_volumes(mesh, tets)
        conductance = float(np.sum(_DPTS[0, :, None] * vols[None, :] * np.sum(grad**2, axis=0)))
        return -grad / conductance

    def _divergence_free(self, tets: np.ndarray, J: np.ndarray, dirichlet_tris: np.ndarray) -> np.ndarray:
        """Removes the discrete divergence of the current density: J - ∇ψ with ψ (quadratic, in the coil) from
        ∫ ∇ψ · ∇φ dV = ∫ J · ∇φ dV for all φ that are test functions of the A formulation (ψ = 0 on faces with
        n × A = 0). Every gradient ∇φ is a Nedelec-2 function, so the load vector of J - ∇ψ has no part in the null
        space of the curl-curl operator and the regularised A gets no large gradient part.
        """
        mesh = self.mesh
        nleg = mesh.n_nodes + mesh.n_edges
        vols = _tet_volumes(mesh, tets)
        wv = _DPTS[0, :, None] * vols[None, :]  # (nq, n)
        r = np.zeros(nleg)
        rows, cols, vals = [], [], []
        grads = list(_leg2_grads(mesh, tets))
        for dof, g in grads:
            np.add.at(r, dof, np.sum(wv * np.sum(J * g, axis=0), axis=0))
        for dof_i, gi in grads:
            for dof_j, gj in grads:
                rows.append(dof_i)
                cols.append(dof_j)
                vals.append(np.sum(wv * np.sum(gi * gj, axis=0), axis=0))
        Kp = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nleg, nleg)).tocsc()
        active = np.unique(np.concatenate([d for d, _ in grads]))
        fixed = np.zeros((0,), dtype=np.int64)
        if dirichlet_tris.size > 0:
            leg_tri = np.vstack([mesh.tris[:, dirichlet_tris], mesh.n_nodes + mesh.tri_to_edge[:, dirichlet_tris]])
            fixed = np.intersect1d(np.unique(leg_tri), active)
        if fixed.size == 0:
            fixed = active[:1]  # pure Neumann problem: ψ is defined up to a constant
        free = np.setdiff1d(active, fixed)
        psi = np.zeros(nleg)
        sol, _ = self.solveroutine.solve(Kp[free, :][:, free].tocsc(), r[free].reshape(-1, 1), np.arange(free.size),
                                         direct=True, matrix_type=MatrixType.SPD)
        psi[free] = np.real(np.asarray(sol)).ravel()
        out = J.copy()
        for dof, g in grads:
            out -= psi[dof][None, None, :] * g
        return out

    ############################################################
    #                           SOLVE                          #
    ############################################################

    def _dirichlet_tris(self) -> np.ndarray:
        """The triangles with n × A = 0: exterior faces without MagneticSymmetry and all MagneticInsulation faces."""
        symmetry = set(t for bc in self.bc.oftype(MagneticSymmetry) for t in bc.tags)
        exterior = [t for t in self.mesher.domain_boundary_face_tags if t not in symmetry]
        tags = exterior + [t for bc in self.bc.oftype(MagneticInsulation) for t in bc.tags]
        if len(tags) == 0:
            return np.zeros((0,), dtype=np.int64)
        return np.asarray(self.mesh.get_triangles(tags), dtype=np.int64)

    def run_static(self, direct_solver: bool = True, nthreads: int | None = None) -> MSData:
        """Solve the magnetostatic problem for all coils and magnets.

        The inductance matrix of the coils, their flux linkages and the total field (all coils at their currents
        plus all magnets) are stored in the returned dataset (data.field[-1]).

        Args:
            direct_solver (bool, optional): If a direct solver is to be used. Defaults to True.
            nthreads (int | None, optional): The preferred number of CPU threads of the solver. Defaults to None.

        Returns:
            MSData: The magnetostatic dataset
        """
        from ..microwave.assembly.emr_microwave import tet_mass_stiffness_matrices_subdom
        from emr import magnetostatic_source

        t0 = time.time()
        if not self.mesh.defined:
            raise SimulationError("Mesh is not defined. Call generate_mesh() first!")
        self.bc.cleanup()
        self.bc._selections_post_boolean_fragment()
        coils = self.bc.coils
        magnets = self.bc.magnets
        if len(coils) == 0 and len(magnets) == 0:
            raise SimulationError("The magnetostatic model has no source: define a Coil or a PermanentMagnet.")
        for i, coil in enumerate(coils):
            if coil.name is None:
                coil.name = f"Coil{i + 1}"

        if self.basis is None:
            self.basis = Nedelec2(self.mesh, self.dofset)
        field = self.basis
        mesh = self.mesh
        if self.mat_assy is None:
            self._generate_material_assignment()

        # --- Materials
        n = mesh.n_tets
        ur = np.zeros((3, 3, n), dtype=np.complex128)
        for mat, centers, ids in self.mat_assy.iter_materials():
            ur = mat.ur(1.0, ur, centers, ids)
        ur = np.real(ur).astype(np.complex128)
        er = np.zeros((3, 3, n), dtype=np.complex128)
        er[0, 0, :] = er[1, 1, :] = er[2, 2, :] = 1.0

        # --- Matrices: K = ∫ μr⁻¹ ∇×N_i · ∇×N_j, M = ∫ N_i · N_j
        dataK, dataM, cscmap = tet_mass_stiffness_matrices_subdom(
            field, er, ur, np.arange(field.mesh.n_tets), np.zeros((0,), dtype=np.int64)
        )
        K = csc_matrix(cscmap.to_csc(dataK).real)
        M = csc_matrix(cscmap.to_csc(dataM).real)
        L = float(np.linalg.norm(np.ptp(mesh.nodes, axis=1)))
        A = (K + (self.regularization / L**2) * M).tocsc()

        # --- Load vectors: one per coil (1 A per turn) and one for all magnets
        nf = field.n_field
        empty = np.zeros((3, _DPTS.shape[1], 0))
        args = (mesh.nodes, mesh.tets, mesh.tris, mesh.edges, field.tet_to_field, mesh.tet_to_edge, mesh.tet_to_tri)
        f_coils = np.zeros((nf, len(coils)))
        R_dc = np.full((len(coils),), np.nan)
        dirichlet_tris = self._dirichlet_tris()
        for k, coil in enumerate(coils):
            tets, J = self._coil_density(coil)
            J = self._divergence_free(tets, J, dirichlet_tris)
            f_coils[:, k] = magnetostatic_source._source_builder(*args, tets, field.dofcodes3d, _DPTS, J, empty, nf)
            sigma = self._conductivity(tets)
            if np.all(sigma > 0):
                vols = _tet_volumes(mesh, tets)
                R_dc[k] = float(np.sum(_DPTS[0, :, None] * vols[None, :] * np.sum(J**2, axis=0) / sigma[None, :]))
        br = np.zeros((3, n))
        for mag in magnets:
            br[:, mesh.get_tetrahedra(mag.tags)] = mag.remanence[:, None]
        rhs = [MU0 * f_coils]
        mag_tets = np.flatnonzero(np.any(br != 0, axis=0)).astype(np.int64)
        if mag_tets.size > 0:
            uinv = np.linalg.inv(np.moveaxis(ur[:, :, mag_tets].real, 2, 0))
            g = np.einsum("nij,jn->in", uinv, br[:, mag_tets])
            G = np.repeat(g[:, None, :], _DPTS.shape[1], axis=1)
            zeroF = np.zeros_like(G)
            f_mag = magnetostatic_source._source_builder(*args, mag_tets, field.dofcodes3d, _DPTS, zeroF, G, nf)
            rhs.append(f_mag[:, None])
        b = np.hstack(rhs)

        # --- Boundary conditions and solve
        fixed = np.unique(field.tri_to_field[:, dirichlet_tris]) if dirichlet_tris.size else np.zeros((0,), np.int64)
        mask = np.ones(nf, dtype=bool)
        mask[fixed] = False
        free = np.flatnonzero(mask)
        Aff = A[free, :][:, free].tocsc()
        logger.info(f"Magnetostatic solve: {free.size} DoFs, {b.shape[1]} right hand side(s).")
        X = np.zeros((nf, b.shape[1]))
        # One factorisation for all right hand sides
        sol, report = self.solveroutine.solve(Aff, b[free, :], np.arange(free.size), direct=direct_solver,
                                              matrix_type=MatrixType.SPD, nthreads=nthreads)
        X[free, :] = np.real(np.asarray(sol)).reshape(free.size, b.shape[1])
        self.solveroutine.reset()

        # --- Post processing
        # Energy form L_ij = ∫ (μ0 μr)⁻¹ ∇×A_i · ∇×A_j dV = A_iᵀ K A_j / μ0. It equals ∫ A_i · J_j dV, but K removes
        # the (regularised, possibly large) gradient part of A that a not exactly divergence free J brings in.
        nc = len(coils)
        KX = K @ X
        Lmat = X[:, :nc].T @ KX[:, :nc] / MU0
        Lmat = 0.5 * (Lmat + Lmat.T)
        currents = np.array([c.current for c in coils], dtype=np.float64)
        A_mag = X[:, nc] if mag_tets.size > 0 else None
        psi_mag = (X[:, :nc].T @ KX[:, nc] / MU0) if A_mag is not None else np.zeros((nc,))
        total = X[:, :nc] @ currents + (A_mag if A_mag is not None else 0.0)

        if report is not None:
            self.data.setreport([report], **self._params)
        fd: MSField = self.data.field.new(**self._params)
        fd.A = total
        fd.A_coils = X[:, :nc]
        fd.A_magnets = A_mag
        fd.basis = field
        fd.coil_names = [c.name for c in coils]
        fd.currents = currents
        fd.L = Lmat
        fd.psi_magnets = np.asarray(psi_mag, dtype=np.float64)
        fd.R_dc = R_dc
        fd._ur = np.real(ur)
        fd._br = br
        self._completed = True
        logger.info(f"Magnetostatic solve complete in {time.time() - t0:.2f} s.")
        return self.data
