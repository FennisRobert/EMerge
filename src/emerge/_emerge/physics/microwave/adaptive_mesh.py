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

# Last Cleanup: 2026-03-XX
from typing import Callable, Sequence

from .microwave_data import MWField
from .assembly.emr_microwave import assemble_robin_bc_bvec
from .assembly.system_pattern import bc_has_abc2_term, bc_has_matrix_term
from .assembly.wpbc_multimode import assembled_side, rest_projection
from .bcs import BoundaryCondition, FloquetPort, PortBC, RobinBC, WavePort
from ...const import C0, MU0
from ...mth.integrals import gaus_quad_tri
from ...periodic import Periodic
import numpy as np
from loguru import logger
from emr.adaptive_mesh import compute_residuals
from emr.residual_estimate import compute_missing_energy as _missing_energy
from emr.robinbc import generate_points_3d

FACE_DPTS = gaus_quad_tri(5)  # the face quadrature rule of emr.adaptive_mesh


def print_sparam_matrix(pre: str, S: np.ndarray):
    """
    Print an N x N complex S-parameter matrix in dB∠deg format.
    Magnitude in dB rounded to 2 decimals, phase in degrees with 1 decimal.
    """
    S = np.asarray(S)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("S must be a square (N x N) complex matrix")

    N = S.shape[0]
    logger.debug(pre + "S-parameter matrix (dB ∠ deg):")

    for i in range(N):
        row_str = []
        for j in range(N):
            mag_db = 20 * np.log10(np.abs(S[i, j]) + np.finfo(float).eps)
            phase_deg = np.degrees(np.angle(S[i, j]))
            row_str.append(f"{mag_db:6.2f} dB ∠ {phase_deg:6.1f}°")
        logger.debug(" | ".join(row_str))


def compute_convergence(Sold: np.ndarray, Snew: np.ndarray) -> float:
    """
    Return a single scalar: max |Snew - Sold|.
    Works for shapes (N,N) or (..., N, N); reduces over all axes.
    """

    Sold = np.asarray(Sold)
    Snew = np.asarray(Snew)
    print_sparam_matrix("Old:", Sold)
    print_sparam_matrix("New", Snew)
    if Sold.shape != Snew.shape:
        raise ValueError("Sold and Snew must have identical shapes")
    # amp_conv = float(np.abs(np.abs(Snew) - np.abs(Sold)).max())
    mag_conv = float(np.abs(np.abs(Snew) - np.abs(Sold)).max())
    amp_conv = float(np.abs(Snew - Sold).max())
    phase_conv = (
        float(np.abs(np.angle(Sold / Snew)).max()) * 180 / np.pi
    )
    return amp_conv, mag_conv, phase_conv


# [Written by Claude]
class FaceResidualData:
    """The conditions the assembled system imposes on the mesh faces, for the residual error indicator.

    Follows Assembler.assemble_freq_matrix. With F = μr⁻¹ ∇×E and the outward normal n, the boundary terms impose

        n×F = γ E_t + c_curl ∇ₜ×∇ₜ×E - c_div ∇ₜ∇ₜ·E + U

    where U holds the port excitation and the dense mode projections of a WavePort or FloquetPort. On a sheet
    inside the mesh (e.g. a LumpedPort) the left hand side is the jump of n×F.

    Attributes:
        active: (n_tets,) False for the tets removed from the system (conductor interiors and voids).
        er, ur: (3, 3, n_tets) The material tensors of the system, None if they were not given.
        kind: (n_tris,) FACE_SKIP, FACE_JUMP, FACE_SHEET or FACE_BOUNDARY.
        gamma: (n_tris,) The Robin coefficient γ.
        abc2: (2, n_tris) The second order ABC coefficients (c_curl, c_div).
    """

    # Same values as in emr/src/microwave/adaptive_mesh.rs
    FACE_SKIP: int = 0
    FACE_JUMP: int = 1
    FACE_SHEET: int = 2
    FACE_BOUNDARY: int = 3

    def __init__(
        self,
        field: MWField,
        bcs: list[BoundaryCondition],
        pec_dofs: np.ndarray,
        conductor_tets: np.ndarray,
        er: np.ndarray | None = None,
        ur: np.ndarray | None = None,
    ):
        """Collects the face conditions of one frequency.

        Args:
            field (MWField): The solution
            bcs (list[BoundaryCondition]): The boundary conditions it was solved with
            pec_dofs (np.ndarray): The DoFs that were set to zero
            conductor_tets (np.ndarray): The tets that were not assembled
            er (np.ndarray | None, optional): The (3, 3, n_tets) relative permittivity. Defaults to None.
            ur (np.ndarray | None, optional): The (3, 3, n_tets) relative permeability. Defaults to None.
        """
        mesh, basis = field.mesh, field.basis
        self.mesh = mesh
        self.basis = basis
        self.k0: float = field.k0
        self.er: np.ndarray | None = er
        self.ur: np.ndarray | None = ur

        self.active: np.ndarray = np.ones(mesh.n_tets, dtype=bool)
        self.active[conductor_tets] = False
        self.gamma: np.ndarray = np.zeros(mesh.n_tris, dtype=np.complex128)
        self.abc2: np.ndarray = np.zeros((2, mesh.n_tris), dtype=np.complex128)

        # Per term: the triangles, U at the quadrature points (3, NQ, n) and the excitation it belongs to
        self._sources: list[tuple[np.ndarray, np.ndarray, int | float]] = []
        # Per term: the triangles, the mode profile (3, NQ, n) and the row vector that projects a solution on it
        self._projections: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        robin = np.zeros(mesh.n_tris, dtype=bool)
        for bc in bcs:
            if isinstance(bc, RobinBC):
                tri_ids = mesh.get_triangles(bc.tags)
                robin[tri_ids] = True
                self._add_condition(bc, tri_ids, field._der)

        is_pec = np.zeros(basis.n_field, dtype=bool)
        is_pec[pec_dofs] = True
        skip = np.all(is_pec[basis.tri_to_field], axis=0)
        for bc in bcs:
            if isinstance(bc, Periodic):
                skip[mesh.get_triangles(bc.face1.tags)] = True
                skip[mesh.get_triangles(bc.face2.tags)] = True

        # A face with one assembled tet is a boundary, also without a boundary condition (PMC: n×F = 0). A split
        # sheet (ThinConductor) has its own field, and the same condition, on each side.
        adjacent = mesh.tri_to_tet
        n_sides = np.sum((adjacent >= 0) & self.active[np.maximum(adjacent, 0)], axis=0)
        split = np.zeros(mesh.n_tris, dtype=bool)
        split[np.asarray(basis._split_tris, dtype=np.int64)] = True
        kind = np.where(robin, self.FACE_SHEET, self.FACE_JUMP)
        kind[(n_sides == 1) | split] = self.FACE_BOUNDARY
        kind[skip | (n_sides == 0)] = self.FACE_SKIP
        self.kind: np.ndarray = kind.astype(np.int64)

    def _add_condition(self, bc: RobinBC, tri_ids: np.ndarray, er: np.ndarray) -> None:
        """Adds the terms of one boundary condition, see Assembler._assemble_robin_terms."""
        k0 = self.k0
        excited = isinstance(bc, PortBC) and bc._include_force and bc.driven
        if bc_has_abc2_term(bc):
            self.abc2[:, tri_ids] += np.array(bc.get_abccorr(k0))[:, None]

        if bc_has_matrix_term(bc) and isinstance(bc, WavePort):
            modes = bc.get_modepf_kappa_all(k0, *self.basis.face_geometry(tri_ids))
            for number, mode_profile, kappa in modes:
                profile = self._evaluate(mode_profile, tri_ids)
                overlap = -assemble_robin_bc_bvec(self.basis, tri_ids, mode_profile)
                self._projections.append((tri_ids, profile, -1.0 / (1j * C0 * k0 * MU0 * kappa) * overlap))
                if excited:
                    self._sources.append((tri_ids, -2 * profile, number))
            if bc.absorb_rest:
                self._add_rest_absorption(bc, tri_ids, modes, er)
            return

        if bc_has_matrix_term(bc):
            gamma = bc.get_gamma(k0)
            if bc.material_correction:
                gamma = gamma * np.sqrt(er[self.mesh.tri_to_tet[0, tri_ids]])
            self.gamma[tri_ids] += gamma
            if isinstance(bc, FloquetPort):
                for i in range(bc.n_basis):
                    def mode_field(x, y, z, i=i):
                        return bc.basis_field(k0, i, x, y, "Exy")

                    overlap = -np.conj(assemble_robin_bc_bvec(self.basis, tri_ids, mode_field))
                    coeff = (bc.basis_gamma(k0, i) - bc.get_gamma(k0)) / bc.basis_norm(k0, i)
                    self._projections.append((tri_ids, self._evaluate(mode_field, tri_ids), coeff * overlap))
        if excited:
            for number, Ufunc in bc._iter_modes(k0):
                self._sources.append((tri_ids, self._evaluate(Ufunc, tri_ids), number))

    def _add_rest_absorption(self, port: WavePort, tri_ids: np.ndarray, modes: list, er: np.ndarray) -> None:
        """Adds the term of a WavePort with absorb_rest, see add_rest_absorption in assembly/wpbc_multimode.py.

        With P E = E_t - Σ_m a_m(E) e_m it is γ P E - Σ_m w_m ∫γ e_m·P E dS / ∫e_m·w_m dS.
        """
        gamma = port.rest_gamma(self.k0, er[assembled_side(self.mesh, tri_ids, self.active)])
        self.gamma[tri_ids] += gamma
        amplitudes, overlaps, products = rest_projection(self.basis, tri_ids, port, modes, gamma, self.k0)
        rests = overlaps - amplitudes @ products
        for m, (mode, (_, mode_profile, kappa)) in enumerate(zip(port.get_modes(self.k0), modes)):
            e_m = self._evaluate(mode.E_function.calcExy, tri_ids)
            w_m = self._evaluate(mode_profile, tri_ids) / (-1j * C0 * self.k0 * MU0 * kappa)
            self._projections.append((tri_ids, -gamma * e_m, amplitudes[:, m]))
            self._projections.append((tri_ids, -w_m, rests[:, m]))

    def _evaluate(self, function: Callable, tri_ids: np.ndarray) -> np.ndarray:
        """A global vector function at the face quadrature points of the triangles, as (3, NQ, n_tris)."""
        x, y, z = generate_points_3d(self.mesh.nodes, self.mesh.tris, FACE_DPTS, tri_ids)
        return np.asarray(function(x, y, z), dtype=np.complex128).reshape(3, FACE_DPTS.shape[1], len(tri_ids))

    def sources(
        self, excitations: Sequence[int | float], solutions: Sequence[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The term U of a number of solutions.

        Args:
            excitations (Sequence[int | float]): The S-matrix indices of the driven port modes
            solutions (Sequence[np.ndarray]): Their solution vectors

        Returns:
            tuple[np.ndarray, np.ndarray]: Per triangle its column in U (-1 without one), and U (n_exc, 3, NQ, n)
        """
        # Per term: the excitation it belongs to, the triangles, its amplitude and U
        terms = []
        for i, (excitation, solution) in enumerate(zip(excitations, solutions)):
            terms += [(i, tri_ids, 1.0, U) for tri_ids, U, number in self._sources if number == excitation]
            terms += [(i, tri_ids, row @ solution, profile) for tri_ids, profile, row in self._projections]
        index = np.full(self.mesh.n_tris, -1, dtype=np.int64)
        all_tris = np.unique(np.concatenate([tri_ids for _, tri_ids, _, _ in terms])) if terms else np.zeros(0, int)
        index[all_tris] = np.arange(len(all_tris))
        U = np.zeros((len(excitations), 3, FACE_DPTS.shape[1], len(all_tris)), dtype=np.complex128)
        for i, tri_ids, amplitude, values in terms:
            U[i][:, :, index[tri_ids]] += amplitude * values
        return index, U


# [Written by Claude]
def compute_residual_terms(
    field: MWField, faces: FaceResidualData, *excitations: int | float
) -> tuple[np.ndarray, np.ndarray]:
    """The squared terms of the residual error indicator, summed over the excitations.

    Args:
        field (MWField): The MWField object to analyse
        faces (FaceResidualData): The conditions on the mesh faces
        *excitations (int | float): The S-matrix indices of the excitations

    Returns:
        tuple[np.ndarray, np.ndarray]: The volume, charge, interior face and boundary face terms (4, n_tets), and
        the longest edge of every tet
    """
    mesh, basis = field.mesh, field.basis
    solutions = [field._fields[excitation] for excitation in excitations]
    source_index, source = faces.sources(excitations, solutions)
    return compute_residuals(
        mesh.nodes, mesh.tets, mesh.tris, mesh.edges, solutions, mesh.edge_lengths, mesh.areas,
        mesh.tet_to_edge, mesh.tet_to_tri, mesh.tri_to_edge, mesh.tri_to_tet, basis.tet_to_field,
        field._der, field._dur, faces.active, faces.kind, faces.gamma, faces.abc2, source_index, source,
        field.k0, basis.dofcodes3d,
    )


def compute_error_estimate(field: MWField, faces: FaceResidualData) -> tuple[np.ndarray, np.ndarray]:
    """The FERRET-1 residual error indicator of every tetrahedron.

    Per excitation p the indicator is the energy residual

        η²(K,p) = h_K² ‖∇×μr⁻¹∇×E - k0² εr E‖² + h_K² k0² ‖∇·(εr E)‖²
                + ½ Σ_F h_F (‖[n×μr⁻¹∇×E]‖² + k0² ‖[n·εr E]‖²)     (interior faces)
                + Σ_F h_F ‖g‖²                                      (boundary faces, g: see FaceResidualData)

    and η(K) = sqrt(Σ_p η²(K,p)). The error of every S-parameter is bounded by products of the local energy errors
    of two excitations, so the sum over the excitations covers the whole S-matrix.

    Args:
        field (MWField): The MWField object to analyse
        faces (FaceResidualData): The conditions on the mesh faces

    Returns:
        tuple[np.ndarray, np.ndarray]: The error indicator and the longest edge of every tet, both (n_tets,)
    """
    terms, sizes = compute_residual_terms(field, faces, *field._fields)
    return np.sqrt(np.sum(terms, axis=0)), sizes


# [Written by Claude]
def compute_missing_energy(
    field: MWField, faces: FaceResidualData, *excitations: int | float
) -> tuple[np.ndarray, np.ndarray]:
    """The energy that the next higher functions of the elements would take out of the error of every tetrahedron.

    The residual of Maxwell's equations is tested with functions that the elements do not have: potentials for the
    charge (electric energy) and vector potentials for the current (magnetic energy), each on all the tetrahedra on
    which it lives, see emr/src/microwave/residual_estimate.rs. The material tensors enter in full, so the stretched
    tensors of a perfectly matched layer do not appear as an error.

    Args:
        field (MWField): The MWField object to analyse
        faces (FaceResidualData): The conditions on the mesh faces, with the material tensors
        *excitations (int | float): The S-matrix indices of the excitations. Without one: all of them

    Returns:
        tuple[np.ndarray, np.ndarray]: The electric and the magnetic energy (J), summed over the excitations, as
        (2, n_tets), and the longest edge of every tet
    """
    mesh, basis = field.mesh, field.basis
    # No function on a face whose tangential field a condition gives or ties: conductors, ports, absorbing and
    # periodic faces. The faces of the outer wall have a tet on one side only, the kernel leaves them out itself
    fixed = np.flatnonzero(faces.kind != FaceResidualData.FACE_JUMP)
    energy, sizes = np.zeros((2, mesh.n_tets)), None
    for excitation in excitations or field._fields:
        solution = np.asarray(field._fields[excitation], dtype=np.complex128)
        if not np.all(np.isfinite(solution)):
            raise ValueError("Non-finite values in the solution vector")
        part, sizes = _missing_energy(
            mesh.nodes, mesh.tets, mesh.tris, mesh.edges, solution, mesh.edge_lengths, mesh.tet_to_edge,
            mesh.tet_to_tri, basis.tet_to_field, faces.er, faces.ur, faces.active, fixed, field.k0, basis.dofcodes3d,
        )
        energy += part
    return energy, sizes


# [Written by Claude]
def compute_balanced_estimate(field: MWField, faces: FaceResidualData) -> tuple[np.ndarray, np.ndarray]:
    """The error of every tetrahedron that adaptive mesh refinement goes by.

    The error of an S-parameter is the bilinear form of the error fields of two excitations, in which the electric and
    the magnetic part have opposite signs. In a standing wave, as in a resonator, only their difference is left: too
    much capacitance and too little inductance cancel. The larger of the two bounds it, so a refinement takes the
    larger one first and brings the two together. With w_e, w_m the energies of compute_missing_energy and W their
    sums over all tets

        η²(K) = (W_e⁸ w_e(K) + W_m⁸ w_m(K)) / max(W_e, W_m)⁸

    The exponent does that without a jump: parts of the same size count the same, and of two that differ by a factor
    of 1.5 the larger one counts 25 times as much.

    Args:
        field (MWField): The MWField object to analyse
        faces (FaceResidualData): The conditions on the mesh faces, with the material tensors

    Returns:
        tuple[np.ndarray, np.ndarray]: The error and the longest edge of every tet, both (n_tets,)
    """
    energy, sizes = compute_missing_energy(field, faces)
    total = energy.sum(axis=1)
    weights = (total / max(total.max(), np.finfo(float).tiny)) ** 8
    return np.sqrt(weights @ energy), sizes
