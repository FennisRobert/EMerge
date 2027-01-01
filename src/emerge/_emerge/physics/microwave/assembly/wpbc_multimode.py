# [Written by Claude] All code in this module was written by Claude (AI).
from __future__ import annotations
import numpy as np
from functools import partial
from typing import Callable
from ....elements import Nedelec2
from ....mesh3d import Mesh3D
from ....const import MU0, C0
from ....mth.integrals import surface_integral
from .emr_microwave import assemble_robin_bc, assemble_robin_bc_bvec
from .wpbc import assemble_Bmatrix_entries


############################################################
#       DENSE WAVE PORT BOUNDARY CONDITION, ALL MODES      #
############################################################


def assemble_wpbc_multimode(
    field: Nedelec2,
    surf_triangle_indices: np.ndarray,
    active_dof_ids: np.ndarray,
    modes: list[tuple[int | float, Callable, complex]],
    k0: float,
) -> tuple[np.ndarray, dict[int | float, np.ndarray]]:
    """Assembles the dense Wave Port Boundary Condition of a port with several modes.

    The single mode WPBC (assemble_wpbc) adds -1/(j w0 mu0 kappa_m) G_m G_mᵀ for the first mode. Here the
    same rank-1 term is added for every mode m, each with its own mode overlap vector
    G_m = ∫ (γ_m e_tm + ∇e_zm) · N dS and kappa_m. The modes are orthogonal in ∫ e_tn · w_m dS, so the sum
    is the projection on all port modes, each absorbed with its own propagation constant. The excitation
    vector of mode m is -2 G_m.

    Args:
        field (Nedelec2): The Nedelec2 field object.
        surf_triangle_indices (np.ndarray): Indices of the port surface triangles.
        active_dof_ids (np.ndarray): The port DoFs to expand the block over (see wpbc_dofs).
        modes (list[tuple[int | float, Callable, complex]]): Per mode the S-matrix index, the effective mode
            profile γ_m e_tm + ∇e_zm and kappa_m (WavePort.get_modepf_kappa_all).
        k0 (float): The free space wavenumber.

    Returns:
        tuple[np.ndarray, dict[int | float, np.ndarray]]: The dense B-matrix values (ordered as
        wpbc_rowcol(active_dof_ids)) and the excitation vector of every S-matrix index.
    """
    w0 = C0 * k0
    values = np.zeros((len(active_dof_ids) ** 2,), dtype=np.complex128)
    excitations: dict[int | float, np.ndarray] = {}
    for number, mprof, kappa_m in modes:
        G = assemble_robin_bc_bvec(field, surf_triangle_indices, mprof)
        values += assemble_Bmatrix_entries(G, -1.0 / (1j * w0 * MU0 * kappa_m), active_dof_ids)
        excitations[number] = -2 * G
    return values, excitations


############################################################
#             ABSORPTION OF WHAT IS NOT A MODE             #
############################################################


def assembled_side(mesh: Mesh3D, tri_ids: np.ndarray, assembled: np.ndarray) -> np.ndarray:
    """The tet beside every triangle that is part of the system: the other side of a port inside the mesh can be a
    conductor or a void, whose material does not count.

    Args:
        mesh (Mesh3D): The mesh.
        tri_ids (np.ndarray): The port surface triangles.
        assembled (np.ndarray): (n_tets,) True for the tets that are assembled.

    Returns:
        np.ndarray: One tet index per triangle.
    """
    first, second = mesh.tri_to_tet[:, tri_ids]
    return np.where(assembled[first] | (second < 0), first, second)


def rest_projection(
    field: Nedelec2,
    surf_triangle_indices: np.ndarray,
    port,
    modes: list[tuple[int | float, Callable, complex]],
    gamma: np.ndarray,
    k0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The integrals that take the port modes out of the field on the face of a WavePort with absorb_rest.

    The field that is left without the port modes is

        P E = E_t - Σ_m a_m(E) e_tm,    a_m(E) = ∫E_t·w_m dS / ∫e_tm·w_m dS

    with the amplitudes a_m that also give the S-parameters. P e_tm = 0 for every mode of the port.

    Args:
        field (Nedelec2): The Nedelec2 field object.
        surf_triangle_indices (np.ndarray): Indices of the port surface triangles.
        port (WavePort): The port.
        modes (list[tuple[int | float, Callable, complex]]): Its mode profiles (WavePort.get_modepf_kappa_all).
        gamma (np.ndarray): The Robin coefficient γ of every port triangle (WavePort.rest_gamma).
        k0 (float): The free space wavenumber.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: a_m(N_i) and ∫γ N_i·e_tm dS as (n_field, n_modes), and
        ∫γ e_tm·e_tn dS as (n_modes, n_modes)
    """
    w0 = C0 * k0
    fields = [mode.E_function.calcExy for mode in port.get_modes(k0)]
    amplitudes = np.zeros((field.n_field, len(fields)), dtype=np.complex128)
    overlaps = np.zeros_like(amplitudes)
    for m, (e_m, (_, w_m, kappa_m)) in enumerate(zip(fields, modes)):
        def weighted(x, y, z, e_m=e_m):
            # The points are those of all triangles for the first quadrature point, then for the second, ...
            return e_m(x, y, z) * np.tile(gamma, x.shape[0] // gamma.shape[0])

        # assemble_robin_bc_bvec returns -∫N·U dS, and ∫e_tm·w_m dS is -j w0 mu0 kappa_m
        amplitudes[:, m] = assemble_robin_bc_bvec(field, surf_triangle_indices, w_m) / (1j * w0 * MU0 * kappa_m)
        overlaps[:, m] = -assemble_robin_bc_bvec(field, surf_triangle_indices, weighted)

    nodes, tris = field.face_geometry(surf_triangle_indices)
    products = np.zeros((len(fields), len(fields)), dtype=np.complex128)
    known: dict[int, np.ndarray] = {}  # every integral asks for the fields at the same points

    def dot(x, y, z, m, n):
        for i in (m, n):
            if i not in known:
                known[i] = fields[i](x, y, z)
        return np.sum(known[m] * known[n], axis=0)

    for m in range(len(fields)):
        for n in range(m + 1):
            integral = surface_integral(nodes, tris, partial(dot, m=m, n=n), gamma, gq_order=5)
            products[m, n] = products[n, m] = integral
    return amplitudes, overlaps, products


def add_rest_absorption(
    values: np.ndarray,
    field: Nedelec2,
    surf_triangle_indices: np.ndarray,
    active_dof_ids: np.ndarray,
    port,
    modes: list[tuple[int | float, Callable, complex]],
    k0: float,
    er: np.ndarray,
    tets: np.ndarray,
) -> None:
    """Adds a first order absorbing condition for all fields that are not a mode of the port to its dense block.

    The port term of assemble_wpbc_multimode is zero for such a field: a magnetic wall, which reflects it. Here
    ∫γ (P N_i)·(P N_j) dS is added, with P from rest_projection. This term is symmetric, and it is zero for the port
    modes: they are absorbed, excited and measured as before. It only has the DoFs of the block, so the sparsity
    pattern of the system stays the same.

    Args:
        values (np.ndarray): The dense block of the port, ordered as wpbc_rowcol(active_dof_ids). Changed in place.
        field (Nedelec2): The Nedelec2 field object.
        surf_triangle_indices (np.ndarray): Indices of the port surface triangles.
        active_dof_ids (np.ndarray): The port DoFs the block is expanded over (see wpbc_dofs).
        port (WavePort): The port.
        modes (list[tuple[int | float, Callable, complex]]): Its mode profiles (WavePort.get_modepf_kappa_all).
        k0 (float): The free space wavenumber.
        er (np.ndarray): The relative permittivity of every tet as (3, 3, n_tets).
        tets (np.ndarray): The tets that are assembled.
    """
    assembled = np.zeros(field.mesh.n_tets, dtype=bool)
    assembled[tets] = True
    sides = assembled_side(field.mesh, surf_triangle_indices, assembled)
    gamma = port.rest_gamma(k0, np.trace(er[:, :, sides]) / 3)
    amplitudes, overlaps, products = rest_projection(field, surf_triangle_indices, port, modes, gamma, k0)

    # With the Robin matrix M of γ: PᵀMP = M - b aᵀ - a bᵀ + a C aᵀ = M - (h aᵀ + a hᵀ), h = b - a C / 2
    n = active_dof_ids.shape[0]
    a, b = amplitudes[active_dof_ids], overlaps[active_dof_ids]
    product = (b - 0.5 * a @ products) @ a.T
    block = values.reshape(n, n)
    block -= product
    block -= product.T
    entries, rows, cols = assemble_robin_bc(field, surf_triangle_indices, gamma)
    position = np.zeros(field.n_field, dtype=np.int64)
    position[active_dof_ids] = np.arange(n)
    np.add.at(values, position[rows] * n + position[cols], entries)


############################################################
#                  FLOQUET PORT PROJECTION                 #
############################################################


def assemble_floquet_port(
    field: Nedelec2,
    surf_triangle_indices: np.ndarray,
    active_dof_ids: np.ndarray,
    port,
    k0: float,
) -> tuple[np.ndarray, dict[int | float, np.ndarray]]:
    """Assembles the dense Floquet mode projection of a FloquetPort.

    The port operator is n×∇×E = Γ E_t with

        Γ E_t = γ_r E_t + Σ_i (γ_i - γ_r) e_i ∬ E_t·e_i* dS / ∬ |e_i|² dS

    for the basis modes e_i of the port (TE and TM Floquet harmonics, orthogonal in ∬ e_i·e_j* dS over the
    cell). γ_r E_t is the Robin term of the system pattern (FloquetPort.get_gamma); this function returns the
    dense remainder Σ_i (γ_i - γ_r)/N_i G_i G_i^H with G_i = ∫ N·e_i dS, and the excitation -2 Σ_i c_i γ_i G_i
    of every S-matrix mode.

    Args:
        field (Nedelec2): The Nedelec2 field object.
        surf_triangle_indices (np.ndarray): Indices of the port surface triangles.
        active_dof_ids (np.ndarray): The port DoFs to expand the block over (see wpbc_dofs).
        port (FloquetPort): The Floquet port.
        k0 (float): The free space wavenumber.

    Returns:
        tuple[np.ndarray, dict[int | float, np.ndarray]]: The dense B-matrix values (ordered as
        wpbc_rowcol(active_dof_ids)) and the excitation vector of every S-matrix index.
    """
    gamma_r = port.get_gamma(k0)
    n = len(active_dof_ids)
    block = np.zeros((n, n), dtype=np.complex128)
    G = []
    for i in range(port.n_basis):
        def e_i(x, y, z, i=i):
            return port.basis_field(k0, i, x, y, "Exy")

        Gi = assemble_robin_bc_bvec(field, surf_triangle_indices, e_i)
        gamma_i = port.basis_gamma(k0, i)
        Ga = Gi[active_dof_ids]
        block += (gamma_i - gamma_r) / port.basis_norm(k0, i) * np.outer(Ga, np.conj(Ga))
        G.append(gamma_i * Gi)
    excitations: dict[int | float, np.ndarray] = {}
    for number, mode_nr in port._iter_port_numbers():
        excitations[number] = -2 * sum(c * g for c, g in zip(port._mode_coeffs(mode_nr), G) if c != 0)
    return block.ravel(), excitations
