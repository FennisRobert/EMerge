# [Written by Claude] All code in this module was written by Claude (AI).
"""The error estimate of the adaptive refinement (emr/src/microwave/residual_estimate.rs)."""
from itertools import combinations

import numpy as np
import pytest

import emerge as em
from emerge._emerge.physics.microwave.adaptive_mesh import compute_balanced_estimate, compute_missing_energy

mm = 0.001
EPS0, MU0, C0 = 8.8541878128e-12, 4e-7 * np.pi, 299792458.0
# first order, mixed and complete second order, by the number of functions of a tetrahedron
SPACES = {6: (1, False), 20: (2, False), 30: (2, True)}
# The functions of the next order for the charge, in the barycentric coordinates of an edge, a face and a tetrahedron,
# whose corners are in the order of their numbers
POTENTIALS = {
    (6, 2): [lambda a, b: a * b],
    (20, 2): [lambda a, b: a * b * (a - b)],
    (30, 2): [lambda a, b: a * b * (5 * (a - b) ** 2 - 1)],
    (6, 3): [lambda a, b, c: a * b * c],
    (20, 3): [lambda a, b, c: a * b * c],
    (30, 3): [lambda a, b, c: a * b * c * (a - b), lambda a, b, c: a * b * c * (b - c)],
}


def _gauss_tet():
    """Barycentric coordinates and weights (sum 1) of a 125 point rule, exact up to degree 7 at least."""
    g, w = np.polynomial.legendre.leggauss(5)
    g, w = (g + 1) / 2, w / 2
    u, v, t = (a.ravel() for a in np.meshgrid(g, g, g, indexing="ij"))
    wt = np.einsum("i,j,k->ijk", w, w, w).ravel() * (1 - u) ** 2 * (1 - v) * 6
    l1, l2, l3 = u, (1 - u) * v, (1 - u) * (1 - v) * t
    return np.stack([1 - l1 - l2 - l3, l1, l2, l3], 1), wt


def _product(*lam):
    return np.prod(lam, axis=0)


def _slopes(p, L):
    """The derivatives of p with respect to its barycentric coordinates, exact (complex step)."""
    return np.stack([p(*(L + 1e-30j * unit).T).imag / 1e-30 for unit in np.eye(L.shape[1])], 1)


def _by_hand(field, er, ur, active, fixed, tet):
    """The energies of one tetrahedron from the field at the points of a quadrature in all tetrahedra around it."""
    mesh, k0 = field.mesh, field.k0
    L, wt = _gauss_tet()
    tets, functions = np.sort(mesh.tets, 0), len(field.basis.dofcodes3d)
    around = np.flatnonzero(np.isin(tets, tets[:, tet]).any(0))
    faces = [np.sort(mesh.tris[:, mesh.tet_to_tri[i, around]], 0).T.reshape(-1, 3) for i in range(4)]
    count = {}
    for i, rows in enumerate(faces):
        for t, tri, face in zip(around, mesh.tet_to_tri[i, around], map(tuple, rows)):
            count[face] = count.get(face, 0) + (1 if active[t] and tri not in fixed else -9)
    fixed_faces = [set(f) for f, c in count.items() if c != 2]

    def part(t, own):
        """Energies and residuals of the functions on the corners own in tetrahedron t."""
        X = mesh.nodes[:, tets[:, t]].T
        vol, grad = abs(np.linalg.det(np.c_[np.ones(4), X])) / 6, np.linalg.inv(np.c_[np.ones(4), X])[1:].T
        at = np.searchsorted(tets[:, t], own)
        f = field.interpolate(*(L @ X).T, False, np.full(len(L), t))
        curl = -2j * np.pi * field.freq * MU0 * (np.stack([f.Hx, f.Hy, f.Hz]) * f.ur)
        D, H = er[:, :, t] @ np.stack([f.Ex, f.Ey, f.Ez]), np.linalg.inv(ur[:, :, t]) @ curl
        eps, nu = np.abs(np.diag(er[:, :, t])), np.abs(np.diag(np.linalg.inv(ur[:, :, t])))
        potentials = POTENTIALS.get((functions, len(own)), [_product])
        g = np.stack([_slopes(p, L[:, at]) @ grad[at] for p in potentials])                 # (function, point, xyz)
        out = [vol * np.einsum("q,pqi,i,rqi->pr", wt, g, eps, g), -vol * np.einsum("q,iq,pqi->p", wt, D, g)]
        if len(own) > 2:
            b, db = _product(*L[:, at].T), _slopes(_product, L[:, at]) @ grad[at]
            c = np.stack([np.cross(db, unit) for unit in np.eye(3)])                         # curl of b times x, y, z
            out.append(vol * np.einsum("q,pqi,i,rqi->pr", wt, c, nu, c))
            out.append(vol * (np.einsum("q,iq,pqi->p", wt, H, c) - k0**2 * np.einsum("q,pq,q->p", wt, D, b)))
        return out

    energy = [0.0, 0.0]
    for own in (c for size in (2, 3, 4) for c in combinations(tets[:, tet], size)):
        if len(own) < 4 and any(set(own) <= f for f in fixed_faces):
            continue
        members = [t for t in around if set(own) <= set(tets[:, t])]
        parts = {t: part(t, np.array(own)) for t in members}
        for k, unit in ((0, 1.0), (2, 1 / k0**2))[: len(parts[tet]) // 2]:
            x = np.linalg.solve(sum(p[k] for p in parts.values()), sum(p[k + 1] for p in parts.values()))
            energy[k // 2] += 0.5 * EPS0 * unit * (x.conj() @ parts[tet][k] @ x).real
    return energy


def _probe_in_layers(space):
    """A lumped port on a copper block in a dielectric with a sheet beside it, one side open to a matched layer."""
    em.cleanup()
    sim = em.Simulation("ResidualEstimate", loglevel="ERROR", reset_settings=True)
    air, *pmls = em.geo.pmlbox(20 * mm, 16 * mm, 10 * mm, position=(-10 * mm, -8 * mm, 0), thickness=5 * mm, Nlayers=1, top=True)
    em.geo.Box(12 * mm, 10 * mm, 2 * mm, position=(-6 * mm, -5 * mm, 0)).set_material(em.Material(er=4.0, tand=0.02))
    em.geo.Box(6 * mm, 3 * mm, 1 * mm, position=(-3 * mm, -1.5 * mm, 2 * mm)).set_material(em.lib.COPPER)
    port = em.geo.Plate((0, -0.5 * mm, 0), (0, 1 * mm, 0), (0, 0, 2 * mm))
    sheet = em.geo.Plate((4 * mm, -3 * mm, 2 * mm), (1 * mm, 0, 0), (0, 6 * mm, 0))
    sim.commit_geometry()
    sim.mw.set_frequency([12e9])
    sim.mw.set_resolution(0.3)
    sim.mw.set_basis_space(*space)
    sim.generate_mesh()
    sim.mw.bc.LumpedPort(port, 1, width=1 * mm, height=2 * mm, direction=em.ZAX)
    sim.mw.bc.ThinConductor(sheet, em.lib.COPPER, 0.035 * mm)
    _, faces = sim.mw._run_adaptive_mesh(1, 12e9)
    return sim, faces, pmls, [*port.tags, *sheet.tags]


@pytest.fixture(scope="module", params=sorted(SPACES))
def probe(request):
    sim, faces, pmls, held = _probe_in_layers(SPACES[request.param])
    field = sim.mw.data.field[-1]
    assert len(field.basis.dofcodes3d) == request.param
    layer = sim.mesh.get_tetrahedra([t for p in pmls for t in p.tags])
    yield sim, field, faces, layer, set(sim.mesh.get_triangles(held).tolist())
    em.cleanup()


def test_estimate_is_the_energy_of_the_next_functions(probe):
    sim, field, faces, layer, held = probe
    (electric, magnetic), size = compute_missing_energy(field, faces)
    error = electric + magnetic
    mesh, metal, solved = sim.mesh, ~faces.active, np.flatnonzero(faces.active)
    largest = solved[np.argsort(error[solved])[::-1]]
    beside = [np.flatnonzero(np.isin(mesh.tet_to_tri, f).any(0) & ~metal) for f in ([*held], mesh.tet_to_tri[:, metal])]
    half = largest[: len(largest) // 2]
    tets = [*largest[:3], *largest[len(largest) // 2:][:3], *np.intersect1d(half, layer)[:3], *beside[0][:: len(beside[0]) // 6],
            *beside[1][:2]]
    for tet in tets:
        by_hand = _by_hand(field, faces.er, faces.ur, faces.active, held, tet)
        assert (electric[tet], magnetic[tet]) == pytest.approx(by_hand, rel=1e-6), tet
    assert size == pytest.approx(mesh.edge_lengths[mesh.tet_to_edge].max(0))


def test_larger_part_counts_more(probe):
    """The larger one of the electric and the magnetic energy counts in full, the other one less."""
    _, field, faces, _, _ = probe
    (electric, magnetic), _ = compute_missing_energy(field, faces)
    ratio = (electric.sum() / magnetic.sum()) ** 8
    expected = (electric * ratio + magnetic) / max(ratio, 1.0)
    assert field._solution_quality(faces)[0] ** 2 == pytest.approx(expected, rel=1e-9)


def test_conductors_have_no_error(probe):
    _, field, faces, _, _ = probe
    error, _ = compute_balanced_estimate(field, faces)
    assert not faces.active.all() and np.all(error[~faces.active] == 0) and np.all(error[faces.active] > 0)


def test_matched_layer_is_not_an_error(probe):
    """With the trace of the stretched tensors in place of the tensors, the layer alone would be refined."""
    _, field, faces, layer, _ = probe
    tensors = faces.er, faces.ur

    def share():
        energy = compute_missing_energy(field, faces)[0].sum(0)
        return energy[layer].sum() / energy.sum()

    full = share()
    try:
        faces.er, faces.ur = (np.eye(3)[:, :, None] * np.trace(m) / 3 for m in tensors)
        scalar = share()
    finally:
        faces.er, faces.ur = tensors
    assert full < 0.1 and scalar > 2 * full, (full, scalar)


def test_no_field_is_no_error_and_nan_is_refused(probe):
    _, field, faces, _, _ = probe
    solution = field._fields[1]
    try:
        field._fields[1] = 0 * solution
        assert not compute_balanced_estimate(field, faces)[0].any()
        field._fields[1] = np.nan * solution
        with pytest.raises(ValueError, match="Non-finite"):
            compute_balanced_estimate(field, faces)
    finally:
        field._fields[1] = solution


def _shares_of_the_true_error(functions, resolution):
    """The electric and the magnetic energy of the estimate over those of the true error in an empty waveguide, where
    the field is known."""
    em.cleanup()
    sim = em.Simulation("ResidualTruth", loglevel="ERROR", reset_settings=True)
    a = 22.86 * mm
    box = em.geo.Box(a, 30 * mm, 10.16 * mm)
    sim.commit_geometry()
    sim.mw.set_frequency([10e9])
    sim.mw.set_resolution(resolution)
    sim.mw.set_basis_space(*SPACES[functions])
    sim.generate_mesh()
    sim.mw.bc.RectangularWaveguide(box.face("front"), 1)
    sim.mw.bc.RectangularWaveguide(box.face("back"), 2)
    _, faces = sim.mw._run_adaptive_mesh(1, 10e9)
    field, mesh = sim.mw.data.field[-1], sim.mesh
    estimate = compute_missing_energy(field, faces, 1)[0].sum(1)

    L, wt = _gauss_tet()
    X = mesh.nodes[:, mesh.tets]
    x, y, z = np.einsum("qv,kvn->knq", L, X).reshape(3, -1)
    vol = np.abs(np.linalg.det((X[:, 1:] - X[:, :1]).transpose(2, 0, 1))) / 6
    field.excitation = {k: float(k == 1) for k in field._fields}
    f = field.interpolate(x, y, z, False)
    w0 = field.k0 * C0
    beta = np.sqrt(field.k0**2 - (np.pi / a) ** 2)
    Ez = np.sin(np.pi * x / a) * np.exp(-1j * beta * y)
    Hx = beta * Ez / (w0 * MU0)
    Hy = -1j * np.pi / a * np.cos(np.pi * x / a) * np.exp(-1j * beta * y) / (w0 * MU0)
    zero = 0 * Ez
    found, exact = np.stack([f.Ex, f.Ey, f.Ez, f.Hx, f.Hy, f.Hz]), np.stack([zero, zero, Ez, Hx, Hy, zero])
    weight = np.array([EPS0] * 3 + [MU0] * 3)[:, None] * np.outer(vol, wt).ravel() / 2
    amplitude = (weight * exact.conj() * found).sum() / (weight * np.abs(exact) ** 2).sum()
    true = (weight * np.abs(found - amplitude * exact) ** 2).sum(1).reshape(2, 3).sum(1)
    em.cleanup()
    return estimate / true


@pytest.mark.parametrize("functions, low, high", [
    (6, (1.2, 0.5), (1.9, 1.0)), (20, (0.7, 0.25), (1.3, 0.5)), (30, (0.06, 0.25), (0.18, 0.5))])
def test_estimate_is_a_fixed_part_of_the_true_error(functions, low, high):
    """The true error falls by a factor of 4 to 60 from the first to the second mesh, the share of it that the estimate
    finds stays."""
    coarse, fine = _shares_of_the_true_error(functions, 0.2), _shares_of_the_true_error(functions, 0.1)
    assert np.all(low < coarse) and np.all(coarse < high), coarse
    assert fine == pytest.approx(coarse, rel=0.35)


def _children(tets):
    """The eight parts of every tetrahedron (n, 4, 3), halved at its edges"""
    p = [tets[:, i] for i in range(4)]
    a = {(i, j): (p[i] + p[j]) / 2 for i, j in combinations(range(4), 2)}
    parts = [(p[0], a[0, 1], a[0, 2], a[0, 3]), (p[1], a[0, 1], a[1, 2], a[1, 3]), (p[2], a[0, 2], a[1, 2], a[2, 3]),
             (p[3], a[0, 3], a[1, 3], a[2, 3]), (a[0, 1], a[0, 2], a[0, 3], a[1, 3]), (a[0, 1], a[0, 2], a[1, 2], a[1, 3]),
             (a[0, 2], a[0, 3], a[1, 3], a[2, 3]), (a[0, 2], a[1, 2], a[1, 3], a[2, 3])]
    return np.concatenate([np.stack(part, 1) for part in parts])


@pytest.mark.parametrize("functions, shares", [(6, (0.9, 0.5)), (20, (0.4, 0.3)), (30, (0.25, 0.3))])
def test_shares_at_a_metal_edge(functions, shares):
    """The estimate finds much the same part of the electric and of the magnetic error, so the two may be compared. A
    strip without thickness between two planes has an exact field, infinite at its edges, and that is where its error
    is."""
    em.cleanup()
    sim = em.Simulation("ResidualStrip", loglevel="ERROR", reset_settings=True)
    b, w, length = 2 * mm, 1 * mm, 8 * mm
    box = em.geo.Box(w + 4 * b, length, b, (-w / 2 - 2 * b, 0, -b / 2))
    strip = em.geo.XYPlate(w, length, position=(-w / 2, 0, 0)).set_material(em.lib.PEC)
    sim.commit_geometry()
    sim.mw.set_frequency([5e9])
    sim.mw.set_resolution(0.05)
    sim.mw.set_basis_space(*SPACES[functions])
    sim.mesher.set_boundary_size(strip, 0.5 * mm)
    sim.generate_mesh()
    sim.mw.bc.ModalPort(box.face("front"), 1, modetype="TEM")
    sim.mw.bc.ModalPort(box.face("back"), 2, modetype="TEM")
    _, faces = sim.mw._run_adaptive_mesh(1, 5e9)
    field, mesh = sim.mw.data.field[-1], sim.mesh

    # The middle of the line, away from the ports. The tetrahedra at the edges are divided again and again towards them
    tets = mesh.nodes[:, mesh.tets].transpose(2, 1, 0)
    middle = np.flatnonzero(abs(tets[:, :, 1].mean(1) / length - 0.5) < 0.15)
    estimate = compute_missing_energy(field, faces, 1)[0][:, middle].sum(1)
    tets, points, weights = tets[middle], [], []
    L, wt = _gauss_tet()
    for level in range(5):
        distance = np.hypot(abs(tets[:, :, 0]) - w / 2, tets[:, :, 2]).min(1)
        edge = (distance < 1e-9) & (level < 4)
        part = tets[~edge]
        points.append(np.einsum("qv,nvk->nqk", L, part).reshape(-1, 3))
        weights.append(np.outer(abs(np.linalg.det(part[:, 1:] - part[:, :1])) / 6, wt).ravel())
        tets = _children(tets[edge])
    (x, y, z), weights = np.concatenate(points).T, np.concatenate(weights)

    # Ex - j Ez of the conformal map, with the cut of the root on the strip
    exact = 1 / np.sqrt(np.sinh(np.pi * (x + 1j * z) / b) ** 2 - np.sinh(np.pi * w / 2 / b) ** 2 + 0j)
    exact = np.where((exact * np.sign(x)).real < 0, -exact, exact)
    wave, zero = np.exp(-1j * field.k0 * y), 0 * x
    field.excitation = {k: float(k == 1) for k in field._fields}
    f = field.interpolate(x, y, z, False)
    true = []
    for scale, found, field_exact in (
        (EPS0, (f.Ex, f.Ey, f.Ez), (exact.real * wave, zero, -exact.imag * wave)),
        (MU0, (f.Hx, f.Hy, f.Hz), (-exact.imag * wave, zero, -exact.real * wave)),
    ):
        found, field_exact = np.stack(found), np.stack(field_exact)
        amplitude = (weights * field_exact.conj() * found).sum() / (weights * abs(field_exact) ** 2).sum()
        true.append(scale / 2 * (weights * abs(found - amplitude * field_exact) ** 2).sum())
    em.cleanup()
    assert estimate / true == pytest.approx(shares, rel=0.3)
