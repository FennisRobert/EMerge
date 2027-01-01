# [Written by Claude] All code in this module was written by Claude (AI).
"""Second order (curved) elements: the setting higher_order_elements."""
import os

import numpy as np
import pytest
from scipy.special import hankel2, jn_zeros, jv

import emerge as em
from emerge._emerge.curvature import tri6_locate, tri6_map

mm = 0.001
C0 = 299792458.0
RI, RO, LENGTH = 1.0 * mm, 2.3 * mm, 20 * mm


@pytest.fixture(autouse=True)
def _cleanup():
    em.cleanup()
    yield
    em.cleanup()


def _coax(curved: bool, name: str = "coax", scale: float = 1.0, **kwargs):
    sim = em.Simulation(name, loglevel="ERROR", **kwargs)
    sim.settings.higher_order_elements = curved
    if scale != 1.0:
        sim.set_scale_factor(scale)
    coax = em.geo.CoaxCylinder(RO * scale, RI * scale, LENGTH * scale)
    sim.commit_geometry()
    sim.mw.set_frequency(18e9)
    sim.mw.set_resolution(0.33)
    sim.mesher.set_domain_size(coax, 1.2 * mm * scale)
    sim.generate_mesh()
    sim.mw.bc.WavePort(coax.front, 1, modetype="TEM")
    sim.mw.bc.WavePort(coax.back, 2, modetype="TEM")
    return sim, coax


def _s(data) -> tuple[complex, complex]:
    grid = data.scalar.grid
    return complex(np.ravel(grid.S(1, 1))[0]), complex(np.ravel(grid.S(2, 1))[0])


def _phase_error(S21: complex) -> float:
    return abs(np.degrees(np.angle(S21 * np.exp(2j * np.pi * 18e9 / C0 * LENGTH))))


def test_cavity_frequency():
    # TM010 of a round cavity: the straight elements make it too small
    a = 0.05
    f0 = C0 * jn_zeros(0, 1)[0] / (2 * np.pi * a)
    errors = {}
    for curved in (False, True):
        with em.Simulation("cavity", loglevel="ERROR") as sim:
            sim.settings.higher_order_elements = curved
            em.geo.Cylinder(a, 0.04)
            sim.mw.set_frequency(f0)
            sim.commit_geometry()
            sim.generate_mesh()
            data = sim.mw.eigenmode(f0 * 0.97, nmodes=3)
            errors[curved] = min(abs(field.freq / f0 - 1) for field in data.field)
        em.cleanup()
    assert errors[True] < 1e-3
    assert errors[True] < errors[False] / 10


def test_coax_line():
    S = {}
    for curved in (False, True):
        sim, _ = _coax(curved)
        S[curved] = _s(sim.mw.run_sweep())
        basis = sim.mw.basis
        # Only the elements next to the conductors are curved, and none if the setting is off
        assert (basis.curved is not None and 0 < basis.curved.tets.size < sim.mesh.n_tets) == curved
        assert (sim.mesh.curved_edges.size > 0) == curved
        em.cleanup()
    assert abs(S[True][0]) < 10 ** (-50 / 20)
    assert abs(S[True][0]) < abs(S[False][0])
    assert _phase_error(S[True][1]) < 0.25
    assert _phase_error(S[True][1]) < _phase_error(S[False][1]) / 2
    assert abs(abs(S[True][0]) ** 2 + abs(S[True][1]) ** 2 - 1) < 1e-5


def test_coax_conductor_loss():
    # The attenuation of the walls: Rs / (2 η ln(b/a)) (1/a + 1/b)
    sigma = 1e5
    sim, coax = _coax(True)
    ports = coax.front.tags + coax.back.tags
    walls = type(coax.front)([tag for tag in coax.boundary().tags if tag not in ports])
    sim.mw.bc.SurfaceImpedance(walls, material=em.Material(cond=sigma))
    S21 = _s(sim.mw.run_sweep())[1]
    Rs = np.sqrt(np.pi * 18e9 * 4e-7 * np.pi / sigma)
    alpha = Rs / (2 * 376.730313 * np.log(RO / RI)) * (1 / RI + 1 / RO)
    np.testing.assert_allclose(-np.log(abs(S21)), alpha * LENGTH, rtol=1e-2)


def test_thin_conductor_walls():
    # Both conductors of the line are PEC walls about as thin as the sagitta of their facets. The elements inside them
    # cannot follow the surface, they must not flatten it: nothing is computed in them.
    wall = 0.2 * mm
    with em.Simulation("walls", loglevel="ERROR") as sim:
        inner = em.geo.CoaxCylinder(RI, RI - wall, LENGTH).set_material(em.lib.PEC)
        outer = em.geo.CoaxCylinder(RO + wall, RO, LENGTH).set_material(em.lib.PEC)
        coax = em.geo.CoaxCylinder(RO, RI, LENGTH)
        sim.commit_geometry()
        sim.mw.set_frequency(18e9)
        sim.mw.set_resolution(0.33)
        for body in (inner, outer, coax):
            sim.mesher.set_domain_size(body, 1.2 * mm)
        sim.generate_mesh()
        sim.mw.bc.WavePort(coax.front, 1, modetype="TEM")
        sim.mw.bc.WavePort(coax.back, 2, modetype="TEM")
        data = sim.mw.run_sweep()
        S11, S21 = _s(data)
        assert abs(S11) < 10 ** (-50 / 20)
        assert _phase_error(S21) < 0.25

        curved, mesh = sim.mw.basis.curved, sim.mesh
        kept = np.linalg.norm(curved.edge_displacements, axis=0)
        full = np.linalg.norm(mesh.curved_displacements[:, np.isin(mesh.curved_edges, curved.edges)], axis=0)
        assert np.mean(kept > 0.99 * full) > 0.99
        assert curved.folded.size > 0

        # The field right next to the walls, also where a straight element of the wall covers the air
        phi = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        for r in (1.005 * RI, 0.998 * RO):
            x, y = r * np.cos(phi), r * np.sin(phi)
            E = np.linalg.norm(np.array(data.field[0].interpolate(x, y, np.full(60, 7 * mm)).E), axis=0)
            np.testing.assert_allclose(E * r / np.median(E * r), 1.0, atol=0.25)
        # and nothing inside of them
        for r in (RI - wall / 2, RO + wall / 2):
            x, y = r * np.cos(phi), r * np.sin(phi)
            inside = np.linalg.norm(np.array(data.field[0].interpolate(x, y, np.full(60, 7 * mm)).E), axis=0)
            assert inside.max() < 1e-9 * E.max()


def test_scaled_model():
    # The curvature follows the size scaling of the model
    sim, _ = _coax(True, scale=1000.0)
    middle = sim.mesh.edge_centers[:, sim.mesh.curved_edges] + sim.mesh.curved_displacements
    r = np.hypot(middle[0], middle[1])
    assert np.minimum(abs(r - RI), abs(r - RO)).max() < 1e-9
    S11, S21 = _s(sim.mw.run_sweep())
    assert abs(S11) < 10 ** (-50 / 20)
    assert _phase_error(S21) < 0.25


def test_adaptive_mesh_refinement():
    # The refined mesh is not made by GMSH: its new edges are projected on the geometry
    sim, _ = _coax(True)
    n_tets = sim.mesh.n_tets
    sim.adaptive_mesh_refinement(max_steps=2, convergence=1e-9)
    mesh = sim.mesh
    assert mesh.n_tets > n_tets
    middle = mesh.edge_centers[:, mesh.curved_edges] + mesh.curved_displacements
    r = np.hypot(middle[0], middle[1])
    assert np.minimum(abs(r - RI), abs(r - RO)).max() < 1e-9
    S11, S21 = _s(sim.mw.run_sweep())
    assert abs(S11) < 10 ** (-50 / 20)
    assert _phase_error(S21) < 0.2


@pytest.mark.parametrize("store_system", ["joblib", "msgpack"])
def test_save_and_load(store_system, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    name = "curved"
    points = np.array([[1.02, 1.6, 2.29], [0.0, 0.0, 0.0], [7.0, 7.0, 7.0]]) * mm
    with _coax(True, name, save_file=True, store_system=store_system)[0] as sim:
        before = np.array(sim.mw.run_sweep().field[0].interpolate(*points).E)
    em.cleanup()
    with em.Simulation(name, load_file=True, store_system=store_system) as sim:
        after = np.array(sim.data.mw.field[0].interpolate(*points).E)
    np.testing.assert_allclose(after, before, rtol=1e-9)
    # TEM: E falls with 1/r, also right at the curved conductors
    E = np.linalg.norm(before, axis=0)
    np.testing.assert_allclose(E * points[0] / (E[1] * points[0, 1]), 1.0, atol=0.05)


def test_locate_rejects_points_outside():
    # The inverse of the quadratic map does not converge for every point outside of the triangle
    nodes = np.array([[0.0, 1.0, 0.0, 0.5, 0.62, 0.0], [0.0, 0.0, 1.0, 0.12, 0.62, 0.5]])
    tris = np.arange(6)[:, None]
    rng = np.random.default_rng(0)
    xy = rng.uniform(-0.3, 1.3, (2, 20000))
    ids, tri, y, _ = tri6_locate(nodes, tris, xy)
    lam = np.vstack([1 - y[0] - y[1], y])
    np.testing.assert_allclose(tri6_map(nodes, tris[:, tri], lam)[0], xy[:, ids], atol=1e-6)
    # The fraction found is the area: 1/2 and the two parabola segments with sagitta 0.12 (√2 for the oblique side)
    area = 0.5 + 2 / 3 * 0.12 * (-1 + np.sqrt(2) * np.sqrt(2))
    assert abs(ids.size / 20000 * 1.6**2 - area) < 0.02


def _echo_width_pec_tm(k: float, a: float, angles: np.ndarray) -> np.ndarray:
    """The bistatic echo width over the wavelength of a PEC cylinder, for E along its axis (forward at 0)."""
    n = np.arange(-20, 21)
    c = jv(n, k * a) / hankel2(n, k * a)
    return 2 / np.pi * np.abs(np.sum(c * np.exp(1j * np.outer(angles, n)), axis=1)) ** 2


def test_scattering_pec_cylinder():
    # A slab of an infinitely long PEC cylinder between PEC planes. The Stratton-Chu integral used to skip points
    # on conductors where E is small, although H carries the current there.
    lam, a, R, H = 1.0, 0.15, 2.0, 0.05
    errors = {}
    for curved in (False, True):
        sim = em.Simulation("rcs", loglevel="ERROR")
        sim.settings.higher_order_elements = curved
        rod = em.geo.Cylinder(a, H).set_material(em.lib.PEC)
        air = em.geo.Cylinder(R, H)
        sim.commit_geometry()
        sim.mw.set_frequency(C0 / lam)
        sim.mw.set_resolution(0.2)

        def mantle(volume, skip=()):
            tags = [t for t in volume.boundary().tags if t not in skip and t not in caps]
            return type(volume.front)(tags)

        caps = rod.front.tags + rod.back.tags + air.front.tags + air.back.tags
        surface = mantle(rod)
        outer = mantle(air, surface.tags)
        sim.mesher.set_face_size(surface, 0.12)
        sim.generate_mesh()
        incident = sim.mw.bc.ScatteredField(outer, definition="EA")
        incident.set_excitations(polarizations=0)
        incident.radius = R
        data = sim.mw.run_scattered()
        cut = data.field[0].farfield_2d((1, 0, 0), em.ZAX, surface, ang_range=(0, 180), origin=(0, 0, H / 2))
        width = np.abs(cut.RCS) / (2 * H**2)
        theory = _echo_width_pec_tm(2 * np.pi / lam, a, np.asarray(cut.ang))
        errors[curved] = np.linalg.norm(width - theory) / np.linalg.norm(theory)
        em.cleanup()
    assert errors[True] < 0.06
    assert errors[True] < errors[False]
