# [Written by Claude] All code in this module was written by Claude (AI).
"""Tests of the magnetostatic physics (Simulation.ms) against analytical solutions.

- Coax: inductance per length μ0/(2π)·(μr_inner/4 + μr_sleeve·ln(c/a) + ln(b/c)), the B field and the DC resistance
  of a conductor between two terminals.
- Two coaxial rings (axis coils): mutual inductance against the formula of two circular filaments, self inductance,
  resistance and the field at the centre.
- Axially magnetised cylinder: B on the axis, also as a half model with a MagneticSymmetry plane.
- A new mesh resets the basis.
"""
import gmsh
import numpy as np
import pytest
from scipy.special import ellipk, ellipe
import emerge as em
from emerge._emerge.const import MU0

SIGMA = 5.8e7


def _mesh(sim, hmax, fine=()):
    sim.commit_geometry()
    gmsh.option.setNumber("Mesh.MeshSizeMax", hmax)
    for obj, size in fine:
        sim.mesher.set_domain_size(obj, size)
    sim.generate_mesh()


def _coax(ur_inner=1.0, ur_sleeve=None):
    a, c, b, length = 2e-3, 5e-3, 10e-3, 10e-3
    sim = em.Simulation("test_ms_coax")
    sim.set_physics(False, False, True)
    em.geo.Cylinder(b, length)
    if ur_sleeve is not None:
        em.geo.CoaxCylinder(c, a, length).set_material(em.Material(ur=ur_sleeve))
    inner = em.geo.Cylinder(a, length).set_material(em.Material(ur=ur_inner, cond=SIGMA))
    _mesh(sim, 1.2e-3)
    sim.ms.bc.Coil(inner, current=1.0, terminal_in=inner.face("bottom"), terminal_out=inner.face("top"))
    f = sim.ms.run_static().field[-1]
    us = 1.0 if ur_sleeve is None else ur_sleeve
    L_th = MU0 * length / (2 * np.pi) * (ur_inner / 4 + us * np.log(c / a) + np.log(b / c))
    return sim, f, L_th, (a, b, length)


def test_coax_inductance_field_resistance():
    sim, f, L_th, (a, b, length) = _coax()
    assert f.inductance() == pytest.approx(L_th, rel=0.02)
    # [Written by Claude] The wire is a polygon in the mesh: compare with the meshed cross section V / length
    from emerge._emerge.physics.magnetostatic.magnetostatic_3d import _tet_volumes
    coil_tets = sim.mesh.get_tetrahedra(sim.ms.bc.coils[0].tags)
    area_mesh = _tet_volumes(sim.mesh, coil_tets).sum() / length
    assert f.R_dc[0] == pytest.approx(length / (SIGMA * area_mesh), rel=0.01)
    assert f.R_dc[0] == pytest.approx(length / (SIGMA * np.pi * a * a), rel=0.10)
    r = np.array([1e-3, 4e-3, 8e-3])
    B = f.interpolate(r, 0 * r, 0 * r + length / 2)
    B_th = np.where(r < a, MU0 * r / (2 * np.pi * a * a), MU0 / (2 * np.pi * r))
    np.testing.assert_allclose(B.By, B_th, rtol=0.05)
    np.testing.assert_allclose(B.Hy, B_th / MU0, rtol=0.05)


def test_coax_iron():
    """Magnetic inner conductor (μr = 100) and an iron sleeve (μr = 1000) around it."""
    _, f, L_th, _ = _coax(ur_inner=100.0)
    assert f.inductance() == pytest.approx(L_th, rel=0.02)
    _, f, L_th, _ = _coax(ur_sleeve=1000.0)
    assert f.inductance() == pytest.approx(L_th, rel=0.02)


def test_two_rings_mutual_inductance():
    R, w, d = 10e-3, 1e-3, 10e-3
    sim = em.Simulation("test_ms_rings")
    sim.set_physics(False, False, True)
    em.geo.Cylinder(60e-3, 120e-3, cs=em.GCS.displace(0, 0, -60e-3))
    copper = em.Material(cond=SIGMA)
    r1 = em.geo.CoaxCylinder(R + w / 2, R - w / 2, w, cs=em.GCS.displace(0, 0, -d / 2 - w / 2)).set_material(copper)
    r2 = em.geo.CoaxCylinder(R + w / 2, R - w / 2, w, cs=em.GCS.displace(0, 0, d / 2 - w / 2)).set_material(copper)
    _mesh(sim, 20e-3, [(r1, 1e-3), (r2, 1e-3)])
    sim.ms.bc.Coil(r1, current=1.0, turns=10, axis_direction=(0, 0, 1), name="A")
    sim.ms.bc.Coil(r2, current=2.0, turns=5, axis_direction=(0, 0, 1), name="B")
    f = sim.ms.run_static().field[-1]

    k2 = 4 * R * R / ((2 * R) ** 2 + d * d)
    k = np.sqrt(k2)
    M_th = MU0 * R * ((2 / k - k) * ellipk(k2) - 2 / k * ellipe(k2))  # two circular filaments
    L_th = MU0 * R * (np.log(8 * R / (0.447049 * w)) - 2)  # ring of square cross section (GMD 0.447 w)
    assert f.inductance("A", "B") == pytest.approx(50 * M_th, rel=0.03)
    assert f.inductance("A") == pytest.approx(100 * L_th, rel=0.03)
    assert f.inductance("B") / 25 == pytest.approx(f.inductance("A") / 100, rel=0.01)
    np.testing.assert_allclose(f.R_dc, np.array([100, 25]) * 2 * np.pi * R / (SIGMA * w * w), rtol=0.01)
    np.testing.assert_allclose(f.flux_linkage, f.L @ np.array([1.0, 2.0]))
    B0 = f.interpolate(np.zeros(1), np.zeros(1), np.zeros(1)).Bz[0]
    assert B0 == pytest.approx(2 * MU0 * 10 * R**2 / (2 * (R**2 + (d / 2) ** 2) ** 1.5), rel=0.02)


def _magnet(half: bool):
    a, h = 5e-3, 5e-3
    sim = em.Simulation("test_ms_magnet")
    sim.set_physics(False, False, True)
    z0 = 0.0 if half else -40e-3
    air = em.geo.Cylinder(40e-3, 40e-3 - z0, cs=em.GCS.displace(0, 0, z0))
    mag = em.geo.Cylinder(a, h if half else 2 * h, cs=em.GCS.displace(0, 0, 0.0 if half else -h))
    mag.set_material(em.Material(ur=1.0))
    _mesh(sim, 8e-3, [(mag, 1e-3)])
    if half:
        sim.ms.bc.MagneticSymmetry(_bottom_faces(air, mag))
    sim.ms.bc.PermanentMagnet(mag, remanence=(0, 0, 1.0))
    f = sim.ms.run_static().field[-1]
    z = np.array([0.5e-3, 3e-3, 8e-3])
    B = f.interpolate(0 * z, 0 * z, z)
    B_th = 0.5 * ((z + h) / np.sqrt((z + h) ** 2 + a * a) - (z - h) / np.sqrt((z - h) ** 2 + a * a))
    return B.Bz, B_th, f


def _bottom_faces(*objs):
    from emerge._emerge.selection import FaceSelection
    tags = []
    for o in objs:
        tags.extend(o.face("bottom").tags)
    return FaceSelection(tags)


def test_permanent_magnet_axis_field():
    Bz, B_th, f = _magnet(half=False)
    np.testing.assert_allclose(Bz[:2], B_th[:2], rtol=0.01)  # inside the finely meshed magnet
    np.testing.assert_allclose(Bz[2:], B_th[2:], rtol=0.03)  # outside, in the coarse air mesh
    assert f.L.shape == (0, 0)


def test_permanent_magnet_symmetry_plane():
    Bz, B_th, _ = _magnet(half=True)
    np.testing.assert_allclose(Bz, B_th, rtol=0.03)  # the half model has half the elements


def test_basis_reset_on_new_mesh():
    from emerge._emerge.aura.emerge_tools import refine_mesh_step
    sim, f, L_th, _ = _coax()
    n_first = sim.mesh.n_tets
    new, _ = refine_mesh_step(sim.mesh, np.ones(sim.mesh.n_tets), growth=0.2)
    sim._install_refined_mesh(new)
    assert sim.ms.basis is None
    f2 = sim.ms.run_static().field[-1]
    assert sim.mesh.n_tets > n_first and f2.basis.mesh is sim.mesh
    assert f2.inductance() == pytest.approx(L_th, rel=0.02)
