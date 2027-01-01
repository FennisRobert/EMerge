# [Written by Claude] All code in this module was written by Claude (AI).
""" WavePort(absorb_rest=True): fields that are not a mode of the port are absorbed instead of reflected, and the modes
of the port do not notice it."""
import numpy as np
import pytest

import emerge as em
from emerge._emerge.physics.microwave.adaptive_mesh import compute_residual_terms

mm = 0.001
A, B = 22.86 * mm, 10.16 * mm      # WR-90
C0 = 299792458


def _sparams(sim, freqs):
    sim.mw.set_frequency(list(freqs))
    S = np.asarray(sim.mw.run_sweep().scalar.grid.Sp)
    em.cleanup()
    return S


def _guide(freqs, modes, absorb_rest, er_low=1.0, er_high=1.0, resolution=0.2, length=20 * mm):
    """A WR-90 guide with a different material in its lower half. The first port has `modes` modes, the second one
    only the first of them."""
    em.cleanup()
    sim = em.Simulation("absorb_rest", loglevel="ERROR")
    low = em.geo.Box(A, B / 2, length).set_material(em.Material(er=er_low))
    high = em.geo.Box(A, B / 2, length, position=(0, B / 2, 0)).set_material(em.Material(er=er_high))
    sim.commit_geometry()
    sim.mw.set_frequency(max(freqs))
    sim.mw.set_resolution(resolution)
    sim.generate_mesh()
    sim.mw.bc.WavePort(em.select(low.face("-z"), high.face("-z")), 1, number_of_modes=modes, modetype=None)
    sim.mw.bc.WavePort(
        em.select(low.face("+z"), high.face("+z")), 2, number_of_modes=1, modetype=None, absorb_rest=absorb_rest
    )
    return sim


def _te20_reflection(f, er=1.0):
    """What a first order absorbing boundary reflects of the TE20 mode."""
    k = np.sqrt(er) * 2 * np.pi * f / C0
    beta = np.sqrt(k**2 - (2 * np.pi / A) ** 2)
    return (k - beta) / (k + beta)


def test_other_modes_see_a_first_order_absorbing_boundary():
    # TE20 propagates above 13.1 GHz and is not a mode of the second port
    freqs = [14e9, 20e9]
    for absorb_rest in (False, True):
        S = _sparams(_guide(freqs, 2, absorb_rest, resolution=0.15), freqs)
        for f, s in zip(freqs, S):
            expected = _te20_reflection(f) if absorb_rest else 1.0
            assert abs(s[1, 1]) == pytest.approx(expected, abs=0.003), (absorb_rest, f)
            # The mode of both ports passes without reflection, a plain absorbing boundary would reflect 6% at 14 GHz
            assert abs(s[2, 0]) == pytest.approx(1.0, abs=5e-4), (absorb_rest, f)
            assert abs(s[0, 0]) < 1e-3, (absorb_rest, f)


@pytest.mark.parametrize("void_first", [True, False])
def test_material_of_the_solved_side(void_first):
    # The port lies between the guide and a void block, whose material does not count
    f, er = 12e9, 4.0
    em.cleanup()
    sim = em.Simulation("absorb_rest_void", loglevel="ERROR")

    def block():
        return em.geo.Box(A, B, 5 * mm, position=(0, 0, 20 * mm))

    void = block() if void_first else None
    guide = em.geo.Box(A, B, 20 * mm).set_material(em.Material(er=er))
    void = void or block()
    sim.commit_geometry()
    sim.mw.set_frequency(f)
    sim.mw.set_resolution(0.2)
    sim.generate_mesh()
    sim.mw.bc.Void(void)
    sim.mw.bc.WavePort(guide.face("-z"), 1, number_of_modes=2, modetype=None)
    sim.mw.bc.WavePort(guide.face("+z"), 2, number_of_modes=1, modetype=None, absorb_rest=True)
    S = _sparams(sim, [f])[0]
    assert abs(S[1, 1]) == pytest.approx(_te20_reflection(f, er), abs=0.005)


def test_hybrid_modes_do_not_notice_it():
    # A half filled guide: E_z and H_z of the modes are not small, and they are not orthogonal in E_t
    freqs = [15e9]
    plain = _sparams(_guide(freqs, 3, False, er_low=4.0), freqs)[0]
    S = _sparams(_guide(freqs, 3, True, er_low=4.0), freqs)[0]
    assert np.allclose(S, S.T, atol=1e-3)
    assert abs(S[3, 0]) == pytest.approx(1.0, abs=1e-3)
    assert abs(S[0, 0]) < 5e-3
    assert np.allclose(S[[0, 0, 3], [0, 3, 3]], plain[[0, 0, 3], [0, 3, 3]], atol=2e-3)
    # The second and the third mode propagate and came back completely
    assert np.all(np.linalg.norm(plain[1:3, 1:3], axis=0) > 0.99)
    assert np.all(np.linalg.norm(S[1:3, 1:3], axis=0) < 0.3), np.abs(S)


def test_light_that_a_gap_in_a_dielectric_guide_radiates():
    # A silicon strip in oxide for 1.55 um, drawn in mm: what a gap radiates forward arrives at the ports next to the
    # mode. One port mode with absorb_rest gives the result of twelve modes, one mode alone does not
    f, length, gap, width, height = C0 / 1.55e-3, 2.4 * mm, 0.2 * mm, 1.9 * mm, 0.81 * mm
    results = []
    for modes, absorb_rest in ((12, False), (1, True), (1, False)):
        em.cleanup()
        sim = em.Simulation("absorb_rest_gap", loglevel="ERROR")
        silicon, oxide = em.Material(er=3.476**2), em.Material(er=1.444**2)
        # The upper half for the quasi-TM mode (E along y): the symmetry plane y = 0 has no condition, so it is PEC
        half = (length - gap) / 2
        cores = [
            em.geo.Box(0.5 * mm, 0.11 * mm, half, position=(-0.25 * mm, 0, z)).set_material(silicon)
            for z in (0, half + gap)
        ]
        cladding = em.geo.Box(width, height, length, position=(-width / 2, 0, 0)).set_material(oxide)
        for core in cores:
            cladding = em.geo.subtract(cladding, core, remove_tool=False)
        sim.commit_geometry()
        sim.mw.set_frequency(f)
        sim.mesher.max_size = 0.22 * mm
        for core in cores:
            sim.mesher.set_domain_size(core, 0.1 * mm)
        sim.generate_mesh()
        for number, core, side in ((1, cores[0], "-z"), (2, cores[1], "+z")):
            faces = em.select(core.face(side), cladding.face(side))
            sim.mw.bc.WavePort(faces, number, number_of_modes=modes, modetype=None, absorb_rest=absorb_rest)
        for side in ("-x", "+x", "+y"):
            sim.mw.bc.AbsorbingBoundary(cladding.face(side))
        S = _sparams(sim, [f])[0]
        results.append(np.abs([S[0, 0], S[modes, 0]]))
    many, one, alone = results
    assert many == pytest.approx([0.134, 0.90], abs=0.02)
    assert np.all(np.abs(one - many) < 2e-3), results
    assert np.all(np.abs(alone - many) > 6e-3), results


def test_residual_of_the_error_indicator():
    # The condition on the port face that the error indicator checks is the one of the system matrix: what is left of it
    # gets smaller with the mesh. Without the term of the absorbed fields it stays as large as the field
    def residual(resolution):
        sim = _guide([13e9, 15e9], 3, True, er_low=2.5, resolution=resolution)
        data, faces = sim.mw._run_adaptive_mesh(1, 15e9)
        field = data.field[-1]
        values = [np.sqrt(compute_residual_terms(field, faces, key)[0][3].sum()) for key in field._fields]
        faces._projections, faces.gamma = faces._projections[:-2], 0 * faces.gamma
        without = [np.sqrt(compute_residual_terms(field, faces, key)[0][3].sum()) for key in field._fields]
        em.cleanup()
        return np.array(values), np.array(without)

    coarse, _ = residual(0.35)
    fine, without = residual(0.12)
    assert np.all(fine < 0.5 * coarse), (coarse, fine)
    # The second and the third mode of the first port arrive at a port without them
    assert np.all(fine[1:3] < 0.1 * without[1:3]), (fine, without)
