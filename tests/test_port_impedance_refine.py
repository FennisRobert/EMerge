# [Written by Claude] All code in this module was written by Claude (AI).
"""Characteristic impedance of TEM wave ports on an adaptively refined 2D port mesh (settings.mw_port_zo_refine)."""
import numpy as np
import pytest

import emerge as em

mm = 0.001


@pytest.fixture(autouse=True)
def _restore_settings():
    yield
    em.cleanup()


def _coax(refine: bool, definition: str):
    """An air coax of 50 ohm, its port face meshed coarsely."""
    sim = em.Simulation("coaxzo")
    sim.settings.mw_port_zo_refine = refine
    ro = 2 * mm
    ri = em.coax_rin(ro, 1.0, 50)
    coax = em.geo.CoaxCylinder(ro, ri, 10 * mm)
    sim.commit_geometry()
    sim.mw.set_frequency(2e9)
    sim.mw.set_resolution(0.2)
    sim.generate_mesh()
    port = sim.mw.bc.WavePort(coax.face("-z"), 1)
    port.impedance_definition = definition
    k0 = 2 * np.pi * 2e9 / 299792458
    sim.mw.modal_analysis(port, 1, direct=False, TEM=True, freq=2e9)
    return sim, port, port.get_modes(k0)[0]


def _microstrip(refine: bool, definition: str, freq: float = 1e9, cache_dir: str = "", tol: float | None = None):
    """A 50 ohm microstrip on 0.508 mm (er 3.66) in a box, its port face meshed with 0.5 mm."""
    h, w = 0.508, 1.1
    sim = em.Simulation("mszo")
    sim.settings.mw_port_zo_refine = refine
    sim.settings.mw_port_zo_cache_dir = cache_dir
    if tol is not None:
        sim.settings.mw_port_zo_tol = tol
    lay = em.geo.PCB(h, unit=mm, material=em.Material(er=3.66), layers=2)
    lay.new(0, 0, w, (1, 0), trace_layer=1).store("p1").straight(10, w)
    face = lay.modal_port(lay.load("p1"), 1, height=10 * h, width=24 * h)
    traces = lay.compile_paths(True)
    lay.determine_bounds(leftmargin=0, topmargin=12 * h, rightmargin=0, bottommargin=12 * h)
    lay.generate_pcb(True, merge=True)
    lay.generate_air(10 * h)
    sim.commit_geometry()
    sim.mw.set_frequency(freq)
    freq = freq[0] if isinstance(freq, list) else freq
    sim.mw.set_resolution(0.25)
    sim.mesher.set_face_size(face, 0.5 * mm)
    sim.mesher.set_boundary_size(traces, 0.5 * mm)
    sim.generate_mesh()
    port = sim.mw.bc.WavePort(face, 1)
    sim.mw.bc.PEC(traces)
    port.impedance_definition = definition
    sim.mw.modal_analysis(port, 1, direct=False, TEM=True, freq=freq)
    k0 = 2 * np.pi * freq / 299792458
    return sim, port, port.get_modes(k0)[0]


@pytest.mark.parametrize("definition", ["PV", "PI", "VI"])
def test_coax_impedance_converges_to_the_analytic_value(definition):
    _, _, mode = _coax(True, definition)
    assert abs(mode.Z0 - 50) < 0.5            # 1 %
    assert hasattr(mode, "Z0_mesh")


def test_microstrip_definitions_agree_after_refinement():
    # On the 3D mesh the three definitions spread from 47.6 to 53.8 ohm; a quasi-TEM line at 1 GHz has one Z0.
    z = {}
    for definition in ("PV", "PI", "VI"):
        _, _, mode = _microstrip(True, definition)
        z[definition] = mode.Z0
        assert mode.Z0_mesh != mode.Z0
    spread = (max(z.values()) - min(z.values())) / np.mean(list(z.values()))
    assert spread < 0.015, z


def test_only_the_impedance_changes():
    _, _, off = _microstrip(False, "PV")
    _, _, on = _microstrip(True, "PV")
    assert on.beta == pytest.approx(off.beta, rel=1e-9)
    assert on.Z0_mesh == pytest.approx(off.Z0, rel=1e-9)
    assert not hasattr(off, "Z0_mesh")


def test_ratio_over_the_sweep_is_checked():
    # the ratio converged / 3D mesh is computed at both ends of the sweep and where interpolation would miss it;
    # Z0 at a frequency in between matches a face converged at that frequency
    sim, port, _ = _microstrip(True, "PV", freq=[1e9, 40e9])
    r = port._zo_ratio[1]
    assert r.k[0] == pytest.approx(2 * np.pi * 1e9 / 299792458) and len(r.k) >= 3
    steps = len(port._zo_faces[1].history)
    k = 2 * np.pi * 15e9 / 299792458
    sim.mw.modal_analysis(port, 1, direct=False, TEM=True, freq=15e9)
    z = port.get_modes(k)[0].Z0
    assert len(port._zo_faces[1].history) == steps          # no new refinement
    from emerge._emerge.physics.microwave import port_impedance
    port_impedance._SHAPES.clear()
    port._zo_ratio = None
    sim.mw.modal_analysis(port, 1, direct=False, TEM=True, freq=15e9)
    assert z == pytest.approx(port.get_modes(k)[0].Z0, rel=0.006)


def test_converged_face_is_kept_over_analyses_and_runs(tmp_path):
    # in one process the converged face is kept for the next analysis of the same port (the passes of an adaptive
    # refinement), and with mw_port_zo_cache_dir also over runs; a port elsewhere gets its own face
    from emerge._emerge.physics.microwave import port_impedance
    port_impedance._SHAPES.clear()
    em.cleanup()
    sim, port, m = _microstrip(True, "PV", cache_dir=str(tmp_path))
    z, steps = m.Z0, len(port._zo_faces[1].history)
    assert steps > 0 and len(list(tmp_path.glob("zo_*.npz"))) == 1
    # a new run: nothing in memory, the face comes from the disk
    port_impedance._SHAPES.clear()
    em.cleanup()
    sim2, port2, m2 = _microstrip(True, "PV", cache_dir=str(tmp_path))
    assert port2._zo_faces[1].converged and len(port2._zo_faces[1].history) == steps
    assert m2.Z0 == pytest.approx(z, rel=1e-9)
    # a tighter tolerance than the cached face: converged anew
    port_impedance._SHAPES.clear()
    em.cleanup()
    sim3, port3, m3 = _microstrip(True, "PV", cache_dir=str(tmp_path), tol=0.001)
    assert port3._zo_faces[1].history[-1]["triangles"] > port._zo_faces[1].history[-1]["triangles"]


def test_face_solved_differently_takes_the_converged_impedance_directly():
    # the ratio needs the unrefined copy of the face to reproduce the impedance of the modal analysis; where the
    # analysis solved the face differently (here: its Z0 shifted by 5 %), Z0 is the converged impedance itself
    from emerge._emerge.physics.microwave import port_impedance
    sim, port, m = _microstrip(True, "PV")
    assert not port._zo_ratio[1].direct
    z_ref = m.Z0
    r_old = port._zo_ratio[1]
    shape = port_impedance._SHAPES[port._zo_faces[0]]
    r = port_impedance._Ratio(r_old.coarse)
    k0 = r_old.k[0]
    assert r.build(shape, k0, k0, k0, [m.beta], [1.05 * m.Z0_mesh], sim.mw._settings, port)
    assert r.direct
    assert r(k0)[0] == pytest.approx(z_ref, rel=1e-9)
