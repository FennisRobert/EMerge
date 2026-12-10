# [Written by Claude] All code in this module was written by Claude (AI).
"""Every propagating port mode gets a characteristic impedance, also when it is not labelled TEM: the TE10 mode of
a hollow waveguide (single conductor: Zpi from the wall current, Zpv/Zvi with a voltage integration line) and a
dispersive microstrip mode (two conductors: the integration lines as for TEM)."""
import numpy as np
import pytest

import emerge as em

mm = 0.001
A, B, L = 22.86 * mm, 10.16 * mm, 20 * mm      # WR-90, TE10 cutoff 6.557 GHz
ETA0 = 376.730313


def _wr90(definition: str, line: bool, f: float = 10e9):
    em.cleanup()
    sim = em.Simulation("wr90_z0", reset_settings=True)
    box = em.geo.Box(A, B, L)
    sim.commit_geometry()
    sim.mw.set_frequency(f)
    sim.mw.set_resolution(0.15)
    sim.generate_mesh()
    port = sim.mw.bc.WavePort(box.face("-z"), 1)
    port.impedance_definition = definition
    if line:
        port.set_integration_line((A / 2, 0, 0), (A / 2, B, 0), 201)
    sim.mw.modal_analysis(port, 1, direct=False, freq=f)
    k0 = 2 * np.pi * f / 299792458
    mode = port.get_modes(k0)[0]
    zte = ETA0 / np.sqrt(1 - (299792458 / (2 * A) / f) ** 2)
    return mode, zte


def test_wr90_pi_without_line():
    # Zpi = pi^2 b / (8 a) Z_TE (the current on one broad wall)
    mode, zte = _wr90("PI", False)
    assert mode.modetype != "TEM"
    assert mode.Z0 == pytest.approx(np.pi ** 2 * B / (8 * A) * zte, rel=0.02)


def test_wr90_pv_needs_a_line():
    # without a voltage line: Zpi; with one across the middle of the broad wall: Zpv = 2 b / a Z_TE
    mode, zte = _wr90("PV", False)
    assert mode.Z0 == pytest.approx(np.pi ** 2 * B / (8 * A) * zte, rel=0.02)
    mode, zte = _wr90("PV", True)
    assert mode.Z0 == pytest.approx(2 * B / A * zte, rel=0.02)


def test_wr90_vi_with_line():
    mode, zte = _wr90("VI", True)
    assert mode.Z0 == pytest.approx(np.pi * B / (2 * A) * zte, rel=0.02)


def test_dispersive_microstrip_mode_keeps_its_impedance():
    # 50 ohm microstrip on 0.508 mm at 20 GHz: Hz/Hxy exceeds qtem_limit, the mode is not labelled TEM; its Z0 is
    # computed from the integration lines (it stayed at the default of 50 ohm before).
    em.cleanup()
    h, w, f = 0.508, 1.1, 20e9
    sim = em.Simulation("ms_z0", reset_settings=True)
    lay = em.geo.PCB(h, unit=mm, material=em.Material(er=3.66), layers=2)
    lay.new(0, 0, w, (1, 0), trace_layer=1).store("p1").straight(10, w)
    face = lay.modal_port(lay.load("p1"), 1, height=10 * h, width=24 * h)
    traces = lay.compile_paths(True)
    lay.determine_bounds(leftmargin=0, topmargin=12 * h, rightmargin=0, bottommargin=12 * h)
    lay.generate_pcb(True, merge=True)
    lay.generate_air(10 * h)
    sim.commit_geometry()
    sim.mw.set_frequency(f)
    sim.mw.set_resolution(0.25)
    sim.mesher.set_boundary_size(traces, 0.5 * mm)
    sim.generate_mesh()
    port = sim.mw.bc.WavePort(face, 1)
    sim.mw.bc.PEC(traces)
    sim.mw.modal_analysis(port, 1, direct=False, freq=f)
    mode = port.get_modes(2 * np.pi * f / 299792458)[0]
    assert mode.modetype != "TEM"
    assert 45 < mode.Z0 < 62 and mode.Z0 != 50.0
    em.cleanup()
