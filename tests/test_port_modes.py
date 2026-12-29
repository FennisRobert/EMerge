# [Written by Claude] All code in this module was written by Claude (AI).
import numpy as np

import emerge as em

""" Modal analysis of ports with several modes."""

mm = 0.001


def _two_wire_ports():
    """Two PEC wires in an air-filled PEC box: a TEM line with two modes, a two-mode port at both ends."""
    sim = em.Simulation("twowire")
    box = em.geo.Box(10 * mm, 10 * mm, 20 * mm, position=(-5 * mm, -5 * mm, 0))
    w1 = em.geo.Cylinder(0.6 * mm, 20 * mm, cs=em.GCS.displace(-2 * mm, 0, 0))
    w2 = em.geo.Cylinder(0.6 * mm, 20 * mm, cs=em.GCS.displace(2 * mm, 0, 0))
    air = em.geo.subtract(em.geo.subtract(box, w1), w2)
    sim.commit_geometry()
    sim.mw.set_frequency(3e9)
    sim.generate_mesh()
    p1 = sim.mw.bc.ModalPort(air.face("-z"), 1, number_of_modes=2)
    p2 = sim.mw.bc.ModalPort(air.face("+z"), 2, number_of_modes=2)
    return sim, p1, p2


def test_repeated_modal_analysis_replaces_modes():
    sim, p1, _ = _two_wire_ports()
    sim.mw.modal_analysis(p1, 2, direct=False, TEM=True, freq=3e9)
    sim.mw.modal_analysis(p1, 2, direct=False, TEM=True, freq=3e9)
    assert [len(modes) for modes in p1.available_modes.values()] == [2]
    em.cleanup()


def test_sweep_keeps_one_set_of_modes_per_frequency():
    # run_sweep analyses the ports at the mean frequency and then at every frequency of the sweep, which is the
    # same frequency here.
    sim, p1, p2 = _two_wire_ports()
    sim.mw.run_sweep()
    for port in (p1, p2):
        assert [len(modes) for modes in port.available_modes.values()] == [2]
        assert port.nmodes == 2
    em.cleanup()


if __name__ == "__main__":
    test_repeated_modal_analysis_replaces_modes()
    test_sweep_keeps_one_set_of_modes_per_frequency()


# [Written by Claude]
def test_modal_port_drops_lossy_evanescent_candidates():
    """With a lossy substrate the evanescent modes have a small Re(β). A ModalPort does not keep them as candidates
    when it follows its modes over frequency."""
    import emerge as em
    import numpy as np
    from emerge._emerge.physics.microwave.bcs.port_bcs import ModalPort

    em.cleanup()
    mm = 0.001
    model = em.Simulation("LossyEvanescent", loglevel="ERROR")
    pcb = em.geo.PCB(1.0, unit=mm, material=em.Material(er=3.55, tand=0.0021))
    pcb.new(0, 0, 1.77, (1, 0)).store("p1").straight(5).store("p2")
    pcb.compile_paths(merge=True)
    pcb.determine_bounds(topmargin=5, bottommargin=5)
    pcb.generate_pcb()
    pcb.generate_air(5)
    pcb.modal_port(pcb["p1"], 1, width_multiplier=5, height=3)
    model.commit_geometry()
    model.mw.set_frequency_range(1e9, 4e9, 3)
    model.generate_mesh()
    model.mw._initialize_field()
    model.mw._initialize_bc_data()
    (port,) = model.mw.bc.oftype(ModalPort)

    candidates = []
    continue_tracks = port._continue_tracks

    def record(k0, preds):
        candidates.extend(port.available_modes[k0])
        continue_tracks(k0, preds)

    port._continue_tracks = record
    for f in model.mw.frequencies:
        model.mw._compute_modes(f)
    assert candidates
    assert all(np.real(m.beta**2) > 0 for m in candidates), [m.beta for m in candidates]
    assert all(40 < m.Z0 < 65 for modes in port.available_modes.values() for m in modes)
    em.cleanup()
