# [Written by Claude] All code in this module was written by Claude (AI).
"""The port mode tracking over a sweep (Microwave3D._track_port_step) on an inhomogeneous port face: it asks the
modal analysis for the number of tracked modes, and evanescent candidates of its solves log no error."""
from loguru import logger

import emerge as em
from emerge._emerge.physics.microwave.bcs.port_bcs import ModalPort

mm = 0.001


def _microstrip(freqs):
    sim = em.Simulation("tracking", loglevel="ERROR", reset_settings=True)
    pcb = em.geo.PCB(0.5, unit=mm, material=em.lib.DIEL_RO4003C, layers=2)
    pcb.new(0, 0, pcb.calc.z0(50), (1, 0)).store("p1").straight(10)
    pcb.compile_paths(merge=True)
    pcb.determine_bounds(leftmargin=0, topmargin=4, rightmargin=0, bottommargin=4)
    pcb.modal_port(pcb.load("p1"), 1, 2.0)
    pcb.generate_pcb()
    pcb.generate_air(2.0)
    sim.commit_geometry()
    sim.mw.set_frequency(list(freqs))
    sim.generate_mesh()
    return sim, sim.mw.bc.oftype(ModalPort)[0]


def test_tracking_asks_the_tracked_number_of_modes(monkeypatch):
    freqs = [5e9, 7.5e9, 10e9, 12.5e9, 15e9]
    sim, port = _microstrip(freqs)
    errors: list[str] = []
    handler = logger.add(lambda m: errors.append(m.record["message"]), level="ERROR")
    asked = []
    original = sim.mw.modal_analysis

    def spy(port_, nmodes, *args, neff2_shifts=None, **kwargs):
        if neff2_shifts is not None:
            asked.append(nmodes)
        return original(port_, nmodes, *args, neff2_shifts=neff2_shifts, **kwargs)

    monkeypatch.setattr(sim.mw, "modal_analysis", spy)
    try:
        for f in freqs:
            sim.mw._compute_modes(f)
    finally:
        logger.remove(handler)
    assert not port._scalable                       # air and substrate: the modes are tracked, not scaled
    assert asked and set(asked) == {len(port._tracks)}, asked
    assert len(port.available_modes) == len(freqs)
    assert not [m for m in errors if "carries" in m], errors
    em.cleanup()
