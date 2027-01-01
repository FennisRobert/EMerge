# [Written by Claude] All code in this module was written by Claude (AI).
import numpy as np
import pytest
from scipy.optimize import brentq

import emerge as em
from emerge._emerge.physics.microwave.bcs.port_bcs import ModalPort

""" Port modes that are followed over frequency by solving (port faces of several materials): the modes of the port
are found at every frequency of a coarse sweep, also far below the other frequencies and close to cutoff."""

mm = 0.001
C0 = 299792458


def _dB(S):
    return 20 * np.log10(np.abs(S))


def _sweep(W, H, L, h, er, strip, kind, number_of_modes, freqs):
    # A PEC box W x H with a lossless dielectric of height h at the bottom and a strip on it (if any), L long, with a
    # port at both ends. Returns S and β²/k0² of the first port mode at every frequency.
    em.cleanup()
    sim = em.Simulation("mode_tracking", reset_settings=True)
    sub = em.geo.Box(W, L, h, position=(-W / 2, 0, 0)).set_material(em.Material(er=er, name="substrate"))
    air = em.geo.Box(W, L, H - h, position=(-W / 2, 0, h))
    if strip:
        em.geo.XYPlate(strip, L, position=(-strip / 2, 0, h)).set_material(em.lib.PEC)
    sim.commit_geometry()
    sim.mw.set_frequency(max(freqs))
    sim.generate_mesh()
    port = getattr(sim.mw.bc, kind)
    p1 = port(sub.face("-y") + air.face("-y"), 1, number_of_modes=number_of_modes)
    port(sub.face("+y") + air.face("+y"), 2, number_of_modes=number_of_modes)
    sim.mw.set_frequency([float(f) for f in freqs])
    Sp = sim.mw.run_sweep().scalar.grid.Sp
    k0s = [2 * np.pi * f / C0 for f in freqs]
    neff2 = np.array([complex(p1.get_beta(k0) / k0) ** 2 for k0 in k0s]).real
    em.cleanup()
    return Sp, neff2


@pytest.mark.parametrize("kind, modes, freqs", [
    ("ModalPort", 1, np.linspace(0.1e9, 10e9, 5)),
    ("WavePort", 2, np.linspace(0.001e9, 6e9, 9)),
])
def test_the_mode_of_a_line_is_followed_to_the_lowest_frequency(kind, modes, freqs):
    # Microstrip on 1.6 mm FR4. At the lowest frequency the β² predicted from the higher ones is negative, as for a
    # mode below cutoff. The port had the mode of the next frequency there (S21 = -2.5 dB) or a mode of the box.
    Sp, neff2 = _sweep(25 * mm, 12 * mm, 20 * mm, 1.6 * mm, 4.4, 3 * mm, kind, modes, freqs)
    # The effective permittivity of the line rises with frequency from its static value.
    assert np.all(np.diff(neff2) > 0) and 3.2 < neff2[0] < 3.3, neff2
    assert np.all(_dB(Sp[:, modes, 0]) > -0.5), _dB(Sp[:, modes, 0])
    assert np.all(_dB(Sp[:, 0, 0]) < -25), _dB(Sp[:, 0, 0])


def _lsm_neff2(f, A, B, h, er):
    # The LSM mode of a guide A x B with a dielectric of height h on its broad wall: the largest β²/k0² that solves
    # ky1/εr tan(ky1 h) + ky2 tan(ky2 (B - h)) = 0.
    k0 = 2 * np.pi * f / C0

    def resonance(neff2):
        kt2 = neff2 * k0**2 + (np.pi / A) ** 2
        ky1, ky2 = np.sqrt(er * k0**2 - kt2 + 0j), np.sqrt(k0**2 - kt2 + 0j)
        return (ky1 / er * np.tan(ky1 * h) + ky2 * np.tan(ky2 * (B - h))).real

    x = np.linspace(er, 0, 1001)
    i = next(i for i in range(1000) if resonance(x[i]) * resonance(x[i + 1]) < 0)
    return brentq(resonance, x[i + 1], x[i])


def test_a_mode_close_to_cutoff_is_solved():
    # WR-90 with 3 mm of dielectric on the broad wall. At 6 GHz the mode propagates, but the β² predicted from the
    # higher frequencies is negative. The port had the mode of 9 GHz there: β²/k0² = 0.895 instead of 0.133.
    A, B, h, er = 22.86 * mm, 10.16 * mm, 3 * mm, 3.66
    freqs = [6e9, 9e9, 12e9]
    Sp, neff2 = _sweep(A, B, 10 * mm, h, er, 0, "ModalPort", 1, freqs)
    assert neff2 == pytest.approx([_lsm_neff2(f, A, B, h, er) for f in freqs], abs=2e-3)
    assert _dB(Sp[0, 0, 0]) < -18, _dB(Sp[0])


def test_the_prediction_skips_a_repeated_frequency():
    # A sweep starts at its mean, which may be its middle frequency up to rounding. The slope between the two is noise.
    port = object.__new__(ModalPort)
    port._ermur = 4.0
    port._tracks = [{100.0: (3.0e4, None), np.nextafter(100.0, 200.0): (3.0e4 + 1e-5, None), 200.0: (1.2e5, None)}]
    assert port._predict_beta2(50.0) == pytest.approx([3.0e4 - 3.0 * 7500])
