# [Written by Claude] All code in this module was written by Claude (AI).
import numpy as np

import emerge as em

""" run_sweep post-processes each frequency group as soon as it is solved and releases its right hand sides
and material tensors; settings.mw_sweep_fields = False also drops the field solutions."""

mm = 0.001
A, B, L = 22.86 * mm, 10.16 * mm, 40 * mm      # WR-90


def _sweep(groups: int, fields: bool = True, distributed: bool = False):
    # A lossy filling: the port modes are solved again at every frequency, and the ModalPort powers are
    # normalized from the modes, so this is the case where the post-processing order could matter.
    er, sigma = 2.1, 0.02
    fc = 299792458 / (2 * A * np.sqrt(er))
    em.cleanup()
    sim = em.Simulation("sweep_memory", reset_settings=True)
    box = em.geo.Box(A, B, L).set_material(em.Material(er=er, cond=sigma, name="lossy"))
    sim.commit_geometry()
    sim.mw.set_frequency(1.5 * fc)
    sim.generate_mesh()
    sim.mw.bc.ModalPort(box.face("-z"), 1, modetype="TE")
    sim.mw.bc.ModalPort(box.face("+z"), 2, modetype="TE")
    sim.mw.set_frequency(list(np.array([0.9, 1.2, 1.5, 1.8]) * fc))
    sim.settings.mw_sweep_fields = fields
    released = []
    post = sim.mw._post_process_group

    def spy(post_process, jobs, material_set):
        post(post_process, jobs, material_set)
        released.append((len(material_set), [j.b_vectors is None for j in jobs]))

    sim.mw._post_process_group = spy
    if distributed:
        data = sim.mw.run_sweep_distributed(n_workers=2, frequency_groups=groups)
    else:
        data = sim.mw.run_sweep(frequency_groups=groups)
    Sp = np.array(data.scalar.grid.Sp)
    n_fields = [len(fd._fields) for fd in data.field]
    sim.settings.mw_sweep_fields = True      # all simulations of a process share the settings
    em.cleanup()
    return Sp, n_fields, released


def test_grouped_post_processing_gives_the_same_s_parameters():
    S_all, n_all, rel_all = _sweep(-1)
    S_one, n_one, rel_one = _sweep(1)
    assert np.abs(S_one - S_all).max() < 1e-12
    assert n_all == n_one == [2, 2, 2, 2]
    # every group is released right after its post-processing: no material tensors are left over
    assert rel_all == [(0, [True] * 4)]
    assert rel_one == [(0, [True])] * 4


def test_distributed_sweep_is_post_processed_per_group():
    S_all, _, _ = _sweep(-1)
    S_par, n_par, rel = _sweep(2, distributed=True)
    assert np.abs(S_par - S_all).max() < 1e-12
    assert n_par == [2, 2, 2, 2] and rel == [(0, [True, True])] * 2


def test_sweep_without_fields_keeps_the_s_parameters():
    S_all, _, _ = _sweep(1)
    S_nof, n_nof, _ = _sweep(1, fields=False)
    assert np.array_equal(S_nof, S_all)
    assert n_nof == [0, 0, 0, 0]
