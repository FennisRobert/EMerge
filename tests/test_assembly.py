# [Written by Claude] All code in this module was written by Claude (AI).
"""The volume assembly on the fixed sparsity pattern: same matrices as a plain COO assembly, for every material, number
of threads and order of frequencies."""
import numpy as np
import pytest

import emerge as em
from emerge._emerge.physics.microwave.assembly import assembler as assembler_module
from emerge._emerge.physics.microwave.assembly.emr_microwave import (
    add_volume_matrices, tet_mass_stiffness_matrices_subdom,
)
from emr import pool
from emr.volume_assembly import clique_pattern

mm = 0.001
NONE = np.zeros(0, dtype=np.int64)


class _Assembled(Exception):
    pass


def _model(epsilon=3.0, complete: bool = False, **kwargs):
    """A waveguide into a box with a curved dielectric ball, a copper rod, an absorbing boundary and a lossy wall."""
    em.cleanup()
    sim = em.Simulation("assembly", loglevel="ERROR")
    guide = em.geo.Box(20 * mm, 10 * mm, 10 * mm, position=(-10 * mm, -5 * mm, -10 * mm))
    air = em.geo.Box(30 * mm, 30 * mm, 20 * mm, position=(-15 * mm, -15 * mm, 0))
    em.geo.Sphere(5 * mm, (0, 0, 10 * mm)).set_material(em.Material(er=epsilon, tand=0.01))
    em.geo.Cylinder(2 * mm, 8 * mm, cs=em.GCS.displace(10 * mm, 0, 6 * mm)).set_material(em.lib.COPPER)
    sim.commit_geometry()
    sim.mw.set_frequency_range(10e9, 12e9, 3)
    sim.mw.set_resolution(0.5)
    if complete:
        sim.mw.set_basis_space(2, complete=True)
    sim.generate_mesh()
    sim.mw.bc.WavePort(guide.face("-z"), 1)
    sim.mw.bc.AbsorbingBoundary(air.face("+z"), order=2)
    sim.mw.bc.SurfaceImpedance(guide.face("+y"), material=em.Material(cond=1e6))
    return sim


def _jobs(sim, monkeypatch) -> list:
    """The assembled jobs of a frequency sweep, without solving them."""
    jobs = []

    def stop(assembled, *args, **kwargs):
        jobs.extend(assembled)
        raise _Assembled

    monkeypatch.setattr(sim.mw, "_dispatch_jobs", stop)
    with pytest.raises(_Assembled):
        sim.mw.run_sweep(frequency_groups=len(sim.mw.frequencies))
    return jobs


def _reference(field, er, ur, tets):
    """The volume matrices from COO entries and numerical integration per element."""
    E, B, mapping = tet_mass_stiffness_matrices_subdom(field, er, ur, tets, NONE)
    return mapping.scatter(E), mapping.scatter(B), mapping.indptr, mapping.indices


def _assemble(field, er, ur, tets):
    indptr, indices = clique_pattern(field.n_field, field.tet_to_field, tets, NONE, np.zeros(1, dtype=np.int64))
    E, B = np.zeros(indices.size, dtype=complex), np.zeros(indices.size, dtype=complex)
    add_volume_matrices(field, er, ur, tets, indptr, indices, E, B)
    return E, B, indptr, indices


def _materials(kind: str, n: int):
    rng = np.random.default_rng(0)
    unit = np.eye(3)[:, :, None]
    if kind == "real":
        return unit * (1 + rng.random(n)) + 0j, unit * np.ones(n) + 0j
    if kind == "lossy":
        return unit * (1 + rng.random(n) - 0.1j), unit * (1 - 0.2j * rng.random(n))
    er = rng.normal(size=(3, 3, n)) + 1j * rng.normal(size=(3, 3, n)) + 9 * unit
    ur = 0.3 * (rng.normal(size=(3, 3, n)) + 1j * rng.normal(size=(3, 3, n))) + 5 * unit
    if kind == "symmetric":
        er, ur = er + er.transpose(1, 0, 2), ur + ur.transpose(1, 0, 2)
    return er, ur


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    pool.set_num_threads(None)
    em.cleanup()


@pytest.mark.parametrize("complete", [False, True])
def test_volume_matrices_match_coo_assembly(complete, monkeypatch):
    sim = _model(complete=complete)
    _jobs(sim, monkeypatch)
    field, n = sim.mw.basis, sim.mesh.n_tets
    assert field.curved.tets.size > 0
    # Without a random part of the tets, as conductors
    tets = np.flatnonzero(np.random.default_rng(1).random(n) > 0.1)
    # Tets with a negative orientation
    sim.mesh.tets[:2, ::7] = sim.mesh.tets[1::-1, ::7]
    for kind in ("real", "lossy", "symmetric", "general"):
        er, ur = _materials(kind, n)
        E, B, indptr, indices = _assemble(field, er, ur, tets)
        E0, B0, indptr0, indices0 = _reference(field, er, ur, tets)
        assert np.array_equal(indptr, indptr0) and np.array_equal(indices, indices0)
        assert np.linalg.norm(E - E0) < 1e-10 * np.linalg.norm(E0)
        assert np.linalg.norm(B - B0) < 1e-10 * np.linalg.norm(B0)


def test_result_does_not_depend_on_threads(monkeypatch):
    results = []
    sim = _model()
    for threads in (1, 3, 8):
        pool.set_num_threads(threads)
        sim.mw.assembler._system = None
        with monkeypatch.context() as patch:
            results.append(_jobs(sim, patch))
    for jobs in results[1:]:
        for job, first in zip(jobs, results[0]):
            assert np.array_equal(job.A.data, first.A.data)
            assert np.array_equal(job.A.indices, first.A.indices)
            assert np.array_equal(job.b_vectors, first.b_vectors)


@pytest.mark.parametrize("dispersive", [False, True])
def test_sweep_matches_single_frequencies(dispersive, monkeypatch):
    # The copper rod has a frequency dependent loss term, but is not part of the volume matrices
    epsilon = em.FreqDependent(scalar=lambda f: 3 + f / 1e10) if dispersive else 3.0
    sim = _model(epsilon)
    calls = []
    original = assembler_module.SystemPattern.volume_matrices

    def count(self, *args, **kwargs):
        before = {name: id(value[1]) for name, value in self._volume.items()}
        result = original(self, *args, **kwargs)
        calls.append([name for name, value in self._volume.items() if id(value[1]) != before.get(name)])
        return result

    monkeypatch.setattr(assembler_module.SystemPattern, "volume_matrices", count)
    jobs = _jobs(sim, monkeypatch)
    assert sorted(calls[0]) == ["B", "E"]
    assert calls[1:] == ([["B"], ["B"]] if dispersive else [[], []])

    # Every frequency on its own, in another order and without any cache
    for index in (2, 0, 1):
        sim.mw.assembler._system = None
        assembly = sim.mw.assembler.assemble_freq_matrix(
            sim.mw.basis, sim.mw.mat_assy, sim.mw.bc.boundary_conditions, sim.mw.frequencies[index], cache_matrices=False
        )[0]
        assert np.array_equal(assembly.A.indptr, jobs[index].A.indptr)
        assert np.array_equal(assembly.A.indices, jobs[index].A.indices)
        assert np.array_equal(assembly.solve_ids, jobs[index].solve_ids)
        assert abs(assembly.A.data - jobs[index].A.data).max() < 1e-12 * abs(assembly.A.data).max()


def test_pattern_is_shared_and_protected(monkeypatch):
    # A matrix that a solver changes in place must not change the matrices of the other frequencies
    jobs = _jobs(_model(), monkeypatch)
    first, second = jobs[0].A, jobs[1].A
    assert first.indices is second.indices or np.shares_memory(first.indices, second.indices)
    indices, data = second.indices.copy(), second.data.copy()
    # There are entries with the value zero and they stay in the matrix
    first.data[::5] = 0
    with pytest.raises(ValueError):
        first.eliminate_zeros()
    with pytest.raises(ValueError):
        first.indices[0] = 1
    first.sort_indices()
    first.sum_duplicates()
    assert np.array_equal(second.indices, indices) and np.array_equal(second.data, data)
    # Sorted and unique rows in every column
    steps = np.diff(indices)
    steps[second.indptr[1:-1] - 1] = 1
    assert steps.min() > 0


def test_wrong_pattern_is_an_error(monkeypatch):
    sim = _model()
    _jobs(sim, monkeypatch)
    field, n = sim.mw.basis, sim.mesh.n_tets
    er, ur = _materials("real", n)
    tets = np.arange(n)
    # The pattern misses the couplings of one tet
    indptr, indices = clique_pattern(field.n_field, field.tet_to_field, tets[1:], NONE, np.zeros(1, dtype=np.int64))
    data = np.zeros(indices.size, dtype=complex)
    with pytest.raises(ValueError, match="sparsity pattern"):
        add_volume_matrices(field, er, ur, tets, indptr, indices, data, None)
    with pytest.raises(ValueError, match="twice"):
        add_volume_matrices(field, er, ur, np.array([1, 1]), indptr, indices, data, None)
    with pytest.raises(ValueError, match="do not match"):
        add_volume_matrices(field, er, ur, tets[1:], indptr, indices, data[1:], None)
    with pytest.raises(ValueError, match="out of range"):
        add_volume_matrices(field, er, ur, np.array([n]), indptr, indices, data, None)


def test_changed_material_is_assembled_again(monkeypatch):
    sim = _model()
    _jobs(sim, monkeypatch)
    system, n = sim.mw.assembler._system, sim.mesh.n_tets
    er, ur = _materials("real", n)
    E, B = system.volume_matrices(er, ur, True)
    assert all(a is b for a, b in zip(system.volume_matrices(er, ur, True), (E, B)))
    # One value of one assembled tet, changed in place
    er[1, 1, system.tets[5]] += 1e-9
    E2, B2 = system.volume_matrices(er, ur, True)
    assert E2 is E and B2 is not B and not np.array_equal(B2, B)
    # Tets that are not assembled do not matter
    removed = np.setdiff1d(np.arange(n), system.tets)
    assert removed.size > 0
    er[0, 0, removed] = 77
    assert system.volume_matrices(er, ur, True)[1] is B2
    ur[0, 1, system.tets[0]] = 0.1
    assert system.volume_matrices(er, ur, True)[0] is not E
