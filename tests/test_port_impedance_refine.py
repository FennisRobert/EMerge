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
    assert port._zo_ratio[1].direct == [False]
    z_ref = m.Z0
    r_old = port._zo_ratio[1]
    shape = port_impedance._SHAPES[port._zo_faces[0]]
    r = port_impedance._Ratio(r_old.coarse, r_old.spec)
    k0 = r_old.k[0]
    assert r.build(shape, k0, k0, k0, [m.beta], [1.05 * m.Z0_mesh], sim.mw._settings, port)
    assert r.direct == [True]
    assert r(k0)[0][0] == pytest.approx(z_ref, rel=1e-9)


def _coupled_pair(freq=10e9):
    """An edge-coupled microstrip pair (w 0.8, s 0.4 mm on 0.508 mm, er 3.66) in a shielded box, with a terminal line
    from each trace to the ground."""
    from emerge._emerge.coord import Line
    h, w, s, Wb, Ha = 0.508, 0.8, 0.4, 6.0, 3.0
    sim = em.Simulation("cpair")
    sim.settings.mw_port_zo_refine = True
    sub = em.geo.Box(Wb * mm, 20 * mm, h * mm, position=(-Wb / 2 * mm, 0, 0)).set_material(em.Material(er=3.66))
    air = em.geo.Box(Wb * mm, 20 * mm, Ha * mm, position=(-Wb / 2 * mm, 0, h * mm))
    tp = em.geo.XYPlate(w * mm, 20 * mm, position=(-(s / 2 + w) * mm, 0, h * mm))
    tn = em.geo.XYPlate(w * mm, 20 * mm, position=(s / 2 * mm, 0, h * mm))
    sim.commit_geometry()
    sim.mw.set_frequency(freq)
    sim.mw.set_resolution(0.25)
    face = sub.face("-y") + air.face("-y")
    sim.mesher.set_face_size(face, 0.5 * mm)
    sim.generate_mesh()
    port = sim.mw.bc.WavePort(face, 1)
    sim.mw.bc.PEC(tp)
    sim.mw.bc.PEC(tn)
    xp, xn = -(s / 2 + w / 2) * mm, (s / 2 + w / 2) * mm
    port.zo_terminal_lines = [((xp, 0, h * mm), (xp, 0, 0)), ((xn, 0, h * mm), (xn, 0, 0))]
    port.voltage_integration_line = [Line.from_points(np.array([xp, 0, h * mm]), np.array([xp, 0, 0]), 101)]
    return sim, port


def _zc(port, k0):
    """The characteristic impedance matrix of the pair from the converged terminal voltages of its 1 W modes."""
    N = np.array([m.V_terminals for m in port.get_modes(k0)[:2]]).T
    return np.real(N @ N.T) / 2


def test_coupled_pair_terminal_voltages_converge(monkeypatch):
    from emerge._emerge.physics.microwave import port_impedance
    calls = []
    original = port_impedance.refine_port_impedance

    def spy(*args):
        calls.append(args)
        return original(*args)
    monkeypatch.setattr(port_impedance, "refine_port_impedance", spy)
    # coarse face (about 230 triangles): Zodd 47.6, Zeven 69.3 ohm; uniformly refined to 40k triangles 51.5 / 72.2
    sim, port = _coupled_pair()
    k0 = 2 * np.pi * 10e9 / 299792458
    sim.mw.modal_analysis(port, 2, direct=False, TEM=True, freq=10e9)
    zc = _zc(port, k0)
    zodd, zeven = zc[0, 0] - zc[0, 1], zc[0, 0] + zc[0, 1]
    assert zodd == pytest.approx(51.6, rel=0.01) and zeven == pytest.approx(72.3, rel=0.01)
    assert zc[0, 0] == pytest.approx(zc[1, 1], rel=0.003)          # symmetric pair
    # the modes are matched by propagation constant: another order of the same modes gets the same values
    modes = port.available_modes[k0]
    before = {id(m): m.V_terminals.copy() for m in modes[:2]}
    for m in modes[:2]:
        m._zo_refined = False
    modes[0], modes[1] = modes[1], modes[0]
    original(*calls[-1])
    for m in modes[:2]:
        assert np.allclose(m.V_terminals, before[id(m)])


def test_curved_edge_goes_onto_the_circle_of_its_nodes():
    # a curve tag gmsh does not know (or that names another curve) falls back to the circle through the face's nodes
    from emerge._emerge.physics.microwave.port_impedance import _gmsh_projector
    r, n = 1.3e-3, 12
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    nodes = np.vstack([r * np.cos(t) + 1e-3, r * np.sin(t), np.full(n, 5e-3)])
    edge_curve = {(i, (i + 1) % n): 987654 for i in range(n)}
    project = _gmsh_projector(None, edge_curve, nodes, np.array([0, 0, 1.0]))
    mid = (nodes[:, 0] + nodes[:, 1]) / 2
    q = project(mid, 987654)
    assert np.hypot(q[0] - 1e-3, q[1]) == pytest.approx(r, rel=1e-9) and q[2] == pytest.approx(5e-3)


def test_the_other_end_of_a_line_takes_the_converged_face_moved():
    from emerge._emerge.physics.microwave import port_impedance
    port_impedance._SHAPES.clear()
    h, w, f = 0.508, 1.1, 1e9
    sim = em.Simulation("mszo3")
    sim.settings.mw_port_zo_refine = True
    lay = em.geo.PCB(h, unit=mm, material=em.Material(er=3.66), layers=2)
    lay.new(0, 0, w, (1, 0), trace_layer=1).store("p1").straight(10, w).store("p2")
    f1 = lay.modal_port(lay.load("p1"), 1, height=10 * h, width=24 * h)
    f2 = lay.modal_port(lay.load("p2"), 2, height=10 * h, width=24 * h)
    traces = lay.compile_paths(True)
    lay.determine_bounds(leftmargin=0, topmargin=12 * h, rightmargin=0, bottommargin=12 * h)
    lay.generate_pcb(True, merge=True)
    lay.generate_air(10 * h)
    sim.commit_geometry()
    sim.mw.set_frequency(f)
    sim.mw.set_resolution(0.25)
    sim.mesher.set_boundary_size(traces, 0.5 * mm)
    sim.generate_mesh()
    p1 = sim.mw.bc.WavePort(f1, 1)
    p2 = sim.mw.bc.WavePort(f2, 2)
    sim.mw.bc.PEC(traces)
    k0 = 2 * np.pi * f / 299792458
    sim.mw.modal_analysis(p1, 1, direct=False, TEM=True, freq=f)
    sim.mw.modal_analysis(p2, 1, direct=False, TEM=True, freq=f)
    a, b = p1._zo_faces[1], p2._zo_faces[1]
    assert a is not b and b.history == a.history                    # not refined again
    pa, _, _ = a.mesh.arrays()
    pb, _, _ = b.mesh.arrays()
    assert np.allclose(pb - pa, (pb - pa)[:, :1]) and np.linalg.norm((pb - pa)[:, 0]) > 1e-3   # the same mesh, moved
    assert p2.get_modes(k0)[0].Z0 == pytest.approx(p1.get_modes(k0)[0].Z0, rel=2e-3)


# [Written by Claude]
def test_shape_key_sees_a_wider_trace_with_narrower_gaps():
    """A coplanar line: trace 0.8 -> 0.9 mm with the gaps 0.05 mm narrower keeps area, moments and conductor
    length; the conductor ends (points of the geometry) tell the two cross-sections apart, so the converged face of
    one is not taken for the other (tuning of the trace width)."""
    from types import SimpleNamespace
    from emerge._emerge.physics.microwave.port_impedance import _conductor_corners

    def mesh(w):
        xs = [-5.0, -w / 2 - 0.3, -w / 2, w / 2, w / 2 + 0.3, 5.0]     # ground | gap | trace | gap | ground
        pts = sorted(set([-5.0, -4.0, -3.0, -2.0, -1.0, xs[1], xs[2], 0.0, xs[3], xs[4], 1.0, 2.0, 3.0, 4.0, 5.0]))
        nodes = np.array([[x, 0.0, 0.0] for x in pts]).T
        edges = [(i, i + 1) for i in range(len(pts) - 1)
                 if not (xs[1] <= pts[i] < xs[2] or xs[3] <= pts[i] < xs[4])]   # no conductor in the gaps
        return SimpleNamespace(nodes=nodes, edges=np.array(edges).T, etag_to_edge={}), set(range(len(edges)))

    m1, e1 = mesh(0.8)
    m2, e2 = mesh(0.9)
    c = np.zeros(3)
    assert _conductor_corners(m1, e1, c, 1e-3) != _conductor_corners(m2, e2, c, 1e-3)
    assert len(_conductor_corners(m1, e1, c, 1e-3)) == 6          # the free ends; straight runs are no corners


# [Written by Claude]
def test_cached_face_does_not_keep_the_simulation_alive():
    """The converged faces stay in a module cache over simulations; they hold the solver and the port only weakly,
    so the cache does not keep every simulation of a session (its mesh and matrices) in memory."""
    import weakref
    from emerge._emerge.physics.microwave import port_impedance as P
    sim, port, _ = _microstrip(True, "PV")
    faces = [s.face for s in P._SHAPES.values() if s.face.mw is sim.mw]
    assert faces
    for f in faces:
        assert isinstance(f.__dict__["_mw"], weakref.ref) and isinstance(f.__dict__["_port"], weakref.ref)
        assert "mw" not in f.__dict__ and "port" not in f.__dict__
    em.cleanup()
