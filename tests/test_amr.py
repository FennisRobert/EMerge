def _post_in_waveguide():
    import emerge as em

    em.cleanup()
    model = em.Simulation("AMR", loglevel="INFO")
    a, b, L = 0.02286, 0.01016, 0.04
    box = em.geo.Box(a, L, b)
    post = em.geo.Cylinder(0.002, b, em.ZAX.construct_cs((a / 3, L / 2, 0)))
    wg = em.geo.subtract(box, post)
    model.commit_geometry()
    model.mw.set_frequency_range(9e9, 11e9, 3)
    model.mw.set_resolution(0.2)
    model.generate_mesh()
    p1 = model.mw.bc.ModalPort(wg.face("front", tool=box), 1)
    p2 = model.mw.bc.ModalPort(wg.face("back", tool=box), 2)
    p1.align_modes(em.ZAX)
    p2.align_modes(em.ZAX)
    return model


def test_amr_local_refinement():
    """Three local refinement passes: the mesh grows, stays valid and the S-parameters settle."""
    import emerge as em
    import numpy as np

    model = _post_in_waveguide()
    n0 = model.mesh.n_tets
    model.adaptive_mesh_refinement(max_steps=3, frequency=10e9, convergence=1e-9)
    n1 = model.mesh.n_tets
    assert n1 > 1.3 * n0, (n0, n1)
    model.mesh.diagnose()

    data = model.mw.run_sweep(False)
    S21 = np.abs(data.scalar.grid.S(2, 1))
    assert np.all(S21 > 0.05) and np.all(S21 < 1.0 + 1e-6)
    em.cleanup()


def test_amr_thin_conductor():
    """AMR on a finite conductivity (ThinConductor) trace: the refined basis needs its DoF split too."""
    import emerge as em
    import numpy as np

    em.cleanup()
    mm = 0.001
    model = em.Simulation("AMRThin", loglevel="ERROR")
    pcb = em.geo.PCB(1.6, unit=mm, material=em.Material(er=4.2), trace_material=em.Material(cond=5.8e7))
    pcb.new(0, 0, 3.0, (1, 0)).store("p1").straight(20).store("p2")
    pcb.compile_paths(merge=True)
    pcb.determine_bounds(topmargin=10, bottommargin=10)
    pcb.generate_pcb()
    pcb.generate_air(5)
    pcb.modal_port(pcb["p1"], 1, width_multiplier=5, height=5)
    pcb.modal_port(pcb["p2"], 2, width_multiplier=5, height=5)
    model.commit_geometry()
    model.mw.set_frequency_range(2e9, 3e9, 2)
    model.mw.set_resolution(0.3)
    model.generate_mesh()

    n0 = model.mesh.n_tets
    model.adaptive_mesh_refinement(max_steps=2, frequency=3e9, convergence=1e-9)
    from emerge._emerge.physics.microwave.bcs import ThinConductor
    assert len(model.mw.bc.oftype(ThinConductor)) > 0
    assert model.mesh.n_tets > n0

    S21 = np.abs(model.mw.run_sweep(False).scalar.grid.S(2, 1))
    assert np.all(S21 > 0.9) and np.all(S21 < 1.0 + 1e-6)
    em.cleanup()


def test_amr_periodic():
    """AMR on a periodic unit cell: paired faces are refined identically and power is conserved."""
    import emerge as em
    import numpy as np
    from emerge._emerge.aura.emerge_tools import periodic_report

    mm = 1e-3
    em.cleanup()
    model = em.Simulation("AMRPeriodic", loglevel="ERROR")
    cell = em.RectCell(10 * mm, 10 * mm)
    model.set_periodic_cell(cell)
    cell.volume(0, 30 * mm)
    em.geo.Sphere(3 * mm, position=(0, 0, 15 * mm)).set_material(em.Material(6))
    top, bot = cell.port_face(30 * mm), cell.port_face(0)
    cell.set_scanangle(30, 20)
    model.commit_geometry()
    model.mw.set_frequency(10e9)
    model.mw.set_resolution(0.2)
    model.generate_mesh()
    model.mw.bc.floquet_port(top, 1)
    model.mw.bc.floquet_port(bot, 2)

    periodic = [(bc.face1.tags, bc.face2.tags, np.asarray(bc.dv)) for bc in model.mesher._get_periodic_bcs()]
    tris_before = [r["n_tris"][0] for r in periodic_report(model.mesh, periodic)]
    n0 = model.mesh.n_tets
    model.adaptive_mesh_refinement(max_steps=3, frequency=10e9, convergence=1e-9)
    assert model.mesh.n_tets > 1.3 * n0

    reports = periodic_report(model.mesh, periodic)
    assert sum(r["n_tris"][0] for r in reports) > sum(tris_before), "periodic faces were not refined"
    for r in reports:
        assert r["n_tris"][0] == r["n_tris"][1]
        assert r["unmatched"] == 0
        assert r["order_preserving"]

    model.mw.run_sweep()
    powers = model.mw._check_port_powers()
    assert abs(abs(powers[1]) - 1.0) < 1e-4
    assert abs(abs(powers[2]) - 1.0) < 1e-4
    em.cleanup()


# [Written by Claude]
def test_aura_reflex_edge_on_sphere():
    """A surface triangulation over the reflex diagonal of four sphere points leaves an air wedge tet on the
    concave side. Its edge midpoint cannot be projected onto the sphere without inverting the wedge, which left
    the new node on the chord (a dent). AURA moves the wedge to the other region first, so no node of the
    refined sphere surface lies off the sphere."""
    import numpy as np
    from emerge._emerge.aura import refine
    from emerge._emerge.aura.brep import SURF_SPHERE, BrepSnapshot

    s, t = 0.3, 0.5
    c, d = np.sqrt(1 - s * s), np.sqrt(1 - t * t)
    nodes = np.array([[s, 0, c], [-s, 0, c], [0, t, d], [0, -t, d], [0, 0, 0.3], [0, 0, 3.0]])
    # wedge (0, 1, 2, 3) in the air (region 1), the sphere surface over the reflex diagonal (2, 3)
    tets = np.array([[0, 1, 2, 3], [0, 2, 3, 4], [1, 2, 3, 4], [0, 1, 2, 5], [0, 1, 3, 5]])
    region = np.array([1, 2, 2, 1, 1], dtype=np.int32)
    face_tris = np.array([[0, 2, 3], [1, 2, 3]])
    face_tags = np.array([7, 7], dtype=np.int32)
    brep = BrepSnapshot.empty()
    brep.surf_tags = np.array([7], dtype=np.int32)
    brep.surf_kind = np.array([SURF_SPHERE], dtype=np.int32)
    brep.surf_params = np.array([[0, 0, 0, 1, 0, 0, 0]], dtype=np.float64)
    error = np.array([1.0, 0.1, 0.1, 0.0, 0.0])
    res = refine(nodes, tets, error, tet_region=region, face_tris=face_tris, face_tri_tags=face_tags, brep=brep,
                 growth=0.5, improve_sweeps=0)
    assert res.stats["n_wedge_flips"] == 1
    assert res.stats["n_projection_reduced"] == 0 and res.stats["n_projection_rejected"] == 0
    on = np.unique(np.asarray(res.face_tris)[np.asarray(res.face_tri_tags) == 7])
    r = np.linalg.norm(np.asarray(res.nodes)[on], axis=1)
    assert np.allclose(r, 1.0, atol=1e-12), r


# [Written by Claude]
def test_error_indicator_residuals():
    """The residuals of the error indicator vanish with the mesh size, on the ports, the second order ABC and a
    lumped port sheet. A wrong scale or sign of any term leaves a residual as large as the excitation."""
    import emerge as em
    import numpy as np
    from emerge._emerge.physics.microwave.adaptive_mesh import FaceResidualData, compute_residual_terms

    def waveguide(port):
        def build(model):
            box = em.geo.Box(0.02286, 0.02, 0.01016)
            model.commit_geometry()
            return lambda: [getattr(model.mw.bc, port)(box.face(s), i + 1) for i, s in enumerate(("front", "back"))]
        return build

    def dipole(model):
        w = 0.02
        box = em.geo.Box(2 * w, 2 * w, 2 * w, position=(-w, -w, -w))
        plate = em.geo.Plate(np.array([-0.002, 0, -0.003]), np.array([0.004, 0, 0]), np.array([0, 0, 0.006]))
        model.commit_geometry()

        def assign():
            model.mw.bc.LumpedPort(plate, 1, width=0.004, height=0.006, direction=em.ZAX, Z0=50)
            model.mw.bc.AbsorbingBoundary(box.boundary())
        return assign

    def residuals(build, resolution):
        em.cleanup()
        model = em.Simulation("Residuals", loglevel="ERROR")
        assign = build(model)
        model.mw.set_resolution(resolution)
        model.mw.set_frequency_range(9e9, 10e9, 2)
        model.generate_mesh()
        assign()
        data, faces = model.mw._run_adaptive_mesh(1, 10e9)
        field = data.field[-1]
        norms = np.sqrt(compute_residual_terms(field, faces, 1)[0].sum(axis=1))
        # The same without the excitation: the size of the port term
        faces._sources = []
        no_source = np.sqrt(compute_residual_terms(field, faces, 1)[0].sum(axis=1))
        return norms, no_source, faces

    for port in ("RectangularWaveguide", "ModalPort", "WavePort"):
        coarse, _, _ = residuals(waveguide(port), 0.4)
        fine, no_source, _ = residuals(waveguide(port), 0.1)
        assert np.all(fine < 0.4 * coarse), (port, coarse, fine)
        assert fine[3] < 0.03 * no_source[3], (port, fine, no_source)

    coarse, _, _ = residuals(dipole, 0.4)
    fine, no_source, faces = residuals(dipole, 0.2)
    assert np.any(faces.kind == FaceResidualData.FACE_SHEET)
    assert np.all(fine < 0.85 * coarse), (coarse, fine)
    assert fine[2] < 0.7 * no_source[2], (fine, no_source)
    em.cleanup()


# [Written by Claude]
def test_error_indicator_excitations_and_threads():
    """The indicator of all excitations is the sum of the separate ones, and does not depend on the thread count."""
    import emerge as em
    import emr
    import numpy as np
    from emerge._emerge.physics.microwave.adaptive_mesh import compute_error_estimate, compute_residual_terms

    em.cleanup()
    model = em.Simulation("Excitations", loglevel="ERROR")
    box = em.geo.Box(0.02286, 0.03, 0.01016)
    model.commit_geometry()
    model.mw.set_resolution(0.2)
    model.mw.set_frequency_range(9e9, 10e9, 2)
    model.generate_mesh()
    model.mw.bc.WavePort(box.face("front"), 1)
    model.mw.bc.ModalPort(box.face("back"), 2)
    data, faces = model.mw._run_adaptive_mesh(1, 10e9)
    field = data.field[-1]
    threads = emr.pool.get_num_threads()
    try:
        results = []
        for n in (1, 3):
            emr.pool.set_num_threads(n)
            results.append(compute_error_estimate(field, faces)[0])
        np.testing.assert_array_equal(*results)
    finally:
        emr.pool.set_num_threads(threads)
    separate = [compute_residual_terms(field, faces, i)[0] for i in (1, 2)]
    together, _ = compute_residual_terms(field, faces, 1, 2)
    np.testing.assert_allclose(together, separate[0] + separate[1], rtol=1e-12)
    np.testing.assert_allclose(results[0] ** 2, together.sum(axis=0), rtol=1e-12)

    field._fields[2] = field._fields[2] * np.nan
    try:
        compute_error_estimate(field, faces)
    except ValueError as e:
        assert "Non-finite" in str(e)
    else:
        raise AssertionError("A NaN solution must raise an error")
    em.cleanup()
