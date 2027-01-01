# [Written by Claude]
"""A ThinConductor splits the DoFs on its sheet: the tets on one side keep the original DoFs, the tets on
the other side use copies. Every tet on the copied side that touches a split edge must use the copies, the
side must be the same for every sheet triangle, and the system must be assembled with that numbering."""
import numpy as np


def _microstrip():
    import emerge as em

    em.cleanup()
    mm = 0.001
    model = em.Simulation("ThinSplit", loglevel="ERROR")
    pcb = em.geo.PCB(1.6, unit=mm, material=em.Material(er=4.2), trace_material=em.Material(cond=5.8e7))
    pcb.new(0, 0, 3.0, (1, 0)).store("p1").straight(20).store("p2")
    pcb.compile_paths(merge=True)
    pcb.determine_bounds(topmargin=10, bottommargin=10)
    pcb.generate_pcb()
    pcb.generate_air(5)
    pcb.modal_port(pcb["p1"], 1, width_multiplier=5, height=5)
    pcb.modal_port(pcb["p2"], 2, width_multiplier=5, height=5)
    model.commit_geometry()
    model.mw.set_frequency(3e9)
    model.mw.set_resolution(0.3)
    model.generate_mesh()
    return model


def test_thin_conductor_split_sides():
    import emerge as em

    model = _microstrip()
    data = model.mw.run_sweep(False)
    basis = model.mw.basis
    mesh = basis.mesh
    t2f = basis.tet_to_field
    copy_of = basis._dof_mapping
    original_of = {v: k for k, v in copy_of.items()}
    assert len(copy_of) > 0

    # Every copy is used by the (assembly) numbering
    assert np.all(np.isin(list(original_of), t2f))

    # No tet uses a DoF and its copy at the same time
    for itet in range(t2f.shape[1]):
        ids = set(t2f[:, itet].tolist())
        assert not any(original_of.get(i) in ids for i in ids), itet

    # All tets with copies lie on the same side of the (flat) trace sheet, the others on the other side
    z_sheet = mesh.nodes[2, mesh.tris[:, np.array(sorted(basis._split_tris))]].mean()
    uses_copy = np.isin(t2f, list(original_of)).any(axis=0)
    uses_orig = np.isin(t2f, list(copy_of)).any(axis=0)
    zc = mesh.centers[2]
    assert np.all(zc[uses_copy] > z_sheet) or np.all(zc[uses_copy] < z_sheet)
    assert np.all(np.sign(zc[uses_orig] - z_sheet) != np.sign(zc[uses_copy][0] - z_sheet))

    assert np.abs(data.scalar.grid.S(2, 1))[0] > 0.9
    em.cleanup()


# [Written by Claude]
def _parallel_plates(layers: int):
    """A TEM line between two lossy sheets 1 mm apart, with one or two layers of tets in between (issue #120)."""
    import emerge as em

    em.cleanup()
    mm = 0.001
    width, length, gap, side = 12 * mm, 30 * mm, 1 * mm, 5 * mm
    model = em.Simulation("TwoSheets", loglevel="ERROR", save_file=False)
    outer = [em.geo.Box(width, length, side, position=(0, 0, z)) for z in (-side, gap)]
    inner = [em.geo.Box(width, length, gap / layers, position=(0, 0, k * gap / layers)) for k in range(layers)]
    sheets = [em.geo.Plate((0, 0, z), (width, 0, 0), (0, length, 0)) for z in (0, gap)]
    model.mw.set_frequency(5e9)
    model.commit_geometry()
    for box in inner:
        model.mesher.set_domain_size(box, 4 * mm)
    model.generate_mesh()
    metal = em.Material(cond=5.8e5, name="metal")
    for sheet in sheets:
        model.mw.bc.ThinConductor(sheet, metal)
    for face in ("left", "right"):
        model.mw.bc.PMC(em.select(*[box.face(face) for box in inner + outer]))
    for number, face in ((1, "front"), (2, "back")):
        port = model.mw.bc.ModalPort(em.select(*[box.face(face) for box in inner]), number)
        port.align_modes(em.ZAX)
    return model, (0.0, gap), length, gap


def test_two_sheets_one_element_apart():
    """A tet between two sheets is on the copied side of one sheet and on the original side of the other."""
    import emerge as em
    from emerge._emerge.precon_data import PreconData

    for layers in (1, 2):
        model, heights, length, gap = _parallel_plates(layers)
        data = model.mw.run_sweep(nthreads=4)
        basis, mesh = model.mw.basis, model.mw.basis.mesh
        copies = np.array(list(basis._dof_mapping.values()))
        z = mesh.nodes[2]
        touches = [np.isclose(z[mesh.tets], h, atol=1e-9).any(axis=0) for h in heights]
        assert np.any(touches[0] & touches[1]) == (layers == 1)

        # On each sheet, the tets that use copies are all on one side and the tets that use originals on the other
        for h in heights:
            edges = np.flatnonzero(np.isclose(z[mesh.edges], h, atol=1e-9).all(axis=0))
            split_edges = edges[np.isin(edges, list(basis._dof_mapping))]
            assert len(split_edges) > 0
            rows, tets = np.nonzero(np.isin(mesh.tet_to_edge, split_edges))
            is_copy = np.isin(basis.tet_to_field[rows, tets], copies)
            above = mesh.centers[2, tets] > h
            assert np.all(is_copy == above) or np.all(is_copy == ~above), (layers, h)

            tris = np.flatnonzero(np.isclose(z[mesh.tris], h, atol=1e-9).all(axis=0))
            rows, tets = np.nonzero(np.isin(mesh.tet_to_tri, tris))
            is_copy = np.isin(basis.tet_to_field[6 * basis.nedof + rows, tets], copies)
            above = mesh.centers[2, tets] > h
            assert np.all(is_copy == above) or np.all(is_copy == ~above), (layers, h)

        # The cut mesh of the iterative solver: every tet still has four different vertices
        topology = PreconData.from_field(basis)
        for itet in range(mesh.n_tets):
            assert np.unique(topology.edges[:, topology.dof_entity[basis.tet_to_field[:6, itet]]]).size == 4, itet

        # Both plates carry the TEM current on their inner side: α = Rs / (η0 gap)
        S = data.scalar.grid
        loss = 1 - np.abs(S.S(1, 1)[0]) ** 2 - np.abs(S.S(2, 1)[0]) ** 2
        rs = np.sqrt(np.pi * 5e9 * 4e-7 * np.pi / 5.8e5)
        exact = 1 - np.exp(-2 * rs / (376.730313 * gap) * length)
        assert abs(loss / exact - 1) < 0.05, (layers, loss, exact)
        em.cleanup()
