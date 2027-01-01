"""The height of the lumped elements of a PCB, also between layers with thick copper."""
import numpy as np
import pytest

MM = 1e-3
H, T = 1.0, 0.2  # board and copper thickness in mm. The copper is thick to make its effect visible.


def _pi_network(path, r_shunt: float = 100.0, r_series: float = 10.0) -> tuple[str, np.ndarray]:
    """Writes a Touchstone file of a resistive pi-network and returns its name and S-matrix."""
    y = np.array([[1 / r_shunt + 1 / r_series, -1 / r_series], [-1 / r_series, 1 / r_shunt + 1 / r_series]]) * 50
    S = (np.eye(2) - y) @ np.linalg.inv(np.eye(2) + y)
    values = f"{S[0, 0]} 0 {S[1, 0]} 0 {S[0, 1]} 0 {S[1, 1]} 0"
    path.write_text("# GHZ S RI R 50\n" + "\n".join(f"{f} {values}" for f in np.linspace(0.01, 1, 6)) + "\n")
    return str(path), S


def _z_range(obj) -> tuple[float, float]:
    import gmsh

    box = gmsh.model.occ.getBoundingBox(2, obj.tags[0])
    return box[2] / MM, box[5] / MM


def _board(filename: str, layer: int = -1, ground_layer: int = 0, **kwargs):
    import emerge as em

    em.cleanup()
    model = em.Simulation("PCBElements", loglevel="ERROR", save_file=False)
    pcb = em.geo.PCB(H, unit=MM, trace_thickness=T * MM, **kwargs)
    path = pcb.new(0, 0, 1.0, (0, 1), trace_layer=layer).store("p1").straight(1)
    path.lumped_element_from_sp(filename, (1.0, 1.0), ground_layer).straight(1).store("p2")
    return model, pcb


@pytest.mark.parametrize(
    "layer, ground, options, z_series, shunt, gap",
    [
        (1, 0, dict(layers=2), 0, (-1, 0), 1.0),
        (1, 0, dict(layers=2, thick_traces=True), 0, (-1, 0), 1.0),
        (1, 0, dict(layers=2, thick_traces=True, trace_direction=0), 0, (-1, -T / 2), 1 - T / 2),
        # Inner ground: its copper is centered, so it covers the last T / 2 of the elements
        (2, 1, dict(layers=3, thick_traces=True), 0, (-0.5, 0), 0.5 - T / 2),
        # A trace below its ground, and not on the top layer
        (0, 1, dict(layers=3, thick_traces=True), -1, (-1, -0.5), 0.5 - T / 2),
        (1, 0, dict(layers=3), -0.5, (-1, -0.5), 0.5),
    ],
)
def test_lumped_element_heights(tmp_path, layer, ground, options, z_series, shunt, gap):
    import emerge as em

    _, pcb = _board(_pi_network(tmp_path / "pi.s2p")[0], layer, ground, **options)
    series, *shunts = pcb.lumped_elements
    assert _z_range(series) == pytest.approx((z_series, z_series), abs=1e-3)
    for element in shunts:
        assert _z_range(element) == pytest.approx(shunt, abs=1e-3)
        assert element.properties.get(em.LumpedElementAttribute).height == pytest.approx(gap * MM)
    em.cleanup()


def test_pi_network_over_an_inner_ground(tmp_path):
    """At a low frequency a short line with the pi-network has the S-parameters of the file."""
    import emerge as em

    filename, S_file = _pi_network(tmp_path / "pi.s2p")
    model, pcb = _board(filename, -1, 1, layers=3, thick_traces=True, trace_material=em.lib.PEC)
    pcb.compile_paths(merge=True)
    pcb.determine_bounds(2, 2, 2, 2)
    pcb.generate_pcb()
    pcb.generate_air(3)
    pcb.plane(1)
    p1, p2 = pcb.lumped_port("p1", 1, ground_layer=1), pcb.lumped_port("p2", 2, ground_layer=1)
    model.commit_geometry()
    model.mw.set_frequency(0.05e9)
    model.generate_mesh()
    grid = model.mw.run_sweep(nthreads=4).scalar.grid
    S = np.array([[grid.S(i, j)[0] for j in (1, 2)] for i in (1, 2)])
    assert np.abs(S - S_file).max() < 0.02, (S, S_file)
    em.cleanup()
