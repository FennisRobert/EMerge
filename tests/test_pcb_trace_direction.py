"""The extrusion direction of thick PCB copper (issue #111)."""
import numpy as np
import pytest

MM = 1e-3
H, T = 0.6, 0.035  # board and copper thickness in mm


def _z_range(obj) -> tuple[float, float]:
    """The z-range of a geometry object in mm."""
    import gmsh

    dim = obj.dimtags[0][0]
    boxes = [gmsh.model.occ.getBoundingBox(dim, tag) for tag in obj.tags]
    return min(b[2] for b in boxes) / MM, max(b[5] for b in boxes) / MM


def _pcb(layers: int, **kwargs):
    import emerge as em

    em.cleanup()
    model = em.Simulation("TraceDirection", loglevel="ERROR", save_file=False)
    pcb = em.geo.PCB(H, unit=MM, layers=layers, trace_thickness=T * MM, thick_traces=True, **kwargs)
    pcb.set_bounds(-2, 0, 2, 5)
    return model, pcb


@pytest.mark.parametrize(
    "direction, expected",
    [(None, (-1, 0, 0, 1)), ((1, -1, 0, 1), (1, -1, 0, 1)), (1, (1, 1, 1, 1)), (np.array([0, 1, -1, 0]), (0, 1, -1, 0))],
)
def test_trace_direction(direction, expected):
    import emerge as em

    _, pcb = _pcb(4, trace_direction=direction)
    for layer, d in enumerate(expected):
        low = pcb.z(layer) + {1: 0, 0: -T / 2, -1: -T}[d]
        assert _z_range(pcb.plane(layer)) == pytest.approx((low, low + T), abs=1e-3)
    # Traces follow the same rule, also with a negative layer index
    pcb.new(0, 0, 0.5, (0, 1), trace_layer=-1).straight(5)
    low = {1: 0, 0: -T / 2, -1: -T}[expected[-1]]
    assert _z_range(pcb.compile_paths(merge=True)) == pytest.approx((low, low + T), abs=1e-3)
    em.cleanup()


@pytest.mark.parametrize("direction", [(1, 1, 1), (0, 2), 0.5, (-1, 0.5)])
def test_trace_direction_is_checked(direction):
    import emerge as em

    with pytest.raises(ValueError, match="trace_direction"):
        _pcb(2, trace_direction=direction)
    em.cleanup()


@pytest.mark.parametrize("direction, gap", [(None, H), (0, H - T), ((1, -1), H - 2 * T)])
def test_lumped_port_spans_the_gap(direction, gap):
    """A lumped port ends at the copper faces, and at the layer height if the ground has no copper."""
    import emerge as em

    _, pcb = _pcb(2, trace_direction=direction)
    pcb.new(0, 0, 0.5, (0, 1)).store("p1").straight(5)
    pcb.compile_paths(merge=True)
    z = _z_range(pcb.lumped_port("p1", 1))
    assert z[0] == pytest.approx(-H, abs=1e-3)
    pcb.plane(0)
    for port in (pcb.lumped_port("p1", 1), pcb.lumped_port_pts((-0.2, 0), (0.2, 0), 1, 1)):
        z = _z_range(port)
        assert z[1] - z[0] == pytest.approx(gap, abs=1e-3)
    em.cleanup()
