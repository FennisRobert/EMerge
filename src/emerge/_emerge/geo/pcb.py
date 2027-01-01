# EMerge is an open source Python based FEM EM simulation module.
# Copyright (C) 2025  Robert Fennis.

# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 2
# of the License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program; if not, see
# <https://www.gnu.org/licenses/>.

# Last Cleanup: 2025-01-01
from __future__ import annotations
from .._global import _GlobalHandler, _BaseManager
from ..cs import CoordinateSystem, GCS, Anchor, argparse_xyz, _parse_vector
from ..geometry import GeoPolygon, GeoVolume, GeoSurface
from emsutil import Material, AIR, PEC
from .shapes import Box, Plate, Cylinder, Alignment, Point
from .polybased import XYPolygon
from .operations import change_coordinate_system, unite, remove
from .pcb_tools.macro import parse_macro
from .pcb_tools.calculator import PCBCalculator
import numpy as np
from loguru import logger
from typing import Literal, Callable, Iterable, overload, Generator
from dataclasses import dataclass
from emsutil import Saveable
from ..attributes import FiniteThickness, WavePortAttribute, LumpedPortAttribute, LumpedElementAttribute
import math
import gmsh

############################################################
#                        EXCEPTIONS                        #
############################################################


class RouteException(Exception):
    pass


class PCBBoundsError(ValueError):
    """Raised when an operation needs the PCB board outline/bounds before they are defined."""
    pass


############################################################
#                         CONSTANTS                        #
############################################################

SIZE_NAMES = Literal[
    "0402", "0603", "1005", "1608", "2012", "3216", "3225", "4532", "5025", "6332"
]

def _str_to_size(code: str) -> tuple[float, float]:
    return (float(code[:2]) * 0.05, float(code[2:]) * 0.1)

_SMD_SIZE_DICT = {
    x: (float(x[:2]) * 0.05, float(x[2:]) * 0.1)
    for x in [
        "0402",
        "0603",
        "0805",
        "1005",
        "1608",
        "1210",
        "2012",
        "3216",
        "3225",
        "4532",
        "5025",
        "6332",
    ]
}


class _PCBManager(_BaseManager):
    """This manager class ensures that unique names are provided to instances of PCB objects."""

    def __init__(self):
        self.names: set[str] = set()
        self.unit: float = 1.0
        self.cs: CoordinateSystem = GCS
        self.pcb: "PCB | None" = None

    def clear(self) -> None:
        self.names = set()

    def reset(self) -> None:
        self.names: set[str] = set()
        self.unit: float = 1.0
        self.cs: CoordinateSystem = GCS
        self.pcb: "PCB | None" = None

    def __call__(self, name: str | None, classname: str | None = None) -> str:
        if name is None:
            return self(classname)

        if name not in self.names:
            self.names.add(name)
            return name
        for i in range(1_000_000):
            newname = f"{name}_{i}"
            if newname not in self.names:
                self.names.add(newname)
                return newname


############################################################
#                         FUNCTIONS                        #
############################################################


def approx(a: float, b: float) -> bool:
    """Tests if a and b are approximately equal/close (10e-8 margin)

    Args:
        a (float): num 1
        b (float): num 2

    Returns:
        bool: if they are equal
    """
    return abs(a - b) < 1e-12


def normalize(vector: np.ndarray) -> np.ndarray:
    """Convenience function for normalizing vectors by L2 norm

    Args:
        vector (np.ndarray): The vector to normalize

    Returns:
        np.ndarray: The normalized vector (unchanged if its norm is zero)
    """
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def _rot_mat(angle: float) -> np.ndarray:
    """Returns a 2D rotation matrix given an angle in degrees

    Args:
        angle (float): The angle in degrees

    Returns:
        np.ndarray: The rotation matrix
    """
    ang = -angle * np.pi / 180
    return np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])


############################################################
#                          CLASSES                         #
############################################################

@dataclass
class Via:
    """A via between two copper layers.

    Args:
        x (float): The x-coordinate
        y (float): The y-coordinate
        layer1 (int): The start layer
        layer2 (int): The end layer
        radius (float): The via radius
        segments (int): The number of polygon segments of the via cross section (0 for a true cylinder)
    """
    x: float
    y: float
    layer1: int
    layer2: int
    radius: float
    segments: int

    @property
    def pnt(self) -> Anchor:
        """An Anchor at the via center on its starting layer, in global coordinates."""
        unit = _GlobalHandler.active().pcbmanager.unit
        cs = _GlobalHandler.active().pcbmanager.cs
        pcb = _GlobalHandler.active().pcbmanager.pcb
        z_val = pcb.z(self.layer1)
        x, y, z = cs.in_global_cs(self.x * unit, self.y * unit, z_val)
        return Anchor((x, y, z), cs.gx, cs.gy, cs.gz)


class RouteElement:
    _DEFNAME: str = "RouteElement"
    _UNIT: float = 1.0

    def __init__(self):
        """Base class of the trace route elements of a StripPath."""
        self.width: float = None
        self.x: float = None
        self.y: float = None
        self.layer: int = None
        self.direction: np.ndarray = None
        self.dirright: np.ndarray = None
        self.rcutnext: bool = False
        self.rcutprev: bool = False
        self.lcutnext: bool = False
        self.lcutprev: bool = False

    def _back(self, dist: float) -> None:
        """Moves the start of this element back in its primary direction"""
        self.x = self.x - self.direction[0] * dist
        self.y = self.y - self.direction[1] * dist

    @property
    def z(self) -> float:
        """The resolved Z-height (in PCB units) of this element, computed on demand from its layer index."""
        pcb = _GlobalHandler.active().pcbmanager.pcb
        if pcb is None:
            raise RouteException(
                "No active PCB is known to resolve this element's Z-height from its layer. "
                "Make sure a PCB object has been created/used before accessing .pnt/.z."
            )
        return pcb.z(self.layer)

    @property
    def pnt(self) -> Anchor:
        """An Anchor at the end of this element, oriented along its direction, in global coordinates."""
        unit = _GlobalHandler.active().pcbmanager.unit
        cs = _GlobalHandler.active().pcbmanager.cs
        ux = np.array(
            _GlobalHandler.active().pcbmanager.cs.in_local_basis(self.direction[0], self.direction[1], 0.0)
        )
        uy = np.array(
            _GlobalHandler.active().pcbmanager.cs.in_local_basis(-self.dirright[0], -self.dirright[1], 0.0)
        )
        uz = np.array(_GlobalHandler.active().pcbmanager.cs.in_local_basis(0.0, 0.0, 1.0))
        gx, gy, gz = cs.in_global_cs(
            self.x * unit, self.y * unit, self.z * unit
        )
        return Anchor((gx, gy, gz), ux, uy, uz)

    @property
    def xy(self) -> tuple[float, float]:
        """The (x, y) coordinate of this element."""
        return self.x, self.y

    @property
    def nr(self) -> tuple[float, float]:
        """The right edge point of this element at its (x, y) coordinate."""
        return (
            self.x + self.dirright[0] * self.width / 2,
            self.y + self.dirright[1] * self.width / 2,
        )

    @property
    def nl(self) -> tuple[float, float]:
        """The left edge point of this element at its (x, y) coordinate."""
        return (
            self.x - self.dirright[0] * self.width / 2,
            self.y - self.dirright[1] * self.width / 2,
        )

    @property
    def right(self) -> list[tuple[float, float]]:
        """The outline points of the right edge of this route element."""
        raise NotImplementedError()

    @property
    def left(self) -> list[tuple[float, float]]:
        """The outline points of the left edge of this route element."""
        raise NotImplementedError()

    def __eq__(self, other: RouteElement) -> bool:
        return (
            approx(self.x, other.x)
            and approx(self.y, other.y)
            and (1 - abs(np.sum(self.direction * other.direction))) < 1e-12
        )


class StripLine(RouteElement):
    _DEFNAME: str = "StripLine"

    def __init__(
        self,
        x: float | Anchor,
        y: float,
        layer: int,
        width: float,
        direction: tuple[float, float],
    ):
        """A straight trace section.

        Args:
            x (float | Anchor): The start x-coordinate (or an Anchor)
            y (float): The start y-coordinate
            layer (int): The copper layer
            width (float): The trace width
            direction (tuple[float, float]): The incoming direction as a (dx, dy) tuple
        """
        x, y, _ = argparse_xyz(x, y)
        self.x = x
        self.y = y
        self.layer = layer
        self.width = width
        self.direction = normalize(np.array(direction))
        self.dirright = np.array([self.direction[1], -self.direction[0]])
        self.rcutnext: bool = False
        self.rcutprev: bool = False
        self.lcutnext: bool = False
        self.lcutprev: bool = False

    def __str__(self) -> str:
        return f"StripLine[{self.x},{self.y},w={self.width},d=({self.direction})]"

    @property
    def right(self) -> list[tuple[float, float]]:
        """The outline points of the right edge of this route element."""
        return [
            (
                self.x + self.width / 2 * self.dirright[0],
                self.y + self.width / 2 * self.dirright[1],
            )
        ]

    @property
    def left(self) -> list[tuple[float, float]]:
        """The outline points of the left edge of this route element."""
        return [
            (
                self.x - self.width / 2 * self.dirright[0],
                self.y - self.width / 2 * self.dirright[1],
            )
        ]


class StripTurn(RouteElement):
    _DEFNAME: str = "StripTurn"

    def __init__(
        self,
        x: float | Anchor,
        y: float,
        layer: int,
        width: float,
        direction: tuple[float, float],
        angle: float,
        corner_type: str = "square",
        champher_distance: float | None = None,
        dsratio: float = 1.0,
    ):
        """A sharp trace corner.
        Args:
            x (float | Anchor): The start x-coordinate (or an Anchor)
            y (float): The start y-coordinate
            layer (int): The copper layer
            width (float): The trace width
            direction (tuple[float, float]): The incoming direction as a (dx, dy) tuple
            angle (float): The turning angle in degrees
            corner_type (str, optional): The corner type ("square", "champher" or "miter"). Defaults to "square".
            champher_distance (float | None, optional): The champher cut distance. Defaults to None.
            dsratio (float, optional): The cut ratio for champher/miter corners. Defaults to 1.0.
        """
        x, y, _ = argparse_xyz(x, y)
        self.layer: int = layer
        self.xold: float = x
        self.yold: float = y
        self.width: float = width
        self.old_direction: np.ndarray = normalize(np.array(direction))
        self.direction: np.ndarray = _rot_mat(angle) @ self.old_direction
        self.angle: float = angle
        self.corner_type: str = corner_type
        self.dirright: np.ndarray = np.array(
            [self.old_direction[1], -self.old_direction[0]]
        )
        self.rcutnext: bool = False
        self.rcutprev: bool = False
        self.lcutnext: bool = False
        self.lcutprev: bool = False

        hang = np.abs(angle * np.pi / 180 * 0.5)
        if champher_distance is None:
            self.champher_distance: float = (
                dsratio * self.width / (np.cos(hang) * np.cos(np.pi / 2 - hang))
            )
            if self.champher_distance > self.width * np.tan(hang):
                if self.angle > 0:
                    self.lcutprev = True
                else:
                    self.rcutprev = True
        else:
            self.champher_distance: float = champher_distance

        turnvec = _rot_mat(angle) @ self.dirright * self.width / 2

        if angle > 0:
            self.x = x + width / 2 * self.dirright[0] - turnvec[0]
            self.y = y + width / 2 * self.dirright[1] - turnvec[1]
        else:
            self.x = x - width / 2 * self.dirright[0] + turnvec[0]
            self.y = y - width / 2 * self.dirright[1] + turnvec[1]

    def __str__(self) -> str:
        return f"StripTurn[{self.x},{self.y},w={self.width},d=({self.direction})]"

    @property
    def right(self) -> list[tuple[float, float]]:
        """The outline points of the right edge of this route element."""
        if self.angle > 0:
            return []

        # turning left
        xl = self.xold - self.width / 2 * self.dirright[0]
        yl = self.yold - self.width / 2 * self.dirright[1]
        xr = self.xold + self.width / 2 * self.dirright[0]
        yr = self.yold + self.width / 2 * self.dirright[1]

        dist = self.width * np.tan(np.abs(self.angle) / 2 * np.pi / 180)

        dcorner = self.width * (_rot_mat(self.angle) @ self.dirright)

        xend = xl + dcorner[0]
        yend = yl + dcorner[1]

        out = [(xend, yend)]

        if self.corner_type in ("champher","miter"):
            dist = dist - self.champher_distance

        if dist == 0:
            return out

        x1 = xr + dist * self.old_direction[0]
        y1 = yr + dist * self.old_direction[1]

        if self.corner_type == "square":
            return [(x1, y1), (xend, yend)]
        if self.corner_type in ("champher","miter"):
            x2 = xend - dist * self.direction[0]
            y2 = yend - dist * self.direction[1]
            if self.rcutprev:
                return [(x1, y1), (x2, y2)]
            return [(x1, y1), (x2, y2), (xend, yend)]
        else:
            raise RouteException(
                f"Trying to route a StripTurn with an unknown corner type: {self.corner_type}"
            )

    @property
    def left(self) -> list[tuple[float, float]]:
        """The outline points of the left edge of this route element."""
        if self.angle < 0:
            return []

        # turning right
        xl = self.xold - self.width / 2 * self.dirright[0]
        yl = self.yold - self.width / 2 * self.dirright[1]
        xr = self.xold + self.width / 2 * self.dirright[0]
        yr = self.yold + self.width / 2 * self.dirright[1]

        dist = self.width * np.tan(np.abs(self.angle) / 2 * np.pi / 180)

        dcorner = self.width * (_rot_mat(self.angle) @ -self.dirright)

        xend = xr + dcorner[0]
        yend = yr + dcorner[1]

        out = [(xend, yend)]

        if self.corner_type in ("champher","miter"):
            dist = dist - self.champher_distance

        if dist == 0:
            return out

        x1 = xl + dist * self.old_direction[0]
        y1 = yl + dist * self.old_direction[1]

        if self.corner_type == "square":
            return [(x1, y1), (xend, yend)]
        if self.corner_type in ("champher","miter"):
            x2 = xend - dist * self.direction[0]
            y2 = yend - dist * self.direction[1]
            if self.lcutprev:
                return [(x1, y1), (x2, y2)]
            return [(x1, y1), (x2, y2), (xend, yend)]
        else:
            raise RouteException(
                f"Trying to route a StripTurn with an unknown corner type: {self.corner_type}"
            )


class StripCurve(StripTurn):
    def __init__(
        self,
        x: float | Anchor,
        y: float,
        layer: int,
        width: float,
        direction: tuple[float, float],
        angle: float,
        radius: float,
        dang: float = 10.0,
    ):
        """A curved trace bend.
        Args:
            x (float | Anchor): The start x-coordinate (or an Anchor)
            y (float): The start y-coordinate
            layer (int): The copper layer
            width (float): The trace width
            direction (tuple[float, float]): The incoming direction as a (dx, dy) tuple
            angle (float): The turning angle in degrees
            radius (float): The bend radius
            dang (float, optional): The angular step in degrees used to discretize the bend. Defaults to 10.0.
        """
        x, y, _ = argparse_xyz(x, y)
        self.layer = layer
        self.xold: float = x
        self.yold: float = y
        self.width: float = width
        self.old_direction: np.ndarray = normalize(np.array(direction))
        self.direction: np.ndarray = _rot_mat(angle) @ self.old_direction
        self.angle: float = angle
        self.radius: float = radius
        self.dirright: np.ndarray = np.array(
            [self.old_direction[1], -self.old_direction[0]]
        )
        self.dang: float = dang
        self.rcutnext: bool = False
        self.rcutprev: bool = False
        self.lcutnext: bool = False
        self.lcutprev: bool = False

        angd = abs(angle * np.pi / 180)
        self.start = np.array([x, y])
        self.circ_origin = self.start + radius * np.sign(angle) * self.dirright

        self._xhat = -self.dirright * np.sign(angle)
        self._yhat = self.old_direction

        self.end = self.circ_origin + radius * (
            self._xhat * np.cos(angd) + self._yhat * np.sin(angd)
        )
        self.x, self.y = self.end

    def __str__(self) -> str:
        return f"StripCurve[{self.x},{self.y},w={self.width},d=({self.direction})]"

    @property
    def right(self) -> list[tuple[float, float]]:
        """The outline points of the right edge of this route element."""
        points: list[tuple[float, float]] = []
        Npts = int(np.ceil(abs(self.angle / self.dang)))
        R = self.radius - np.sign(self.angle) * self.width / 2
        for i in range(Npts):
            ang = abs((i + 1) / Npts * self.angle * np.pi / 180)
            pnew = self.circ_origin + R * (
                self._xhat * np.cos(ang) + self._yhat * np.sin(ang)
            )
            points.append((pnew[0], pnew[1]))

        return points

    @property
    def left(self) -> list[tuple[float, float]]:
        """The outline points of the left edge of this route element."""
        points: list[tuple[float, float]] = []

        Npts = int(np.ceil(abs(self.angle / self.dang)))
        R = self.radius + np.sign(self.angle) * self.width / 2
        for i in range(Npts):
            ang = abs((i + 1) / Npts * self.angle * np.pi / 180)
            pnew = self.circ_origin + R * (
                self._xhat * np.cos(ang) + self._yhat * np.sin(ang)
            )
            points.append((pnew[0], pnew[1]))

        return points


class PCBPoly:
    _DEFNAME: str = "Poly"

    def __init__(
        self,
        xs: list[float],
        ys: list[float],
        layer: int,
        material: Material = PEC,
        name: str | None = None,
    ):
        """A polygon on a PCB copper layer.

        Args:
            xs (list[float]): The x-coordinates of the polygon corners
            ys (list[float]): The y-coordinates of the polygon corners
            layer (int): The copper layer
            material (Material, optional): The polygon material. Defaults to PEC.
            name (str | None, optional): The name of the object. Defaults to None.
        """
        self.xs: list[float] = xs
        self.ys: list[float] = ys
        self.layer: int = layer
        self.material: Material = material
        self.name: str = _GlobalHandler.active().pcbmanager(name, self._DEFNAME)

    @property
    def xys(self) -> list[tuple[float, float]]:
        """The (x, y) corner coordinates of the polygon."""
        return list([(x, y) for x, y in zip(self.xs, self.ys)])

    def segment(self, index: int) -> StripLine:
        """The polygon edge starting at a corner as a StripLine.

        Args:
            index (int): The index of the starting corner (wraps around)

        Returns:
            StripLine: A StripLine at the edge midpoint whose width spans the edge
        """
        N = len(self.xs)
        x1 = self.xs[index % N]
        x2 = self.xs[(index + 1) % N]
        y1 = self.ys[index % N]
        y2 = self.ys[(index + 1) % N]

        W = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** (0.5)
        wdir = ((y2 - y1) / W, -(x2 - x1) / W)

        return StripLine((x2 + x1) / 2, (y1 + y2) / 2, self.layer, W, wdir)

    @staticmethod
    def circle(
        x: float, y: float, radius: float, layer: int, NSegments: int = 12
    ) -> PCBPoly:
        """Create a regular polygon approximating a circle.

        Args:
            x (float): The center x-coordinate
            y (float): The center y-coordinate
            radius (float): The radius
            layer (int): The copper layer
            NSegments (int, optional): The number of polygon segments. Defaults to 12.

        Returns:
            PCBPoly: The polygon
        """
        angles = np.linspace(0, 2 * np.pi, NSegments, endpoint=False)
        xs = list(x + radius * np.cos(angles))
        ys = list(y + radius * np.sin(angles))
        return PCBPoly(xs, ys, layer)


############################################################
#                    THE STRIP PATH CLASS                  #
############################################################


class StripPath:
    _DEFNAME: str = "Path"

    def __init__(self, pcb: PCB, name: str | None = None):
        """Create an empty StripPath. Use PCB.new() instead of creating it directly.

        Args:
            pcb (PCB): The PCB this path belongs to
            name (str | None, optional): The name of the object. Defaults to None.
        """
        self.pcb: PCB = pcb
        self.path: list[RouteElement] = []
        self.layer: int = 0
        self.name: str = _GlobalHandler.active().pcbmanager(name, self._DEFNAME)
        self._consume: float = 0
        self._via_defaults: dict[str, float | str] = dict(
            radius=None,
        )
        self._turn_defaults: dict[str, float | str] = dict(
            corner_type='square',
            dsratio=0.7,
        )

    @property
    def z(self) -> float:
        """The z-coordinate of the layer of this path."""
        return self.pcb.z(self.layer)
    
    def iter_right(
        self,
    ) -> Generator[tuple[RouteElement, RouteElement, RouteElement], None, None]:
        """Iterate over the route elements together with their neighbours.

        Yields:
            tuple[RouteElement, RouteElement, RouteElement]: The previous, current and next element
        """
        N = len(self.path)
        for i in range(N):
            yield self.path[(i - 1) % N], self.path[i], self.path[(i + 1) % N]

    def iter_left(
        self,
    ) -> Generator[tuple[RouteElement, RouteElement, RouteElement], None, None]:
        """Iterate over the route elements together with their neighbours.

        Yields:
            tuple[RouteElement, RouteElement, RouteElement]: The previous, current and next element
        """
        N = len(self.path)
        for i in range(N):
            yield self.path[(i - 1) % N], self.path[i], self.path[(i + 1) % N]

    def _has(self, element: RouteElement) -> bool:
        if element in self.path:
            return True
        return False

    @property
    def xs(self) -> list[float]:
        """The x-coordinates of all route elements."""
        return [elem.x for elem in self.path]

    @property
    def ys(self) -> list[float]:
        """The y-coordinates of all route elements."""
        return [elem.y for elem in self.path]

    @property
    def start(self) -> RouteElement:
        """The start of the stripline."""
        return self.path[0]

    @property
    def end(self) -> RouteElement:
        """The end of the stripline"""
        return self.path[-1]

    @property
    def bck(self) -> StripPath:
        """Proceed one half stripline distance back."""
        w = self.end.width
        self.end._back(w / 2)
        return self

    @property
    def skip(self) -> StripPath:
        """Remove half the stripline distance from the next element

        Returns:
            StripPath: This StripPath object
        """
        w = self.end.width / 2
        self._consume = w
        return self

    def _cons(self, dist: float) -> float:
        dist = dist - self._consume
        self._consume = 0
        return dist

    def _check_loops(self) -> None:
        if self.path[0] == self.path[-1]:
            raise RouteException(
                "Loops are currently not supported. To fix this problem, implement a single .cut() call before a .straight() call to break the loop."
            )
        return None

    def init(
        self,
        x: float | Anchor,
        y: float,
        width: float,
        direction: tuple[float, float],
        trace_layer: int = -1,
    ) -> StripPath:
        """Initializes the StripPath object for routing.

        Args:
            x (float | Anchor): The start x-coordinate (or an Anchor)
            y (float): The start y-coordinate
            width (float): The trace width
            direction (tuple[float, float]): The start direction as a (dx, dy) tuple
            trace_layer (int, optional): The copper layer. Defaults to -1.

        Returns:
            StripPath: This StripPath object
        """
        x, y, z = argparse_xyz(x, y)
        self.path.append(StripLine(x, y, trace_layer, width, direction))
        self.layer = trace_layer
        return self

    def _add_element(self, element: RouteElement) -> StripPath:
        """Adds the provided RouteElement to the path."""
        if len(self.path) == 1 and self.path[0] == element:
            self.path.pop(0)
            self.path.append(element)
            return self
        self.path.append(element)
        self._check_loops()
        return self

    def straight(
        self, distance: float, width: float | None = None, dx: float = 0, dy: float = 0
    ) -> StripPath:
        """Add A straight section to the stripline.

        Adds a straight section with a length determined by "distance". Optionally, a
        different "width" can be provided. The start of the straight section will be
        at the end of the last section. The optional dx, dy arguments can be used to offset
        the starting coordinate of the straight segment.

        Args:
            distance (float): The length of the stripline
            width (float, optional): The width of the stripline. Defaults to None.
            dx (float, optional): An x-direction offset. Defaults to 0.
            dy (float, optional): A y-direction offset. Defaults to 0.

        Returns:
            StripPath: The current StripPath object.
        """

        x = self.end.x + dx
        y = self.end.y + dy

        distance = self._cons(distance)
        dx_2, dy_2 = self.end.direction
        x1 = x + distance * dx_2
        y1 = y + distance * dy_2

        if width is not None:
            if width != self.end.width:
                self._add_element(StripLine(x, y, self.layer, width, (dx_2, dy_2)))

        self._add_element(StripLine(x1, y1, self.layer, self.end.width, (dx_2, dy_2)))
        return self

    def taper(self, distance: float, width: float, dx: float = 0.0, dy: float = 0.0, offset_r: float = 0.0) -> StripPath:
        """Add A taper section to the stripline.

        Adds a taper section with a length determined by "distance". Optionally, a
        different "width" can be provided. The start of the straight section will be
        at the end of the last section. The optional dx, dy arguments can be used to offset
        the starting coordinate of the straight segment.

        Args:
            distance (float): The length of the stripline
            width (float, optional): The width of the stripline. Defaults to None.
            dx (float, optional): An x-direction offset. Defaults to 0.
            dy (float, optional): A y-direction offset. Defaults to 0.
            offset_r (float, optional): An offset in the direction right relative to foward.

        Returns:
            StripPath: The current StripPath object.
        """

        x = self.end.x
        y = self.end.y

        distance = self._cons(distance)
        dx_2, dy_2 = self.end.direction

        dx_right, dy_right = self.end.dirright

        x1 = x + distance * dx_2 + dx_right * offset_r + dx
        y1 = y + distance * dy_2 + dy_right * offset_r + dy

        self._add_element(StripLine(x1, y1, self.layer, width, (dx_2, dy_2)))

        return self

    def turn(
        self,
        angle: float,
        width: float | None = None,
        corner_type: Literal["champher", "square","miter"] | None = None,
        dsratio: float | None = None,
    ) -> StripPath:
        """Adds a turn to the strip path.

        The angle is specified in degrees. The width of the turn will be the same as the last segment.
        optionally, a different width may be provided.
        By default, all corners will be cut using the "square" type. Other options are not yet provided.

        Args:
            angle (float): The turning angle
            width (float, optional): The stripline width. Defaults to None.
            corner_type (Literal["champher", "square","miter"] | None, optional): The corner type. Defaults to 'champher'.
            dsratio: (float, optional): The chamfer distance expressed as the proportional of the corner diagonal.

        Returns:
            StripPath: The current StripPath object
        """
        if corner_type is None:
            corner_type = self._turn_defaults['corner_type']
        else:
            self._turn_defaults['corner_type'] = corner_type
        
        if dsratio is None:
            dsratio = self._turn_defaults['dsratio']
        else:
            self._turn_defaults['dsratio'] = dsratio

        x, y = self.end.x, self.end.y
        dx, dy = self.end.direction
        if abs(angle) <= 20:
            corner_type = "square"
            logger.warning(
                "Small turn detected, defaulting to rectangular corners because chamfers would add to much detail."
            )
        if width is not None:
            if width != self.end.width:
                self._add_element(StripLine(x, y, self.layer, width, (dx, dy)))
        else:
            width = self.end.width
        self._add_element(
            StripTurn(
                x, y, self.layer, width, (dx, dy), angle, corner_type, dsratio=dsratio
            )
        )
        return self

    def pturn(
        self,
        angle: float,
        corner_type: Literal["champher", "square", "miter"] | None = None,
        dsratio: float | None = None,
    ) -> StripPath:
        """Adds a turn to the strip path.

        The angle is specified in degrees. The width of the turn will be the same as the last segment.
        optionally, a different width may be provided.
        By default, all corners will be cut using the "square" type. Other options are not yet provided.

        Args:
            angle (float): The turning angle
            corner_type (Literal["champher", "square", "miter"] | None, optional): The corner type. Defaults to 'champher'.
            dsratio (float | None, optional): The chamfer distance expressed as the proportional of the corner diagonal.
                Defaults to None.

        Returns:
            StripPath: The current StripPath object
        """
        w = self.end.width
        dist = abs(w * np.tan(angle * np.pi / 360))/2
        self.end._back(dist)
        obj = self.turn(angle, corner_type=corner_type, dsratio=dsratio)
        obj._consume = dist
        return obj

    def curve(
        self, angle: float, radius: float, width: float | None = None, dang: float = 10
    ) -> StripPath:
        """Adds a bend to the strip path.

        The angle is specified in degrees. The width of the turn will be the same as the last segment.
        optionally, a different width may be provided.
        By default, all corners will be cut using the "champher" type. Other options are not yet provided.

        Args:
            angle (float): The turning angle
            radius (float): The bend radius
            width (float, optional): The stripline width. Defaults to None.
            dang (float, optional): The angular step in degrees used to discretize the bend. Defaults to 10.

        Returns:
            StripPath: The current StripPath object
        """
        if angle == 0:
            logger.trace("Zero angle turn, passing action")
            return self
        x, y = self.end.x, self.end.y
        dx, dy = self.end.direction
        if width is not None:
            if width != self.end.width:
                self._add_element(StripLine(x, y, self.layer, width, (dx, dy)))
        else:
            width = self.end.width
        self._add_element(
            StripCurve(x, y, self.layer, width, (dx, dy), angle, radius, dang=dang)
        )
        return self

    def store(self, name: str) -> StripPath:
        """Store the current x,y coordinate labeled in the PCB object.

        The stored coordinate can be accessed by calling the .load() method on the PCBRouter class.

        Args:
            name (str): The coordinate label

        Returns:
            StripPath: The current StripPath object.
        """
        self.pcb.stored_striplines[str(name)] = self.end
        return self

    def __getitem__(self, name: str) -> StripPath:
        return self.store(name)

    def split(
        self,
        direction: tuple[float, float] | None = None,
        angle: float | None = None,
        width: float | None = None,
    ) -> StripPath:
        """Branches off a new path from the current end point. Call it repeatedly to split into several paths.

        Args:
            direction (tuple[float, float] | None, optional): The departure direction of the new path. Defaults to
                the current direction.
            angle (float | None, optional): Rotation of the departure direction in degrees. Defaults to None.
            width (float | None, optional): The width of the new path. Defaults to the current width.

        Returns:
            StripPath: The new StripPath object
        """
        if width is None:
            width = self.end.width
        if direction is None:
            direction = self.end.direction

        x = self.end.x
        y = self.end.y
        if angle is not None:
            direction = _rot_mat(angle) @ np.array(direction)
        paths = self.pcb.new(x, y, width, direction, trace_layer=self.layer)
        self.pcb._checkpoint.append(self)
        return paths

    def lumped_element(
        self, impedance_function: Callable, size: SIZE_NAMES | tuple[float, float]
    ) -> StripPath:
        """Adds a lumped element to the PCB.

        The first argument should be the impedance function as function of frequency. For a capacitor this would be:
        Z(f) = 1/(j2πfC).
        The second argument specifies the size of the element (length x width) as a tuple or it can be a string for a
        package. For example "0402". The size of the lumped component does not inlcude the footprint.

        For example a 0602 pacakge has timensions: length=0.6mm, width=0.3mm. The actual length of the component
        not overlapping with the solder pad is 0.3mm (always half) so the component size added is 0.3mm x 0.3mm.

        After creation, the trace continues after the lumped component.

        The lumped elements are in pcb.lumped_elements. Their boundary conditions are added automatically from the
        impedance function and geometry stored on each element, so you do not have to add them yourself.

        Args:
            impedance_function (Callable): A function that computes the component impedance as a function of frequency.
            size (SIZE_NAMES | tuple[float, float]): The dimensions of the lumped element on PCB.

        Returns:
            StripPath: The same strip path object
        """
        if size in _SMD_SIZE_DICT:
            length, width = _SMD_SIZE_DICT[size]
            length = length * 0.001 / self.pcb.unit * 2.54
            width = width * 0.001 / self.pcb.unit * 2.54
        elif isinstance(size, str):
            length, width = _str_to_size(size)
            length = length * 0.001 / self.pcb.unit * 2.54
            width = width * 0.001 / self.pcb.unit * 2.54
        else:
            length, width = size
        
        dx, dy = self.end.direction
        x, y = self.end.x, self.end.y
        rx, ry = self.end.dirright
        wh = width / 2
        xs = (
            np.array(
                [
                    x + rx * wh,
                    x + rx * wh + length * dx,
                    x - rx * wh + length * dx,
                    x - rx * wh,
                ]
            )
            * self.pcb.unit
        )
        ys = (
            np.array(
                [
                    y + ry * wh,
                    y + ry * wh + length * dy,
                    y - ry * wh + length * dy,
                    y - ry * wh,
                ]
            )
            * self.pcb.unit
        )
        poly = XYPolygon(xs, ys)

        self.pcb._lumped_element(poly, impedance_function, width, length, layer=self.layer)
        return self.pcb.new(
            x + dx * length, y + dy * length, self.end.width, self.end.direction, trace_layer=self.layer
        )

    def lumped_element_from_sp(self, filename: str, size: SIZE_NAMES | tuple[float, float], ground_layer: int = 0) -> StripPath:
        """Adds a lumped element to the PCB whose impedance is read from a Touchstone (.sNp) file.

        A 1-port file, or a 2-port file of a series element, is added as a series element. Any other 2-port file
        is added as a pi-network with two shunt elements to the ground layer.
        The second argument specifies the size of the element (length x width) as a tuple or it can be a string for a
        package. For example "0402". The size of the lumped component does not inlcude the footprint.

        For example a 0602 pacakge has timensions: length=0.6mm, width=0.3mm. The actual length of the component
        not overlapping with the solder pad is 0.3mm (always half) so the component size added is 0.3mm x 0.3mm.

        After creation, the trace continues after the lumped component.

        The lumped elements are in pcb.lumped_elements. Their boundary conditions are added automatically from the
        impedance function and geometry stored on each element, so you do not have to add them yourself.

        Args:
            filename (str): The Touchstone file with the S-parameters of the component.
            size (SIZE_NAMES | tuple[float, float]): The dimensions of the lumped element on PCB.
            ground_layer (int, optional): The layer the shunt elements of a pi-network connect to. Defaults to 0.

        Returns:
            StripPath: The new StripPath object that continues after the element
        """
        from ...auxilliary.touchstone import TouchstoneData

        if size in _SMD_SIZE_DICT:
            length, width = _SMD_SIZE_DICT[size]
            length = length * 0.001 / self.pcb.unit * 2.54
            width = width * 0.001 / self.pcb.unit * 2.54
        elif isinstance(size, str):
            length, width = _str_to_size(size)
            length = length * 0.001 / self.pcb.unit * 2.54
            width = width * 0.001 / self.pcb.unit * 2.54
        else:
            length, width = size

        td = TouchstoneData(filename, )
        dx, dy = self.end.direction
        x, y = self.end.x, self.end.y
        rx, ry = self.end.dirright
        wh = width / 2
        xs = (
            np.array(
                [
                    x + rx * wh,
                    x + rx * wh + length * dx,
                    x - rx * wh + length * dx,
                    x - rx * wh,
                ]
            )
            * self.pcb.unit
        )
        ys = (
            np.array(
                [
                    y + ry * wh,
                    y + ry * wh + length * dy,
                    y - ry * wh + length * dy,
                    y - ry * wh,
                ]
            )
            * self.pcb.unit
        )
        poly = XYPolygon(xs, ys)
        if td.n_ports == 1:
            
            self.pcb._lumped_element(poly, td.z_series(), width, length, layer=self.layer)
            return self.pcb.new(
                x + dx * length, y + dy * length, self.end.width, self.end.direction, trace_layer=self.layer
            )
        elif td.n_ports == 2 and td.is_singular():
            self.pcb._lumped_element(poly, td.z_series(), width, length, layer=self.layer)
            return self.pcb.new(
                x + dx * length, y + dy * length, self.end.width, self.end.direction, trace_layer=self.layer
            )
        else:
            Rx = rx*wh*self.pcb.unit
            Ry = ry*wh*self.pcb.unit
            x0l = x*self.pcb.unit - Rx
            y0l = y*self.pcb.unit - Ry
            dlx = length*dx*self.pcb.unit
            dly = length*dy*self.pcb.unit
            z_trace, z_gnd, gap = self.pcb._shunt_heights(self.layer, ground_layer)
            dz = gap/self.pcb.unit
            poly_shunt1 = Plate((x0l, y0l, z_trace), (Rx*2,Ry*2,0),(0,0,z_gnd-z_trace))
            poly_shunt2 = Plate((x0l+dlx, y0l+dly, z_trace), (Rx*2,Ry*2,0),(0,0,z_gnd-z_trace))

            self.pcb._lumped_element(poly, td.z_series_pi(), width, length, layer=self.layer)
            self.pcb._lumped_element(poly_shunt1, td.z_shunt_pi_1(), width, dz)
            self.pcb._lumped_element(poly_shunt2, td.z_shunt_pi_2(), width, dz)
            return self.pcb.new(
                x + dx * length, y + dy * length, self.end.width, self.end.direction, trace_layer=self.layer
            )
    
    def cut(self) -> StripPath:
        """Starts a new path at the current end point with the same width and direction.

        Returns:
            StripPath: The new StripPath object
        """
        width = self.end.width
        direction = self.end.direction
        x = self.end.x
        y = self.end.y
        path = self.pcb.new(x, y, width, direction, trace_layer=self.layer)
        return path

    def stub(
        self,
        direction: tuple[float, float],
        width: float,
        length: float,
        mirror: bool = False,
    ) -> StripPath:
        """Add a single rectangular strip line section at the current coordinate

        Args:
            direction (tuple[float, float]): The stub direction as a (dx, dy) tuple
            width (float): The stub width
            length (float): The stub length
            mirror (bool, optional): Also add the same stub in the opposite direction. Defaults to False.

        Returns:
            StripPath: This StripPath object
        """
        self.pcb.new(self.end.x, self.end.y, width, direction, trace_layer=self.layer).straight(length)
        if mirror:
            self.pcb.new(
                self.end.x, self.end.y, width, (-direction[0], -direction[1]), trace_layer=self.layer
            ).straight(length)
        return self

    def merge(self) -> StripPath:
        """Continue at the last point where .split() is called

        Returns:
            StripPath: The StripPath on which .split() was called
        """
        if len(self.pcb._checkpoint) == 0:
            raise RouteException(
                "No checkpoint known. Make sure to call .check() first"
            )
        return self.pcb._checkpoint.pop(-1)

    def via(
        self,
        new_layer: int,
        radius: float | None = None,
        proceed: bool = True,
        direction: tuple[float, float] | None = None,
        width: float | None = None,
        extra: float | None = None,
        segments: int = 6,
        annular_ring_radius: float | None = None,
        hole_radius: float | None = None,
        hole_skip_layers: list[int] | None = None,
        reverse: float = 0.0,
    ) -> StripPath:
        """Adds a via to the circuit

        If proceed is set to True, a new StripPath will be started. The width and direction properties
        will be inherited from the current one if not specified.
        The extra parameter specifies how much extra stripline is added beyond the current point and before
        the new segment to include the via. If not specifies it defaults to width/2.

        Args:
            new_layer (int): The PCB layer the stripline continues on
            radius (float | None, optional): The via radius. Defaults to None.
            proceed (bool, optional): Wether to continue with a new trace. Defaults to True.
            direction (tuple[float, float], optional): The new direction. Defaults to None.
            width (float, optional): The new width. Defaults to None.
            extra (float, optional): How much extra stripline to add around the via. Defaults to None.
            segments (int, optional): The number of via polygon sections. Defaults to 6.
            annular_ring_radius (float | None, optional): The radius of the annular ring cut out of the ground planes
                and polygons around the via. Defaults to None (no ring).
            hole_radius (float | None, optional): The via hole radius for the Ground layers and polies. Defaults to None.
            hole_skip_layers (list[int] | None, optional): A list of layer numbers where the via hole should not be created. Defaults to None.
            reverse (float, optional): A distance to place the via back in the direction the stripline is coming from. Defaults to 0.0.

        Returns:
            StripPath: The new StripPath object
        """
        if radius is None:
            radius = self._via_defaults['radius']
        else:
            self._via_defaults['radius'] = radius
        
        if extra is None:
            extra = self.end.width / 2

        dx, dy = self.end.direction

        x, y = self.end.x, self.end.y
        x = x - dx * reverse
        y = y - dy * reverse
        layer1 = self.layer
        if extra > 0:
            self.straight(extra)

        self.pcb.vias.append(Via(x, y, layer1, new_layer, radius, segments))

        # Create via hole objects
        if hole_radius is not None:
            self.pcb._via_hole(x, y, hole_radius, layer1, new_layer, hole_skip_layers)

        if annular_ring_radius is not None:
            self.pcb._annular_ring(x, y, annular_ring_radius, layer1, new_layer)

        if proceed:
            if width is None:
                width = self.end.width
            if direction is None:
                direction = self.end.direction
            dx = direction[0] * extra
            dy = direction[1] * extra
            return self.pcb.new(x - dx, y - dy, width, direction, trace_layer=new_layer)
        return self

    def short(
        self, ground_layer: int = 0, radius: float | None = None, reverse: float = 0
    ) -> StripPath:
        """Create a short circuit via at the current location.

        Args:
            ground_layer (int, optional): The layer number to short to. Defaults to 0.
            radius (float | None, optional): The via radius. Defaults to None.
            reverse (float, optional): A displacement distance in the reverse direction. Defaults to 0.

        Returns:
            StripPath: Returns the same strip path object.
        """
        if radius is None:
            radius = self.end.width / 3
        self.via(ground_layer, radius, False, reverse=reverse)
        return self

    def move(self,
             dx: float | None = None,
             dy: float | None = None,
             x: float | None = None,
             y: float | None = None,
             direction: tuple[float, float] | None = None,
             width: float | None = None) -> StripPath:
        """Move the routing cursur to any new desired location

        Args:
            dx (float | None, optional): A horizontal displacement. Defaults to None.
            dy (float | None, optional): A vertical displacement. Defaults to None.
            x (float | None, optional): The new x-coordinate. Defaults to None.
            y (float | None, optional): The new y-coordinate. Defaults to None.
            direction (tuple[float, float] | None, optional): The new direction. Defaults to None.
            width (float | None, optional): The new width. Defaults to None.

        Returns:
            StripPath: This StripPath object
        """
        if width is None:
            width = self.end.width

        if direction is None:
            direction = self.end.direction
        else:
            direction = np.array(direction)

        if x is not None and y is not None:
            xnew = x
            ynew = x
        elif dx is not None and dy is not None:
            xnew = self.end.x + dx
            ynew = self.end.y + dy
        else:
            raise RouteException("Provide either an (x,y) pair or (dx,dy) pair for the move rout instruction")

        self._add_element(StripLine(xnew, ynew, self.end.layer, width, direction))
        return self
    
    def jump(
        self,
        dx: float | None = None,
        dy: float | None = None,
        width: float | None = None,
        direction: tuple[float, float] | None = None,
        gap: float | None = None,
        side: Literal["left", "right"] | None = None,
        reverse: float | None = None,
    ) -> StripPath:
        """Add an unconnected jump to the currenet stripline.

        The last stripline path will be terminated and a new one will be started based on the
        displacement provided by dx and dy. The new path will proceed in the same direction or
        another one based ont the "direction" argument.
        An alternative one can define a "gap", "side" and "reverse" argument. The stripline
        will make a lateral jump ensuring a gap between the current and new line. The direction
        of the jump is either "left" or "right" as seen from the direction of the stripline.
        The reverse argument is a distance by which the stripline moves back.

        Args:
            dx (float, optional): The jumps dx distance. Defaults to None.
            dy (float, optional): The jumps dy distance. Defaults to None.
            width (float, optional): The new stripline width. Defaults to None.
            direction (tuple[float, float], optional): The new stripline direction. Defaults to None.
            gap (float, optional): The gap between the current and next stripline. Defaults to None.
            side (Literal[left, right], optional): The lateral jump direction. Defaults to None.
            reverse (float, optional): How much to move back if a lateral jump is made. Defaults to None.

        Example:
        The current example would yield a coupled line filter parallel jump.
        >>> StripPath.jump(gap=1, side="left", reverse=quarter_wavelength).straight(...)

        Returns:
            StripPath: The new StripPath object
        """
        if width is None:
            width = self.end.width
        if direction is None:
            direction = self.end.direction
        else:
            direction = np.array(direction)

        ending = self.end

        if gap is not None and side is not None and reverse is not None:
            Q = 1
            if side == "left":
                Q = -1
            x = (
                ending.x
                - reverse * ending.direction[0]
                + Q * ending.dirright[0] * (width / 2 + ending.width / 2 + gap)
            )
            y = (
                ending.y
                - reverse * ending.direction[1]
                + Q * ending.dirright[1] * (width / 2 + ending.width / 2 + gap)
            )
        else:
            x = ending.x + dx
            y = ending.y + dy
        return self.pcb.new(x, y, width, direction, trace_layer=self.layer)

    def to(
        self,
        dest: tuple[float, float] | Anchor,
        arrival_dir: tuple[float, float] | None = None,
        arrival_margin: float | None = None,
        angle_step: float = 90,
        corner_type: Literal['champher','square','miter'] | None = None,
        dsratio: float | None = None,
    ) -> StripPath:
        """Extend the path from current end point to dest (x, y).
        Optionally ensure arrival in arrival_dir after a straight segment of arrival_margin.
        Turns are quantized to multiples of angle_step (divisor of 360, <=90).

        Args:
            dest (tuple[float, float] | Anchor): The destination xy coordinate
            arrival_dir (tuple[float, float] | None, optional): The arrival direction as dx/dy tuple. Defaults to None.
            arrival_margin (float | None, optional): The minimal travel distance in the arrival direction. Defaults to None.
            angle_step (float, optional): The angle step size to solve for. Defaults to 90.
            corner_type (Literal['champher','square','miter'] | None, optional): The corner type. Defaults to 'square'.
            dsratio (float, optional): The cut ratio for champher/miter corners. Defaults to 0.7.

        Returns:
            StripPath: This StripPath object
        """
        
        # Default overwrite
        if corner_type is None:
            corner_type = self._turn_defaults['corner_type']
        else:
            self._turn_defaults['corner_type'] = corner_type
        
        if dsratio is None:
            dsratio = self._turn_defaults['dsratio']
        else:
            self._turn_defaults['dsratio'] = dsratio

        dest = _parse_vector(dest)[:2]
        # Validate angle_step
        if 360 % angle_step != 0 or angle_step > 90 or angle_step <= 0:
            raise ValueError(
                f"angle_step must be a positive divisor of 360 <= 90, got {angle_step}"
            )

        # Current state
        x0, y0 = self.end.x, self.end.y
        vx, vy = self.end.direction  # unit heading
        tx, ty = dest

        # Compute unit arrival direction
        if arrival_dir is not None:
            adx, ady = arrival_dir
            mag = math.hypot(adx, ady)
            if mag == 0:
                raise ValueError("arrival_dir must be non-zero")
            ux, uy = adx / mag, ady / mag
        else:
            # if no arrival_dir, just head to point
            ux, uy = 0.0, 0.0
        arrival_margin += self.end.width
        # Compute base point: destination minus arrival margin
        bx = tx - ux * arrival_margin
        by = ty - uy * arrival_margin

        # Parametric search along negative arrival direction
        # we seek t >= 0 such that angle from (vx,vy) to (bx - x0 - ux*t, by - y0 - uy*t)
        # quantizes exactly to a multiple of angle_step
        atol = angle_step / 10
        dtol = 0.01
        t = 0.0
        max_t = math.hypot(bx - x0, by - y0) + arrival_margin + 1e-3
        dt = max_t / 1000.0  # resolution of search
        found = False
        desired_q = None
        # cand_dx = cand_dy = 0.0

        while t <= max_t:
            # candidate intercept point
            cx = bx - ux * t
            cy = by - uy * t
            dx = cx - x0
            dy = cy - y0
            if abs(dx) < dtol and abs(dy) < dtol:
                # reached start; skip
                t += dt
                continue
            # compute angle
            cross = vx * dy - vy * dx
            dot = vx * dx + vy * dy
            ang = math.degrees(math.atan2(cross, dot))
            # quantize
            q_ang = math.ceil(ang / angle_step) * angle_step
            if abs(ang - q_ang) <= atol:
                found = True
                desired_q = q_ang
                break
            t += dt

        if not found:
            raise RuntimeError(
                "Could not find an intercept angle matching quantization"
            )

        # 1) Perform initial quantized turn
        if abs(desired_q) > atol:  # type: ignore
            self.turn(-desired_q, corner_type=corner_type, dsratio=dsratio)  # type: ignore
        x0 = self.end.x
        y0 = self.end.y
        # compute new heading vector after turn
        theta = math.radians(desired_q)
        nvx = math.cos(theta) * vx - math.sin(theta) * vy
        nvy = math.sin(theta) * vx + math.cos(theta) * vy

        # 2) Compute exact intercept distance via line intersection:
        # Solve: (x0,y0) + s*(nvx,nvy) = (bx,by) - t*(ux,uy)
        # Unknowns s,t (we reuse t from above as initial guess, but solve fresh):
        tol_dist = 1e-6
        A11, A12 = nvx, ux
        A21, A22 = nvy, uy
        B1 = bx - x0
        B2 = by - y0
        det = A11 * A22 - A12 * A21
        if abs(det) < tol_dist:
            raise RuntimeError(
                "Initial heading parallel to arrival line, no unique intercept"
            )
        s = (B1 * A22 - B2 * A12) / det
        t_exact = (A11 * B2 - A21 * B1) / det
        if s < -tol_dist or (arrival_dir is not None and t_exact < -tol_dist):
            raise RuntimeError(
                "Computed intercept lies behind start or before arrival point"
            )

        # 3) Turn into arrival direction (if provided)

        # we need to rotate from current heading (vx,vy) by desired_q to (nvx,nvy)
        theta = math.radians(desired_q)
        nvx = math.cos(theta) * vx - math.sin(theta) * vy
        nvy = math.sin(theta) * vx + math.cos(theta) * vy
        # target heading is (ux,uy)
        cross2 = nvx * uy - nvy * ux
        dot2 = nvx * ux + nvy * uy
        back_ang = math.degrees(math.atan2(cross2, dot2))

        backoff = math.tan(abs(back_ang) * np.pi / 360) * self.end.width / 2

        self.straight(s - backoff)
        self.turn(-back_ang, corner_type=corner_type, dsratio=dsratio)

        x0 = self.end.x
        y0 = self.end.y
        D = math.hypot(tx - x0, ty - y0)
        # 4) Final straight into destination by arrival_margin + t
        self.straight(D)

        return self

    def macro(
        self,
        path: str,
        width: float | None = None,
        start_dir: tuple[float, float] | None = None,
    ) -> StripPath:
        r"""Parse an EMerge macro command string

        The start direction by default is the abslute current heading. If a specified heading is provided
        the macro language will assume that as the current heading and generate commands accordingly.

        The language is specified by a symbol plus a number.
        Symbols:
        - = X: Move X units forward
        - \> X: Turn to right and move X forward
        - < X: Turn to left and move X forward
        - v X: Turn to down and move X forward
        - ^ X: Turn to up and move X forward
        - T X,Y: Taper X forward to width Y
        - \\ X: Turn relative right 90 degrees and X forward
        - / X: Turn relative left 90 degrees and X forward

        (*) All commands X can also be provided as X,Y to change the width

        Args:
            path (str): The path command string
            width (float, optional): The width to start width. Defaults to None.
            start_dir (tuple[float, float], optional): The start direction to assume. Defaults to None.

        Example:
        >>> my_pcb.macro("= 5 v 4,1.2 > 5 ^ 2 > 3 T 4, 2.1")

        Returns:
            StripPath: The strippath object
        """
        if start_dir is None:
            start_dir = self.end.direction
        if width is None:
            width = self.end.width
        for instr in parse_macro(path, width, start_dir):
            getattr(self, instr.instr)(*instr.args, **instr.kwargs)
        return self

    def __call__(self, element_nr: int) -> RouteElement:
        if element_nr >= len(self.path):
            self.path.append(RouteElement())
        return self.path[element_nr]


class PCBLayer:
    _DEFNAME: str = "PCBLayer"

    def __init__(self, thickness: float, material: Material, name: str | None = None):
        """A dielectric layer of a PCB stack.

        Args:
            thickness (float): The layer thickness
            material (Material): The dielectric material
            name (str | None, optional): The name of the object. Defaults to None.
        """
        self.th: float = thickness
        self.mat: Material = material
        self.name: str = _GlobalHandler.active().pcbmanager(name, self._DEFNAME)


############################################################
#                     PCB DESIGN CLASS                     #
############################################################


class PCB:
    _DEFNAME: str = "PCB"
    """ The PCB Class can be used to efficiently generate PCB
    models using method chaining functions to describe traces
    as a sequence of instructions.
    """

    def __init__(
        self,
        thickness: float,
        unit: float = 0.001,
        cs: CoordinateSystem | None = None,
        material: Material = AIR,
        trace_material: Material = PEC,
        layers: int = 2,
        stack: list[PCBLayer] = None,
        name: str | None = None,
        trace_thickness: float  = 35e-6,
        zs: np.ndarray | None = None,
        thick_traces: bool = False,
        trace_direction: int | Iterable[int] | None = None,
    ):
        """Creates a new PCB layout class instance

        Args:
            thickness (float): The total PCB thickness
            unit (float, optional): The units used for all dimensions. Defaults to 0.001 (mm).
            cs (CoordinateSystem | None, optional): The coordinate system to place the PCB in (XY). Defaults to None.
            material (Material, optional): The dielectric material. Defaults to AIR.
            trace_material (Material, optional): The trace material. Defaults to PEC.
            layers (int, optional): The number of copper layers. Defaults to 2.
            stack (list[PCBLayer], optional): Optional list of PCBLayer classes for multilayer PCB with different dielectrics. Defaults to None.
            name (str | None, optional): The PCB object name. Defaults to None.
            trace_thickness (float, optional): The conductor trace thickness if important. Defaults to 35e-6.
            zs (np.ndarray | None, optional): The z-coordinates of all copper layers; overrides thickness, layers and stack. Defaults to None.
            thick_traces (bool, optional): If traces should be given a thickness and modeled in 3D. Defaults to False.
            trace_direction (int | Iterable[int] | None, optional): The side of the layer height on which thick traces
                get their thickness: 1 is up, 0 is centered and -1 is down. Either one value per copper layer, starting at
                layer 0 (bottom), or a single value for all layers. None extrudes the outer layers away from the board
                (bottom down, top up) and centers the inner layers. Only used if thick_traces=True. Defaults to None.
        """

        self.thickness: float = thickness
        self._thick_traces: bool = thick_traces
        self._stack: list[PCBLayer] = []

        if zs is not None:
            self._zs = zs
            self.thickness = np.max(zs) - np.min(zs)
            self._stack = [PCBLayer(th, material) for th in np.diff(self._zs)]
        elif stack is not None:
            self._stack = stack
            ths = [ly.th for ly in stack]
            zbot = -sum(ths)
            self._zs = np.concatenate(
                [
                    np.array(
                        [
                            zbot,
                        ]
                    ),
                    zbot + np.cumsum(np.array(ths)),
                ]
            )
            self.thickness = sum(ths)
        else:
            self._zs: np.ndarray = np.linspace(-self.thickness, 0, layers)
            ths = np.diff(self._zs)
            self._stack = [PCBLayer(th, material) for th in ths]

        self._trace_direction: list[int] = self._parse_trace_direction(trace_direction)

        self.material: Material = material
        self.trace_material: Material = trace_material
        self.width: float | None = None
        self.length: float | None = None
        self.origin: np.ndarray = np.array([0.0, 0.0, 0.0])

        self.paths: list[StripPath] = []
        self.polies: list[PCBPoly] = []

        self.hole_polies: list[PCBPoly] = []
        self.via_holes: list[PCBPoly] = []
        self.annular_rings: list[PCBPoly] = []
        
        self.lumped_ports: list[StripLine] = []
        self.lumped_elements: list[GeoPolygon] = []
        self.trace_thickness: float = trace_thickness

        self.unit: float = unit

        self.cs: CoordinateSystem = cs
        if self.cs is None:
            self.cs = GCS

        self.dielectric_priority: int = 11
        self.via_priority: int = 12
        self.conductor_priority: int = 13

        self.traces: list[GeoPolygon | GeoVolume] = []
        self.ports: list[GeoPolygon | GeoVolume] = []
        self.vias: list[Via] = []

        self.xs: list[float] = []
        self.ys: list[float] = []
        self.zs: list[float] = []
        self._poly_out: list[PCBPoly] = []
        self._embedded_points: list[tuple[float, float, float]] = []

        self.stored_coords: dict[str, tuple[float, float]] = dict()
        self.stored_striplines: dict[str, RouteElement] = dict()
        self._checkpoint: list[StripPath] = []

        self.board_outline_xs: list[float] | None = None
        self.board_outline_ys: list[float] | None = None
        
        
        self.calc: PCBCalculator = PCBCalculator(
            self._zs, [layer.mat for layer in self._stack], self.unit
        )

        self.name: str = _GlobalHandler.active().pcbmanager(name, self._DEFNAME)
        _GlobalHandler.active().pcbmanager.unit = self.unit
        _GlobalHandler.active().pcbmanager.cs = self.cs
        _GlobalHandler.active().pcbmanager.pcb = self

    ############################################################
    #                          PROPERTIES                     #
    ############################################################

    @property
    def trace(self) -> GeoPolygon:
        """All traces of the PCB as a single GeoPolygon."""
        tags = []
        for trace in self.traces:
            tags.extend(trace.tags)
        return GeoPolygon(tags)

    @property
    def all_objects(self) -> list[GeoPolygon]:
        """Returns all objects gnerated by the PCB layer."""
        return self.traces + self.ports

    @property
    def top(self) -> float:
        """The top conductor layer height (z-value in PCB units)."""
        return self._zs[-1]

    @property
    def bottom(self) -> float:
        """The bottom conductor layer height (z-value in PCB units)."""
        return self._zs[0]

    ############################################################
    #                       PRIVATE FUNCTIONS                  #
    ############################################################

    def _lumped_element(
        self,
        poly: XYPolygon | GeoSurface,
        function: Callable,
        width: float,
        length: float,
        name: str | None = "LumpedElement",
        layer: int = -1,
    ) -> None:
        """Adds a lumped element surface. An XYPolygon is placed at the height of the given layer."""
        if isinstance(poly, XYPolygon):
            origin = np.array(self.cs.in_global_cs(0, 0, self.z(layer) * self.unit))
            geopoly = poly._finalize(CoordinateSystem(self.cs.xax, self.cs.yax, self.cs.zax, origin), name=name)
        else:
            geopoly = change_coordinate_system(poly, self.cs)
        # width and length are in PCB units, the attribute and mesh size are in meters
        width = width*self.unit
        length = length*self.unit
        area = width*length
        Npts = 50
        ds = (area/Npts)**0.5
        geopoly.properties += LumpedElementAttribute(impedance_function=function, width=width, height=length)
        geopoly.max_meshsize = ds
        self.lumped_elements.append(geopoly)

    def _require_bounds(self, action: str, outline: bool = False) -> None:
        """Raises a PCBBoundsError if the board bounds (or outline) are not defined yet."""
        missing = self.board_outline_xs is None if outline else (self.width is None or self.length is None)
        if not missing:
            return
        raise PCBBoundsError(
            f"Cannot {action}: the board outline of {self.name} is not defined yet. "
            "Define it first with one of:\n"
            "  pcb.determine_bounds(left, top, right, bottom)  # traces/copper extents plus margins\n"
            "  pcb.set_bounds(xmin, ymin, xmax, ymax)          # explicit rectangle\n"
            "  pcb.set_board_outline(xs, ys)                   # arbitrary polygon\n"
            f"All values are in PCB units (unit={self.unit} m)."
        )

    def __call__(self, name: str) -> StripLine:
        """A quick way to call self.load(x)

        Args:
            name (str): The name of the StriLine segment

        Returns:
            StripLine: The stripline element
        """
        return self.load(name)

    def __getitem__(self, name: str) -> StripLine:
        """A quick way to call self.load(x)

        Args:
            name (str): The name of the StriLine segment

        Returns:
            StripLine: The stripline element
        """
        return self.load(name)

    def _parse_trace_direction(self, direction: int | Iterable[int] | None) -> list[int]:
        """The extrusion direction (-1, 0 or 1) of every copper layer, see the trace_direction argument."""
        n_layers = len(self._zs)
        if direction is None:
            directions = [0] * n_layers
            directions[0] = -1
            directions[-1] = 1
            return directions
        if np.ndim(direction) == 0 and not isinstance(direction, Iterable):
            directions = [direction] * n_layers
        else:
            directions = list(direction)
        if len(directions) != n_layers:
            raise ValueError(
                f"trace_direction has {len(directions)} values, but the PCB has {n_layers} copper layers. "
                "Provide one value per layer, starting at layer 0 (bottom)."
            )
        if any(d not in (-1, 0, 1) for d in directions):
            raise ValueError(f"trace_direction must be -1 (down), 0 (centered) or 1 (up), got {directions}.")
        return [int(d) for d in directions]

    def _copper_bottom(self, layer: int) -> float:
        """The height in meters of the bottom face of the copper of a layer."""
        z = self.z(layer) * self.unit
        if not self._thick_traces or self.trace_thickness is None:
            return z
        return z + 0.5 * (self._trace_direction[layer] - 1) * self.trace_thickness

    def _facing_side(self, layer: int, other_layer: int) -> float:
        """The height in meters of the side of the copper of a layer that faces another layer."""
        z = self._copper_bottom(layer)
        if self._thick_traces and self.trace_thickness is not None and self.z(other_layer) > self.z(layer):
            z += self.trace_thickness
        return z

    def _has_copper(self, layer: int) -> bool:
        """Whether copper was generated on a layer so far."""
        n_layers = len(self._zs)
        return any(poly.layer % n_layers == layer % n_layers for poly in self._poly_out)

    def _shunt_heights(self, layer: int, ground_layer: int) -> tuple[float, float, float]:
        """The heights in meters of the ends of a shunt element between a trace and a ground, and the gap it bridges.

        Shunt elements are made while routing, before the copper exists. The element starts at the copper of the
        trace and runs to the height of the ground layer, so it always reaches the ground. Ground copper that grows
        towards the trace covers its end, so the gap is shorter than the element. An outer ground layer without copper
        is taken as the bare side of the board.

        Args:
            layer (int): The layer of the trace
            ground_layer (int): The layer of the ground

        Returns:
            tuple[float, float, float]: The height at the trace, the height at the ground, and the gap
        """
        n_layers = len(self._zs)
        z_trace = self._facing_side(layer, ground_layer)
        z_ground = self.z(ground_layer) * self.unit
        is_outer = ground_layer % n_layers in (0, n_layers - 1)
        z_face = z_ground if is_outer and not self._has_copper(ground_layer) else self._facing_side(ground_layer, layer)
        return z_trace, z_ground, abs(z_trace - z_face)

    def _port_heights(self, layer: int, ground_layer: int) -> tuple[float, float]:
        """The heights in meters between which a lumped port spans the gap between two layers.

        The port ends at the facing sides of the copper. On a layer without copper (yet), such as a ground that is
        the bottom of the board, it ends at the layer height.

        Args:
            layer (int): The layer of the trace
            ground_layer (int): The layer of the ground

        Returns:
            tuple[float, float]: The height at the trace and at the ground
        """
        def end(ilayer: int, other: int) -> float:
            return self._facing_side(ilayer, other) if self._has_copper(ilayer) else self.z(ilayer) * self.unit

        return end(layer, ground_layer), end(ground_layer, layer)

    def _gen_poly(
        self, xys: list[tuple[float, float]], layer: int, name: str | None = None
    ) -> GeoPolygon | GeoVolume:
        """Generates a GeoPoly out of a list of (x,y) coordinate tuples.


        Args:
            xys (list[tuple[float, float]]): A list of (x,y) coordinate tuples.
            layer (int): The Layer to put the trace on
            name (str, optional): The name of the polygon.
        """

        self._poly_out.append(
            PCBPoly([xy[0] for xy in xys], [xy[1] for xy in xys], layer=layer)
        )

        z_val = self._copper_bottom(layer)
        ptags = []
        for x, y in xys:
            px, py, pz = self.cs.in_global_cs(
                x * self.unit, y * self.unit, z_val
            )
            ptags.append(gmsh.model.occ.addPoint(px, py, pz))
            self._embedded_points.append((px,py,pz))
        
        ltags = []
        for t1, t2 in zip(ptags[:-1], ptags[1:]):
            ltags.append(gmsh.model.occ.addLine(t1, t2))
        ltags.append(gmsh.model.occ.addLine(ptags[-1], ptags[0]))

        tag_wire = gmsh.model.occ.addWire(ltags)
        planetag = gmsh.model.occ.addPlaneSurface([tag_wire,])

        if self._thick_traces:
            if self.trace_thickness is None:
                raise ValueError(
                    "Trace thickness not defined, cannot generate polygons. Make sure to define a trace thickness in the PCB() constructor."
                )
            dx, dy, dz = self.cs.zax.np * self.trace_thickness
            dimtags = gmsh.model.occ.extrude([(2, planetag),],dx,dy,dz)
            voltags = [dt[1] for dt in dimtags if dt[0] == 3]
            poly = GeoVolume(voltags, name=name).prio_set(self.conductor_priority)
            poly.properties += self.trace_material
        else:
            poly = GeoPolygon([planetag,],name=name,)
            poly.properties += FiniteThickness(self.trace_thickness) + self.trace_material
        return poly

    def _via_hole(
        self,
        x: float,
        y: float,
        radius: float,
        layer1: int,
        layer2: int,
        skip_layers: list[int] | None = None,
    ) -> None:
        """Generates via holes in the ground planes and polies.

        Args:
            x (float): The x-coordinate of the via
            y (float): The y-coordinate of the via
            radius (float): The via hole radius
            layer1 (int): One end layer index of the via
            layer2 (int): The other end layer index of the via
            skip_layers (list[int] | None, optional): A list of layer numbers where the via hole should not be created. Defaults to None.
        """
        if skip_layers is None:
            skip_layers = []
        n = len(self._zs)
        l1 = layer1 + n if layer1 < 0 else layer1
        l2 = layer2 + n if layer2 < 0 else layer2
        lo, hi = sorted((l1, l2))
        for layer_nr in range(lo + 1, hi):
            if layer_nr in skip_layers:
                continue
            hole_poly = PCBPoly.circle(x, y, radius, layer_nr)
            self.via_holes.append(hole_poly)

    def _annular_ring(
        self,
        x: float,
        y: float,
        radius: float,
        layer1: int,
        layer2: int,
    ) -> None:
        """Generates annular ring in the ground planes and polies.

        Args:
            x (float): The x-coordinate of the via
            y (float): The y-coordinate of the via
            radius (float): The via hole radius
            layer1 (int): One end layer index of the via
            layer2 (int): The other end layer index of the via
            skip_layers (list[int] | None, optional): A list of layer numbers where the via hole should not be created. Defaults to None.
        """
        n = len(self._zs)
        l1 = layer1 + n if layer1 < 0 else layer1
        l2 = layer2 + n if layer2 < 0 else layer2
        for layer_nr in (l1,l2):
            hole_poly = PCBPoly.circle(x, y, radius, layer_nr)
            self.annular_rings.append(hole_poly)

    ############################################################
    #                        USER FUNCTIONS                   #
    ############################################################

    def z(self, layer: int) -> float:
        """Returns the z-height of the given layer number counter from 0 (bottom) to N-1 (top)

        Args:
            layer (int): The layer number (0 to N-1)

        Returns:
            float: the z-height
        """
        if layer >= len(self._zs):
            raise ValueError(
                f"Layer {layer} does not exist in PCB with {len(self._zs)} layers. Since the new version, indexing starts from 0. Perhaps you meant layer {layer - 1}?"
            )
        return self._zs[layer]

    def add_vias(
        self,
        *coordinates: tuple[float, float] | Anchor,
        radius: float,
        layer1: int = 0,
        layer2: int = -1,
        segments: int = 6,
    ) -> None:
        """Add a series of vias provided by a list of coordinates.

        Vias will not be created yet. To generate the actual geometries use the function .generate_vias().

        Make sure to define the radius explicitly, otherwise the radius gets interpreted as a coordinate:

        >>> pcb.add_vias((x1,y1), (x1,y2), radius=1)

        Args:
            *coordinates (tuple[float, float] | Anchor): A series of coordinates
            radius (float): The radius
            layer1 (int, optional): The bottom layer index. Defaults to 0.
            layer2 (int, optional): The top layer index. Defaults to -1 (top layer).
            segments (int, optional): The number of segmets for the via. Defaults to 6.
        """
        coordinates = [_parse_vector(coord)[:2] for coord in coordinates]

        for x, y in coordinates:
            self.vias.append(Via(x, y, layer1, layer2, radius, segments))

    def load(self, name: str) -> RouteElement:
        """Acquire the x,y, coordinate associated with the label name.

        Args:
            name (str): The name of the x,y coordinate

        Returns:
            RouteElement: The stored stripline (or polygon) with the given label
        """
        _GlobalHandler.active().pcbmanager.unit = self.unit
        _GlobalHandler.active().pcbmanager.cs = self.cs
        _GlobalHandler.active().pcbmanager.pcb = self

        name = str(name)
        if name in self.stored_striplines:
            return self.stored_striplines[name]
        else:
            for poly in self.polies:
                if poly.name == name:
                    return poly
            raise ValueError(
                f"There is no stripline or coordinate under the name of {name}"
            )

    def determine_bounds(
        self,
        leftmargin: float = 0,
        topmargin: float = 0,
        rightmargin: float = 0,
        bottommargin: float = 0,
    ):
        """Defines the rectangular boundary of the PCB.

        Args:
            leftmargin (float, optional): The left margin. Defaults to 0.
            topmargin (float, optional): The top margin. Defaults to 0.
            rightmargin (float, optional): The right margin. Defaults to 0.
            bottommargin (float, optional): The bottom margin. Defaults to 0.
        """
        if len(self.xs) == 0:
            raise ValueError(
                "PCB path is not compiled. Compile before defining boundaries."
            )
        minx = min(self.xs)
        maxx = max(self.xs)
        miny = min(self.ys)
        maxy = max(self.ys)
        ml = leftmargin
        mt = topmargin
        mr = rightmargin
        mb = bottommargin
        self.width = maxx - minx + mr + ml
        self.length = maxy - miny + mt + mb
        self.origin = np.array([-ml + minx, -mb + miny, 0])

        # Record the equivalent rectangular outline as a polygon so that
        # generate_pcb() has a single, uniform representation to extrude,
        # whether the board is rectangular or a custom shape.
        ox, oy = self.origin[0], self.origin[1]
        self.board_outline_xs = [ox, ox + self.width, ox + self.width, ox]
        self.board_outline_ys = [oy, oy, oy + self.length, oy + self.length]

    def set_bounds(self, xmin: float, ymin: float, xmax: float, ymax: float) -> None:
        """Define the bounds of the PCB

        Args:
            xmin (float): The minimum x-coordinate
            ymin (float): The minimum y-coordinate
            xmax (float): The maximum x-coordinate
            ymax (float): The maximum y-coordinate
        """
        self.origin = np.array([xmin, ymin, 0])
        self.width = xmax - xmin
        self.length = ymax - ymin

        self.board_outline_xs = [xmin, xmax, xmax, xmin]
        self.board_outline_ys = [ymin, ymin, ymax, ymax]

    def set_board_outline(self, xs: list[float], ys: list[float]) -> None:
        """Define a custom (non-rectangular) board outline polygon.

        This overrides whatever rectangle determine_bounds() or set_bounds()
        would otherwise produce. The bounding box (self.width, self.length,
        self.origin) is still kept in sync, since plane() and generate_air()
        rely on it for their default rectangular sizing.

        Args:
            xs (list[float]): The outline x-coordinates, in order, open (not repeating the first point).
            ys (list[float]): The outline y-coordinates, in order, open (not repeating the first point).
        """
        if len(xs) != len(ys):
            raise ValueError(
                "xs and ys must be the same length to define a board outline polygon."
            )
        if len(xs) < 3:
            raise ValueError("A board outline polygon requires at least 3 points.")

        self.board_outline_xs = list(xs)
        self.board_outline_ys = list(ys)

        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        self.width = maxx - minx
        self.length = maxy - miny
        self.origin = np.array([minx, miny, 0.0])
        
    def plane(
        self,
        layer: int,
        width: float | None = None,
        height: float | None = None,
        origin: tuple[float, float] | Anchor | None = None,
        alignment: Alignment = Alignment.CORNER,
        material: Material | None = None,
        name: str | None = "Plane",
    ) -> GeoSurface | GeoVolume:
        """Generates a generic rectangular plate in the XY grid.
        If no size is provided, it defaults to the entire PCB size assuming that the bounds are determined.

        Args:
            layer (int): The Layer at which to place the plane object
            width (float, optional): The width of the plate. Defaults to None.
            height (float, optional): The height of the plate. Defaults to None.
            origin (tuple[float, float] | Anchor | None, optional): The origin of the plate. Defaults to None.
            alignment (Alignment, optional): The alignment of the plate. Defaults to 'corner'.
            material (Material, optional): The optional plane material. Defaults to the trace material specified.
            name (str | None, optional): The name of the object. Defaults to "Plane".
        Returns:
            GeoSurface | GeoVolume: The resultant GeoSurface of the plane
        """
        if width is None or height is None or origin is None:
            self._require_bounds("create a plane without an explicit width, height and origin")
            width = width if width is not None else self.width
            height = height if height is not None else self.length
            origin = origin if origin is not None else (self.origin[0], self.origin[1])

        if material is None:
            material = self.trace_material

        origin_parsed = tuple(_parse_vector(origin))
        ox, oy = origin_parsed[0], origin_parsed[1]

        if alignment is Alignment.CENTER:
            ox -= width / 2
            oy -= height / 2

        # Track bounding coordinates in raw (user-facing) units
        self.xs.extend([ox, ox + width])
        self.ys.extend([oy, oy + height])
        
        xys = [(ox, oy),(ox, oy+height), (ox+width, oy+height), (ox+width, oy)]
        
        plane_obj = self._gen_poly(xys, layer, name)
        plane_obj = change_coordinate_system(plane_obj, self.cs)
        
        # subtract via holes:
        holes = []
        for via_hole in self.via_holes:
            holes.append(self._gen_poly(via_hole.xys, via_hole.layer, name=via_hole.name))
        if len(holes) > 0:
            plane_obj = remove(plane_obj, unite(*holes))
        return plane_obj  # type: ignore

    def radial_stub(
        self,
        pos: tuple[float, float] | Anchor,
        length: float,
        angle: float,
        direction: tuple[float, float],
        Nsections: int = 8,
        w0: float = 0,
        layer: int = -1,
        material: Material = None,
        name: str = None,
    ) -> None:
        """Generates a radial stub polygon

        Args:
            pos (tuple[float, float] | Anchor): The position of the stub origin
            length (float): The length of the stub
            angle (float): The angle of the stub in degrees
            direction (tuple[float, float]): The direction vector
            Nsections (int, optional): Number of angle sections. Defaults to 8.
            w0 (float, optional): the start width. Defaults to 0.
            layer (int, optional): the layer index. Defaults to 0.
            material (Material, optional): the stub material. Defaults to None.
            name (str, optional): The geometry name. Defaults to None.
        """
        x0, y0 = _parse_vector(pos)[:2]
        dx, dy = direction

        rx, ry = dy, -dx

        points = []
        if w0 == 0:
            points.append(pos)
        else:
            points.append((x0 - rx * w0 / 2, y0 - ry * w0 / 2))
            points.append((x0 + rx * w0 / 2, y0 + ry * w0 / 2))

        angs = np.linspace(-angle / 2, angle / 2, Nsections) * np.pi / 180
        c0 = x0 + 1j * y0
        vec = length * dx + 1j * length * dy
        for a in angs:
            p = c0 + vec * np.exp(1j * a)
            points.append((p.real, p.imag))

        xs, ys = zip(*points)
        self.add_poly(xs, ys, layer, material, name)

    def _generate_pcb_outline_geo(self,
                                  z1: float,
                                  z2: float,
                                  material: Material) -> GeoVolume:
        """Helper function for generic PCB Layer generation

        Args:
            z1 (float): _description_
            z2 (float): _description_
            material (Material): _description_

        Returns:
            GeoVolume: _description_
        """
        self._require_bounds("generate the PCB dielectric", outline=True)
        bxs = [x*self.unit for x in self.board_outline_xs]
        bys = [y*self.unit for y in self.board_outline_ys]

        h = z2 - z1
        box = XYPolygon(bxs, bys).extrude(h * self.unit, GCS.displace(0,0,z1* self.unit))
        box.properties += material
        box.prio_set(self.dielectric_priority)
        box = change_coordinate_system(box, self.cs)
        return box
    
    def generate_pcb(
        self, split_z: bool = True, merge: bool = True
    ) -> list[GeoVolume] | GeoVolume:
        """Generate the PCB Block object

        Args:
            split_z (bool, optional): If a PCB consisting of a thickness, material and n_layers should be split in sub domains. Defaults to True
            merge: (bool, optional): If an output list of multiple volumes should be merged into a single object.

        Returns:
            GeoVolume | List[GeoVolume]: The PCB Block or blocks
        """
        n_materials = len(set([id(layer.mat) for layer in self._stack]))

        if split_z and self._zs.shape[0] > 2 or n_materials > 1:
            boxes: list[GeoVolume] = []
            for i, (z1, z2, layer) in enumerate(
                zip(self._zs[:-1], self._zs[1:], self._stack)
            ):
                box = self._generate_pcb_outline_geo(z1, z2, layer.mat)
                boxes.append(box)
            
            if merge and n_materials == 1:
                box = GeoVolume.merged(boxes).prio_set(self.dielectric_priority)
                return box
            return boxes  # type: ignore

        box = self._generate_pcb_outline_geo(-self.thickness, 0, self._stack[0].mat)
        return box  # type: ignore

    def generate_all(self, 
                     merge: bool = False, 
                     height_air_top: float | None = None, 
                     height_air_bottom: float | None = None) -> tuple[GeoVolume, list[GeoVolume], list[GeoVolume]]:
        """Generate all PCB components to finalize the model.

        Air is always returned as a list of Air elements. Either empty if no heights are provided, a sinle one or both (top first, then bottom)

        Args:
            merge (bool, optional): Merge the PCB dielectric volumes into a single object. Defaults to False.
            height_air_top (float | None, optional): The height of the air box above the PCB. Defaults to None (no air box).
            height_air_bottom (float | None, optional): The height of the air box below the PCB. Defaults to None (no air box).

        Returns:
            tuple[GeoVolume, list[GeoVolume], list[GeoVolume]]: PCB, Air, Vias
        """
        pcb = self.generate_pcb(merge=merge)

        air = []
        if height_air_top is not None:
            air.append(self.generate_air(height_air_top))

        if height_air_bottom is not None:
            air.append(self.generate_air(height_air_bottom, bottom=True))

        if len(self.vias) > 0:
            vias = self.generate_vias(True)
        else:
            vias = tuple()

        return pcb, air, vias
    
    def generate_air(
        self, height: float, name: str = "PCBAirbox", bottom: bool = False
    ) -> GeoVolume:
        """Generate the Air Block object

        This requires that the width, depth and origin are deterimed. This
        can either be done manually or via the .determine_bounds() method.

        Args:
            height (float): The height of the air box
            name (str, optional): The name of the object. Defaults to "PCBAirbox".
            bottom (bool, optional): Place the air box below the PCB instead of on top. Defaults to False.

        Returns:
            GeoVolume: The PCB Block
        """
        self._require_bounds("generate the air box")
        dz = 0

        x0, y0, z0 = self.origin * self.unit
        if bottom:
            dz = z0 - self.thickness * self.unit - height * self.unit

        box = Box(
            self.width * self.unit,
            self.length * self.unit,
            height * self.unit,
            position=(x0, y0, z0 + dz),
            name=name,
        )
        box = change_coordinate_system(box, self.cs)
        return box  # type: ignore

    def generate_silkscreen(self,
                            material: Material,
                            thickenss_top: float = 0.0,
                            thickness_bottom: float = 0.0,
                            ) -> GeoVolume | tuple[GeoVolume, GeoVolume]:
        """Generates a silkscreen over the entire PCB with the provided material and thickness.
        If a thickness is empty, no geometry is generated for that side of the PCB.

        Thickness should be provided in the PCB unit.
        Args:
            material (Material): The material of the Silkscreen
            thickenss_top (float, optional): The thickness of the Top layer. Defaults to 0.0.
            thickness_bottom (float, optional): The thickness of the bottom layer. Defaults to 0.0.

        Returns:
            GeoVolume | tuple[GeoVolume, GeoVolume]: Either a single layer or both layers (bottom, top)
        """

        if thickenss_top == 0.0 and thickness_bottom == 0.0:
            raise ValueError("At least the top or bottom layer thickness must be provided.")

        th_top = thickenss_top
        th_bot = thickness_bottom

        sk_top = None
        sk_bot = None
        if th_top > 0.0:
            sk_top = self._generate_pcb_outline_geo(0, th_top, material)
        if th_bot > 0.0:
            sk_bot = self._generate_pcb_outline_geo(-self.thickness-th_bot, -self.thickness, material)

        if sk_top is None:
            return sk_bot
        if sk_bot is None:
            return sk_top
        return sk_bot, sk_top
        

    def new(
        self,
        x: float | Anchor,
        y: float,
        width: float,
        direction: tuple[float, float],
        trace_layer: int = -1,
        name: str | None = None,
    ) -> StripPath:
        """Start a new trace

        The trace is started at the provided x,y, coordinates with a width "width".
        The direction must be provided as an (dx,dy) vector provided as tuple.

        Args:
            x (float | Anchor): The starting X-coordinate (local)
            y (float): The starting Y-coordinate (local)
            width (float): The (micro)-stripline width
            direction (tuple[float, float]): The direction.
            trace_layer (int, optional): The trace layer. Defaults to -1
            name (str | None, optional): The name of the object. Defaults to None.
        Returns:
            StripPath: A StripPath object that can be extended with method chaining.

        Example:
        >>> PCB.new(...).straight(...).turn(...).straight(...) etc.

        """
        path = StripPath(self, name=name)
        path.init(x, y, width, direction, trace_layer=trace_layer)
        self.paths.append(path)
        return path

    def lumped_port(
        self,
        stripline: StripLine | str,
        port_number: int,
        ground_layer: int = 0,
        impedance: complex = 50.0,
        name: str | None = "LumpedPort",
    ) -> GeoPolygon:
        """Generate a lumped-port object to be created.

        You can flag any point during routing using list comprehensions and then pass those keys here.

        Example:
         >>> mypcb.new(...).straight(...)['mykey']
         >>> myport = mypcb.lumped_port('mykey')

        Lumped ports created this way automatically have auxilliary data properties set for the LumpedPort boundary condition.
        Example:
         >>> mymodel.mw.bc.LumpedPort(myport, port_nr)

        No width, height or axis data is needed.

        Args:
            stripline (StripLine | str): The stripline object or a reference to the stripline object
            port_number (int): The port number assigned to the lumped port
            ground_layer (int, optional): The PCB layer the port is extruded down to (the ground). Defaults to 0.
            impedance (complex, optional): The port reference impedance in Ohm (may be complex). Defaults to 50.0.
            name (str | None, optional): The name for the resultant object. Defaults to 'LumpedPort'.

        Returns:
            GeoPolygon: The rectangular shaped lumped port object
        """

        if not isinstance(stripline, StripLine):
            stripline = self.load(stripline)

        xy1 = stripline.right[0]
        xy2 = stripline.left[0]
        z, z_ground = self._port_heights(stripline.layer, ground_layer)
        height = z - z_ground
        x1, y1, z1 = self.cs.in_global_cs(
            xy1[0] * self.unit, xy1[1] * self.unit, z_ground
        )
        x2, y2, z2 = self.cs.in_global_cs(
            xy1[0] * self.unit, xy1[1] * self.unit, z
        )
        x3, y3, z3 = self.cs.in_global_cs(
            xy2[0] * self.unit, xy2[1] * self.unit, z
        )
        x4, y4, z4 = self.cs.in_global_cs(
            xy2[0] * self.unit, xy2[1] * self.unit, z_ground
        )

        ptag1 = gmsh.model.occ.addPoint(x1, y1, z1)
        ptag2 = gmsh.model.occ.addPoint(x2, y2, z2)
        ptag3 = gmsh.model.occ.addPoint(x3, y3, z3)
        ptag4 = gmsh.model.occ.addPoint(x4, y4, z4)

        ltag1 = gmsh.model.occ.addLine(ptag1, ptag2)
        ltag2 = gmsh.model.occ.addLine(ptag2, ptag3)
        ltag3 = gmsh.model.occ.addLine(ptag3, ptag4)
        ltag4 = gmsh.model.occ.addLine(ptag4, ptag1)

        ltags = [ltag1, ltag2, ltag3, ltag4]

        tag_wire = gmsh.model.occ.addWire(ltags)
        planetag = gmsh.model.occ.addPlaneSurface(
            [
                tag_wire,
            ]
        )
        poly = GeoPolygon(
            [
                planetag,
            ],
            name=name,
        )
        poly.properties += LumpedPortAttribute(port_number=port_number, width=abs(stripline.width * self.unit), height=abs(height), direction=self.cs.zax, impedance=impedance)
        return poly

    def lumped_port_pts(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        layer: int,
        port_number: int,
        ground_layer: int = 0,
        impedance: complex = 50.0,
        name: str | None = "LumpedPort",
    ) -> GeoPolygon:
        """Generate a lumped-port object to be created.

        The lumped port will be drawn and extruded from the line specified by two points.

        Args:
            p1 (tuple[float, float]): Point one of the line to be extruded (PCB units)
            p2 (tuple[float, float]): Point two of the line to be extruded (PCB units)
            layer (int): The PCB layer the port starts at
            port_number (int): The port number assigned to the lumped port
            ground_layer (int, optional): The PCB layer the port is extruded down to (the ground). Defaults to 0.
            impedance (complex, optional): The port reference impedance in Ohm (may be complex). Defaults to 50.0.
            name (str | None, optional): The name for the resultant object. Defaults to 'LumpedPort'.

        Returns:
            GeoPolygon: The rectangular shaped lumped port object
        """

        xy1 = np.array(p1) * self.unit
        xy2 = np.array(p2) * self.unit
        z, z_ground = self._port_heights(layer, ground_layer)
        height = z - z_ground

        width = abs(np.linalg.norm(xy1 - xy2))
        x1, y1, z1 = self.cs.in_global_cs(
            xy1[0], xy1[1], z_ground
        )
        x2, y2, z2 = self.cs.in_global_cs(xy1[0], xy1[1], z)
        x3, y3, z3 = self.cs.in_global_cs(xy2[0], xy2[1], z)
        x4, y4, z4 = self.cs.in_global_cs(
            xy2[0], xy2[1], z_ground
        )

        ptag1 = gmsh.model.occ.addPoint(x1, y1, z1)
        ptag2 = gmsh.model.occ.addPoint(x2, y2, z2)
        ptag3 = gmsh.model.occ.addPoint(x3, y3, z3)
        ptag4 = gmsh.model.occ.addPoint(x4, y4, z4)

        ltag1 = gmsh.model.occ.addLine(ptag1, ptag2)
        ltag2 = gmsh.model.occ.addLine(ptag2, ptag3)
        ltag3 = gmsh.model.occ.addLine(ptag3, ptag4)
        ltag4 = gmsh.model.occ.addLine(ptag4, ptag1)

        ltags = [ltag1, ltag2, ltag3, ltag4]

        tag_wire = gmsh.model.occ.addWire(ltags)
        planetag = gmsh.model.occ.addPlaneSurface(
            [
                tag_wire,
            ]
        )
        poly = GeoPolygon(
            [
                planetag,
            ],
            name=name,
        )
        poly.properties += LumpedPortAttribute(port_number=port_number, direction = self.cs.zax, width=abs(width), height=abs(height), impedance=impedance)

        return poly

    def modal_port(
        self,
        point: StripLine | str,
        port_number: int,
        height: float | tuple[float, float],
        width_multiplier: float = 5.0,
        width: float | None = None,
        mode_type: Literal['TEM','TE','TM','any'] = 'any',
        name: str | None = "ModalPort",
        assume_homogeneous: bool = False,
        target_neff: float | None = None,
    ) -> GeoSurface:
        """Generate a wave-port as a GeoSurface.

        The port is placed at the coordinate of the provided stripline. The width
        is determined as a multiple of the stripline width. The height will be
        extended to the air height from the bottom of the PCB unless a different height is specified.

        Args:
            point (StripLine | str): The location of the port.
            port_number (int): The port number
            height (float | tuple[float, float]): The height of the port above the PCB. A (dz, height) tuple
                additionally extends the port by dz below the PCB.
            width_multiplier (float, optional): The width of the port in stripline widths. Defaults to 5.0.
            width (float | None, optional): The absolute port width, overrides width_multiplier. Defaults to None.
            mode_type (Literal['TEM','TE','TM','any'], optional): The mode type of the port. Defaults to 'any'.
            name (str | None, optional): The name of the object. Defaults to "ModalPort".
            assume_homogeneous (bool, optional): Treat the port face (substrate and air) as homogeneous: the
                modes are solved once and scaled to the other frequencies with a constant effective permittivity,
                see ModalPort.assume_homogeneous(). This ignores the dispersion of the line, which is small
                at a low frequency·substrate thickness. Defaults to False.
            target_neff (float | None, optional): The effective index β/k0 of the wanted mode, e.g. about
                sqrt(εr) for a microstrip mode. The first mode search looks around it and the mode closest to it
                is the port mode, see ModalPort. None searches around the mean of the largest and smallest εr
                of the port face. Defaults to None.

        Returns:
            GeoSurface: The GeoSurface object that can be used for the waveguide.

        The trace is the positive terminal of the port and the closest other conductor the negative one, which
        fixes the sign of the mode and the voltage path of its characteristic impedance.
        """

        if not isinstance(point, StripLine):
            point = self.load(point)

        if isinstance(height, tuple):
            dz, height = height
        else:
            dz = 0

        height = self.thickness + height + dz

        if width is not None:
            W = width
        else:
            W = point.width * width_multiplier

        ds = point.dirright
        x0 = point.x - ds[0] * W / 2
        y0 = point.y - ds[1] * W / 2
        z0 = -self.thickness - dz
        ax1 = np.array([ds[0], ds[1], 0]) * self.unit * W
        ax2 = np.array([0, 0, 1]) * height * self.unit

        plate = Plate(np.array([x0, y0, z0]) * self.unit, ax1, ax2, name=name)
        plate = change_coordinate_system(plate, self.cs)
        signal_point = np.array(self.cs.in_global_cs(
            point.x * self.unit, point.y * self.unit, self.z(point.layer) * self.unit
        ), dtype=float)
        plate.properties += WavePortAttribute(port_number, mode_type, assume_homogeneous, target_neff, signal_point)
        return plate  # type: ignore

    @overload
    def generate_vias(self, merge=Literal[True], material: Material | None = None) -> GeoVolume: ...

    @overload
    def generate_vias(self, merge=Literal[False], material: Material | None = None) -> list[Cylinder]: ...

    def generate_vias(self, merge=False, material: Material | None = None) -> list[Cylinder] | GeoVolume:
        """Generates the via objects.

        Args:
            merge (bool, optional): Whether to merge the result into a final object. Defaults to False.
            material (Material, optional): The optional material for the vias.
        Returns:
            list[Cylinder] | GeoVolume: Either al ist of cylllinders or a single one (merge=True)
        """
        vias = []
        if material is None:
            material = self.trace_material
        for via in self.vias:
            z1 = self.z(via.layer1)
            z2 = self.z(via.layer2)
            x0 = via.x * self.unit
            y0 = via.y * self.unit
            z0 = z1 * self.unit
            xg, yg, zg = self.cs.in_global_cs(x0, y0, z0)
            cs = CoordinateSystem(
                self.cs.xax, self.cs.yax, self.cs.zax, np.array([xg, yg, zg])
            )
            cyl = Cylinder(
                via.radius * self.unit, (z2 - z1) * self.unit, cs, via.segments
            )
            cyl.properties += material
            cyl.prio_set(self.via_priority)
            vias.append(cyl)
        if merge:
            return GeoVolume.merged(vias)  # type: ignore
        return vias

    def add_poly(
        self,
        xs: list[float],
        ys: list[float],
        layer: int = 0,
        material: Material = None,
        name: str | None = None,
    ) -> None:
        """Add a custom polygon to the PCB

        Args:
            xs (list[float]): A list of x-coordinates
            ys (list[float]): A list of y-coordinates
            layer (int, optional): The layer index. Defaults to 0.
            material (Material, optional): The material. Defaults to COPPER.
            name (str | None, optional): The name of the object. Defaults to None.
        """
        if material is None:
            material = self.trace_material
        poly = PCBPoly(xs, ys, layer, material, name=name)

        self.polies.append(poly)

    def add_hole(
        self,
        xs: list[float],
        ys: list[float],
        layer: int = 0,
        name: str | None = None,
    ) -> None:
        """Add a custom polygon hole to the PCB

        Args:
            xs (list[float]): A list of x-coordinates
            ys (list[float]): A list of y-coordinates
            layer (int, optional): The layer index. Defaults to 0.
            name (str | None, optional): The name of the object. Defaults to None.
            
        """
        material = self.trace_material
        poly = PCBPoly(xs, ys, layer, material, name=name)

        self.hole_polies.append(poly)

    @overload
    def compile_paths(self, merge: Literal[True]) -> GeoSurface | GeoVolume: ...

    @overload
    def compile_paths(
        self, merge: Literal[False] = ...
    ) -> list[GeoSurface] | list[GeoVolume]: ...

    def compile_paths(
        self, 
        merge: bool = False, 
        fragment: bool = False
    ) -> list[GeoPolygon] | GeoSurface | GeoVolume:
        """Compiles the striplines and returns a list of polygons or asingle one.

        The Z=0 argument determines the height of the striplines. Z=0 corresponds to the top of
        the PCB.

        Args:
            merge (bool, optional): Whether to merge the Polygons into a single. Defaults to False.
            fragment (bool, optional): Adds line segment points to improve mesh quality in combination with set_trace_refinement().
        Returns:
            list[GeoPolygon] | GeoSurface | GeoVolume: The output stripline polygons possibly merged if merge = True.
        """
        polys: list[GeoSurface] = []
        allx = []
        ally = []

        from .pcb_tools.poly_parcelator import PolygonSet

        polyset = PolygonSet()

        for path in self.paths:
            if len(path.path) < 2:
                continue
            layer = path.layer
            self.zs.append(self.z(layer))
            xysL = []
            xysR = []

            for eprev, elemn, enext in path.iter_right():
                coords = elemn.right
                if enext.rcutprev and coords:
                    coords.pop(-1)
                if eprev.rcutnext and coords:
                    coords.pop(0)

                xysR.extend(coords)

            for eprev, elemn, enext in path.iter_left():
                coords = elemn.left
                if enext.lcutprev and coords:
                    coords.pop(-1)
                if eprev.lcutnext and coords:
                    coords.pop(0)

                xysL.extend(coords)

            xys = xysR + xysL[::-1]
            xm, ym = xys[0]
            xys2 = [
                (xm, ym),
            ]

            for x, y in xys[1:]:
                if (((x - xm) ** 2 + (y - ym) ** 2) ** 0.5 * self.unit) > (1e-9):
                    xys2.append((x, y))
                    xm, ym = x, y
                    allx.append(x)
                    ally.append(y)

            polyset.add_poly(xys2, layer, self.trace_material)

        for pcbpoly in self.polies:
            self.zs.append(self.z(pcbpoly.layer))
            polyset.add_poly(pcbpoly.xys, pcbpoly.layer, pcbpoly.material)
            xs, ys = zip(*pcbpoly.xys)
            allx.extend(xs)
            ally.extend(ys)

        logger.info('Fragmenting polygons.')
        polyset.generate_cutlines()
        
        if fragment:
            polyset.fragment()

        for poly in polyset.polies:
            new_poly = self._gen_poly(poly.xys, poly.z)
            new_poly.properties += poly.material
            polys.append(new_poly)

        for ring in self.annular_rings:
            poly = self._gen_poly(ring.xys, ring.layer, name=ring.name)
            poly.properties += poly.material
            polys.append(poly)
            
        holes = []
        for holepoly in self.hole_polies + self.via_holes:
            self.zs.append(self.z(holepoly.layer))
            poly = self._gen_poly(holepoly.xys, holepoly.layer, name=holepoly.name)
            holes.append(poly)

        self.xs.extend(allx)
        self.ys.extend(ally)

        self.traces = polys

        # For some reason this breaks GMSH. Something to ask Christophe
        # if fragment:
        #     for x,y,z in self._embedded_points:
        #         ptobj = Point(x,y,z)

        if merge:
            polys = unite(*polys)
            if holes:
                holes_union = unite(*holes)
                polys = remove(polys, holes_union)
            
        else:
            if holes:
                holes_union = unite(*holes)
                polys = [
                    remove(p, holes_union, remove_tool=i == (len(polys) - 1))
                    for i, p in enumerate(polys)
                ]
        return polys

PCBNew = PCB