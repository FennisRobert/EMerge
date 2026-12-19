# [Written by Claude] All code in this module was written by Claude (AI).
"""Boundary conditions and sources of the magnetostatic physics (Simulation.ms)."""
from __future__ import annotations
from typing import Callable
import numpy as np
from emsutil import Saveable
from ...selection import FaceSelection, DomainSelection
from ...geometry import GeoSurface, GeoVolume
from ...bc import BoundaryCondition, BoundaryConditionSet, BoundaryConditionError


class MSBoundaryConditionSet(BoundaryConditionSet):
    def __init__(self):
        """The boundary conditions and sources of the magnetostatic physics.

        Every exterior face of the model without a boundary condition is a magnetic insulation (n × A = 0,
        the magnetic flux does not cross it). Use MagneticSymmetry on a symmetry plane that the flux crosses at
        right angles.
        """
        super().__init__()
        self._initialized_with_defaults = True
        self.MagneticInsulation: type[MagneticInsulation] = self._construct_bc(MagneticInsulation)
        self.MagneticSymmetry: type[MagneticSymmetry] = self._construct_bc(MagneticSymmetry)
        self.Coil: type[Coil] = self._construct_bc(Coil)
        self.PermanentMagnet: type[PermanentMagnet] = self._construct_bc(PermanentMagnet)

    @property
    def coils(self) -> list[Coil]:
        """All coils in the order in which they were defined (the order of the inductance matrix)."""
        return self.oftype(Coil)

    @property
    def magnets(self) -> list[PermanentMagnet]:
        """All permanent magnets."""
        return self.oftype(PermanentMagnet)


# [Written by Claude]
class MagneticInsulation(BoundaryCondition, Saveable):
    _color: str = "#4a6fd1"
    _name: str = "MagneticInsulation"
    _texture: str = "tex1.png"
    dim: int = 2

    def __init__(self, face: FaceSelection | GeoSurface):
        """n × A = 0: the magnetic flux density is tangential to the face (B · n = 0).

        This is the default on all exterior faces. Assign it explicitly on interior faces (an ideal flux barrier).

        Args:
            face (FaceSelection | GeoSurface): The faces
        """
        super().__init__(face)


# [Written by Claude]
class MagneticSymmetry(BoundaryCondition, Saveable):
    _color: str = "#9bd14a"
    _name: str = "MagneticSymmetry"
    _texture: str = "tex1.png"
    dim: int = 2

    def __init__(self, face: FaceSelection | GeoSurface):
        """n × H = 0: the magnetic field is normal to the face (natural boundary condition).

        Use it on exterior faces that are symmetry planes which the flux crosses at right angles, for example the
        mid plane of a solenoid that is cut in half along its axis.

        Args:
            face (FaceSelection | GeoSurface): The exterior faces
        """
        super().__init__(face)


# [Written by Claude]
class Coil(BoundaryCondition, Saveable):
    _color: str = "#d18b4a"
    _name: str = "Coil"
    _texture: str = "tex2.png"
    dim: int = 3

    def __init__(
        self,
        domain: DomainSelection | GeoVolume,
        current: float = 1.0,
        turns: int = 1,
        terminal_in: FaceSelection | GeoSurface | None = None,
        terminal_out: FaceSelection | GeoSurface | None = None,
        axis_origin: tuple[float, float, float] | None = None,
        axis_direction: tuple[float, float, float] | None = None,
        current_density: Callable | None = None,
        name: str | None = None,
    ):
        """A coil: a volume that carries a DC current.

        The coil volume is modelled as a homogenised winding: `turns` turns, each carrying `current` Amperes, so
        the total current through a cross section is turns · current. The current distribution follows from one
        of three ways (give exactly one):

        - terminal_in and terminal_out: two faces of the coil (on the model boundary). The current density is the
          DC conduction solution in the coil volume between them, as in a straight or bent conductor or a coil
          whose leads leave the model.
        - axis_origin and axis_direction: a closed winding around this axis. The current density is azimuthal
          (right hand rule around the axis direction) and uniform over the winding cross section.
        - current_density: a callable (x, y, z) -> (Jx, Jy, Jz) with the current density in A/m² for 1 A and
          1 turn. It is multiplied by turns · current.

        Args:
            domain (DomainSelection | GeoVolume): The coil volume
            current (float, optional): The current per turn in A. Defaults to 1.0.
            turns (int, optional): The number of turns. Defaults to 1.
            terminal_in (FaceSelection | GeoSurface | None, optional): The face where the current enters.
            terminal_out (FaceSelection | GeoSurface | None, optional): The face where the current leaves.
            axis_origin (tuple[float, float, float] | None, optional): A point on the winding axis.
            axis_direction (tuple[float, float, float] | None, optional): The direction of the winding axis.
            current_density (Callable | None, optional): The current density function for 1 A and 1 turn.
            name (str | None, optional): The name of the coil in the results. Defaults to Coil<n>.
        """
        super().__init__(domain)
        modes = [terminal_in is not None or terminal_out is not None, axis_direction is not None,
                 current_density is not None]
        if sum(modes) != 1:
            raise BoundaryConditionError(
                "A Coil needs exactly one of: terminal_in and terminal_out, axis_origin and axis_direction, "
                "or current_density.")
        if modes[0] and (terminal_in is None or terminal_out is None):
            raise BoundaryConditionError("A Coil with terminals needs both terminal_in and terminal_out.")
        if isinstance(terminal_in, GeoSurface):
            terminal_in = terminal_in.selection
        if isinstance(terminal_out, GeoSurface):
            terminal_out = terminal_out.selection
        self.current: float = float(current)
        self.turns: int = turns
        self.terminal_in: FaceSelection | None = terminal_in
        self.terminal_out: FaceSelection | None = terminal_out
        self.axis_origin: np.ndarray | None = None if axis_direction is None else np.array(
            axis_origin if axis_origin is not None else (0.0, 0.0, 0.0), dtype=np.float64)
        self.axis_direction: np.ndarray | None = None if axis_direction is None else (
            np.array(axis_direction, dtype=np.float64) / np.linalg.norm(axis_direction))
        self.current_density: Callable | None = current_density
        self.name: str | None = name

    @property
    def mode(self) -> str:
        """'terminals', 'axis' or 'function'."""
        if self.terminal_in is not None:
            return "terminals"
        if self.axis_direction is not None:
            return "axis"
        return "function"

    @property
    def ampere_turns(self) -> float:
        """The total current through a cross section of the winding (turns · current) in A."""
        return self.turns * self.current


# [Written by Claude]
class PermanentMagnet(BoundaryCondition, Saveable):
    _color: str = "#c94ad1"
    _name: str = "PermanentMagnet"
    _texture: str = "tex2.png"
    dim: int = 3

    def __init__(self, domain: DomainSelection | GeoVolume, remanence: tuple[float, float, float]):
        """A permanent magnet with the linear law B = μ0 μr H + Br.

        The recoil permeability μr is the permeability of the material of the volume (about 1.05 for NdFeB).

        Args:
            domain (DomainSelection | GeoVolume): The magnet volume
            remanence (tuple[float, float, float]): The remanent flux density vector Br in Tesla
        """
        super().__init__(domain)
        self.remanence: np.ndarray = np.array(remanence, dtype=np.float64)
