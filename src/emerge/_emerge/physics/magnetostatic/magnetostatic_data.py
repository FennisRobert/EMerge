# [Written by Claude] All code in this module was written by Claude (AI).
"""Result containers of the magnetostatic physics (Simulation.ms)."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal
import numpy as np
from loguru import logger
from emsutil import DataStructure, Saveable
from emsutil.emdata import FieldPlotData
from ...simulation_data import BaseDataset, DataContainer
from ...elements.femdata import FEMBasis
from ...mesh3d import Mesh3D
from ...const import MU0


class MSData(Saveable):
    field: BaseDataset[MSField, None]

    def __init__(self):
        """Container for all magnetostatic results (field data and solver reports)."""
        self.field = BaseDataset[MSField, None](MSField, None, None)
        self.sim: DataContainer = DataContainer()

    def merge_with(self, *others: MSData) -> MSData:
        """Merges this dataset with other datasets."""
        self.sim.merge_with(*[other.sim for other in others])
        self.field.merge_with(*[other.field for other in others])
        return self

    def setreport(self, report, **vars):
        """Store the solver report for a set of simulation parameters."""
        self.sim.new(**vars)["report"] = report


@dataclass
class BField:
    """The magnetic fields at a set of points.

    Args:
        Bx, By, Bz (np.ndarray): The magnetic flux density in T
        Hx, Hy, Hz (np.ndarray): The magnetic field in A/m
        Ax, Ay, Az (np.ndarray): The magnetic vector potential in Wb/m
        x, y, z (np.ndarray): The coordinates
        ur (np.ndarray): The relative permeability (xx component)
    """
    Bx: np.ndarray
    By: np.ndarray
    Bz: np.ndarray
    Hx: np.ndarray
    Hy: np.ndarray
    Hz: np.ndarray
    Ax: np.ndarray
    Ay: np.ndarray
    Az: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    ur: np.ndarray
    structure: DataStructure = field(default=DataStructure.NONE)
    aux: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def B(self) -> np.ndarray:
        """The (3, ...) magnetic flux density in T."""
        return np.array([self.Bx, self.By, self.Bz])

    @property
    def H(self) -> np.ndarray:
        """The (3, ...) magnetic field in A/m."""
        return np.array([self.Hx, self.Hy, self.Hz])

    @property
    def A(self) -> np.ndarray:
        """The (3, ...) magnetic vector potential in Wb/m."""
        return np.array([self.Ax, self.Ay, self.Az])

    @property
    def normB(self) -> np.ndarray:
        """|B| in T."""
        return np.sqrt(self.Bx**2 + self.By**2 + self.Bz**2)

    @property
    def normH(self) -> np.ndarray:
        """|H| in A/m."""
        return np.sqrt(self.Hx**2 + self.Hy**2 + self.Hz**2)

    @property
    def normA(self) -> np.ndarray:
        """|A| in Wb/m."""
        return np.sqrt(self.Ax**2 + self.Ay**2 + self.Az**2)

    def vector(self, field: Literal["B", "H", "A"]) -> FieldPlotData:
        """The data for a vector plot.

        Args:
            field (Literal["B", "H", "A"]): The vector field

        Returns:
            FieldPlotData: The plot data
        """
        vx, vy, vz = getattr(self, field)
        return FieldPlotData(x=self.x, y=self.y, z=self.z, vx=vx, vy=vy, vz=vz, structure=self.structure,
                             name=field)

    def scalar(self, field: Literal["normB", "normH", "normA", "Bx", "By", "Bz", "Hx", "Hy", "Hz", "Ax", "Ay", "Az"]
               ) -> FieldPlotData:
        """The data for a scalar plot.

        Args:
            field (str): The scalar quantity, for example 'normB' or 'Bz'

        Returns:
            FieldPlotData: The plot data
        """
        F = self.aux[field] if field in self.aux else getattr(self, field)
        return FieldPlotData(x=self.x, y=self.y, z=self.z, F=F, structure=self.structure, name=field)


class MSField(Saveable):
    def __init__(self):
        """The magnetostatic solution of one parameter point.

        Attributes:
            A (np.ndarray): The vector potential coefficients of the total field (all coils at their currents and
                all magnets)
            A_coils (np.ndarray): (n_field, n_coils) coefficients of every coil alone at 1 A per turn
            A_magnets (np.ndarray | None): coefficients of all magnets alone (no coil currents)
            coil_names (list[str]): The coil names, in the order of the inductance matrix
            currents (np.ndarray): The current per turn of every coil in A
            L (np.ndarray): The inductance matrix in H (coil terminals, so including the turns)
            psi_magnets (np.ndarray): The flux linkage of every coil caused by the magnets in Wb
            R_dc (np.ndarray): The DC resistance of every coil in Ohm (NaN without conductivity)
        """
        self.A: np.ndarray = None
        self.A_coils: np.ndarray = None
        self.A_magnets: np.ndarray | None = None
        self.basis: FEMBasis = None
        self.coil_names: list[str] = []
        self.currents: np.ndarray = np.zeros((0,))
        self.L: np.ndarray = np.zeros((0, 0))
        self.psi_magnets: np.ndarray = np.zeros((0,))
        self.R_dc: np.ndarray = np.zeros((0,))
        self._ur: np.ndarray = None  # (3, 3, n_tets) real relative permeability
        self._br: np.ndarray = None  # (3, n_tets) remanence in T

    @property
    def mesh(self) -> Mesh3D:
        """The mesh of this solution."""
        return self.basis.mesh

    @property
    def flux_linkage(self) -> np.ndarray:
        """The flux linkage of every coil in Wb: L · I + the part of the magnets."""
        return self.L @ self.currents + self.psi_magnets

    @property
    def energy(self) -> float:
        """The magnetic energy ½ Iᵀ L I of the coil currents in J (without the magnets' own energy)."""
        return 0.5 * float(self.currents @ self.L @ self.currents)

    def inductance(self, coil_1: int | str = 0, coil_2: int | str | None = None) -> float:
        """An entry of the inductance matrix in H.

        Args:
            coil_1 (int | str, optional): The index or name of the first coil. Defaults to 0.
            coil_2 (int | str | None, optional): The index or name of the second coil. Defaults to coil_1
                (self inductance).

        Returns:
            float: The (mutual) inductance in H
        """
        def idx(c):
            return self.coil_names.index(c) if isinstance(c, str) else c
        i = idx(coil_1)
        j = i if coil_2 is None else idx(coil_2)
        return float(self.L[i, j])

    def interpolate(self, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, usenan: bool = True) -> BField:
        """Interpolate the total field at the given coordinates.

        Args:
            xs, ys, zs (np.ndarray): The coordinates
            usenan (bool, optional): NaN outside the mesh (otherwise zero). Defaults to True.

        Returns:
            BField: The fields at the points
        """
        if isinstance(xs, (float, int)):
            xs, ys, zs = np.array([xs]), np.array([ys]), np.array([zs])
        xs, ys, zs = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), np.asarray(zs, dtype=np.float64)
        shp = xs.shape
        xf, yf, zf = xs.flatten(), ys.flatten(), zs.flatten()
        logger.info(f"Interpolating {xf.shape[0]} field points.")
        sol = self.A.astype(np.complex128)
        tet_mapping = self.basis.interpolate_index(xf, yf, zf, None)
        Ax, Ay, Az = self.basis.interpolate(sol, xf, yf, zf, tet_mapping, usenan=usenan)
        ones = np.ones((self.mesh.n_tets,), dtype=np.complex128)
        Bx, By, Bz = self.basis.interpolate_curl(sol, xf, yf, zf, ones, tet_mapping, usenan=usenan)
        B = np.array([Bx.real, By.real, Bz.real])
        inside = tet_mapping >= 0
        tm = np.where(inside, tet_mapping, 0)
        uinv = np.linalg.inv(np.moveaxis(self._ur[:, :, tm], 2, 0))  # (N, 3, 3)
        Br = self._br[:, tm].T  # (N, 3)
        H = np.einsum("nij,nj->ni", uinv, B.T - Br).T / MU0
        H[:, ~inside] = np.nan if usenan else 0.0
        ur = np.where(inside, self._ur[0, 0, tm], np.nan if usenan else 0.0)
        r = lambda a: np.asarray(a).real.reshape(shp)  # noqa: E731
        return BField(r(B[0]), r(B[1]), r(B[2]), r(H[0]), r(H[1]), r(H[2]), r(Ax), r(Ay), r(Az), xs, ys, zs, r(ur))

    def grid(self, ds: float | None = None, N: int = 10_000, usenan: bool = True,
             x_range: tuple[float, float] | None = None, y_range: tuple[float, float] | None = None,
             z_range: tuple[float, float] | None = None) -> BField:
        """Interpolate the fields on a uniform grid.

        Args:
            ds (float | None, optional): The grid step. Defaults to None (uses N).
            N (int, optional): The approximate number of points. Defaults to 10,000.
            usenan (bool, optional): NaN outside the mesh. Defaults to True.
            x_range, y_range, z_range (tuple[float, float] | None, optional): The ranges. Defaults to the mesh bounds.

        Returns:
            BField: The fields on the grid
        """
        xb, yb, zb = self.basis.bounds
        xb = x_range or xb
        yb = y_range or yb
        zb = z_range or zb
        DX, DY, DZ = xb[1] - xb[0], yb[1] - yb[0], zb[1] - zb[0]
        if ds is None:
            ds = ((DX * DY * DZ) / N) ** (1 / 3)
        X, Y, Z = np.meshgrid(np.linspace(xb[0], xb[1], int(DX / ds) + 1), np.linspace(yb[0], yb[1], int(DY / ds) + 1),
                              np.linspace(zb[0], zb[1], int(DZ / ds) + 1))
        f = self.interpolate(X, Y, Z, usenan=usenan)
        f.structure = DataStructure.GRID3D
        return f
