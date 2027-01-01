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
from ...simulation_data import BaseDataset, DataContainer
from ...elements.femdata import FEMBasis
from dataclasses import dataclass
import numpy as np
from typing import Literal, Callable, TYPE_CHECKING
from loguru import logger
from .adaptive_freq import SparamModel
from .adaptive_sweep import RationalModel
from ...cs import Axis, _parse_axis
from ...selection import FaceSelection, DomainSelection
from ...geometry import GeoSurface
from ...mesh3d import Mesh3D, SurfaceMesh, _MISSING_ID
from ...const import MU0
from ...coord import Line
from emsutil.emdata import EHField, EHFieldFF, DataStructure
from ...file import Saveable
from .bcs import background_field as bf
from .bcs import LumpedElement

if TYPE_CHECKING:
    from .adaptive_mesh import FaceResidualData

EMField = Literal[
    "er",
    "ur",
    "freq",
    "k0",
    "_Spdata",
    "_Spmapping",
    "_field",
    "_basis",
    "Nports",
    "Ex",
    "Ey",
    "Ez",
    "Hx",
    "Hy",
    "Hz",
    "mode",
    "beta",
]


def _validate_selection(selection: FaceSelection | DomainSelection):
    if not selection.tags:
        raise ValueError(f'Selection {selection} has no tags.')
    
def arc_on_plane(ref_dir, normal, angle_range_deg, num_points=100):
    """
    Generate theta/phi coordinates of an arc on a plane.

    Parameters
    ----------
    ref_dir : tuple (dx, dy, dz)
        Reference direction (angle zero) lying in the plane.
    normal : tuple (nx, ny, nz)
        Plane normal vector.
    angle_range_deg : tuple (deg_start, deg_end)
        Start and end angle of the arc in degrees.
    num_points : int
        Number of points along the arc.

    Returns
    -------
    theta : ndarray
        Array of theta angles (radians).
    phi : ndarray
        Array of phi angles (radians).
    """
    d = np.array(ref_dir, dtype=float)
    n = np.array(normal, dtype=float)

    # Normalize normal
    n = n / np.linalg.norm(n)

    # Project d into the plane
    d_proj = d - np.dot(d, n) * n
    if np.linalg.norm(d_proj) < 1e-12:
        raise ValueError("Reference direction is parallel to the normal vector.")

    e1 = d_proj / np.linalg.norm(d_proj)
    e2 = np.cross(n, e1)

    # Generate angles along the arc
    angles_deg = np.linspace(angle_range_deg[0], angle_range_deg[1], num_points)
    angles_rad = np.deg2rad(angles_deg)

    # Create unit vectors along the arc
    vectors = np.outer(np.cos(angles_rad), e1) + np.outer(np.sin(angles_rad), e2)

    # Convert to spherical angles
    ux, uy, uz = vectors[:, 0], vectors[:, 1], vectors[:, 2]

    theta = np.arccos(uz)  # theta = arcsin(z)
    phi = np.arctan2(uy, ux)  # phi = atan2(y, x)

    return theta, phi


def renormalise_s(
    S: np.ndarray,
    Zn: np.ndarray | float | complex,
    Z0: np.ndarray | float | complex = 50,
) -> np.ndarray:
    """
    Renormalise S-parameters to a new reference impedance.

    Implements the renormalisation formula based on power wave theory from:
    K. Kurokawa, "Power Waves and the Scattering Matrix,"
    IEEE MTT, vol. 13, no. 2, pp. 194-202, March 1965

    Parameters
    ----------
    S : np.ndarray
        S-parameters with shape (M, N, N) where M is number of frequency points
        and N is number of ports
    Zn : np.ndarray | float | complex
        Original reference impedance(s). Can be:
        - scalar: same impedance for all ports and frequencies
        - 1D array with shape (N,): different impedance per port (same for all frequencies)
        - 1D array with shape (M,): different impedance per frequency (same for all ports)
          Note: When M == N, 1D arrays are ambiguous and not allowed. Use 2D arrays instead.
        - 2D array with shape (M, N): different impedance per frequency and port
    Z0 : np.ndarray | float | complex
        New reference impedance(s). Same shape options as Zn.
        Default is 50.

    Returns
    -------
    np.ndarray
        Renormalised S-parameters with same shape as input S
    """
    # Input validation
    S = np.asarray(S, dtype=complex)

    N = S.shape[1]
    if S.shape[1:3] != (N, N):
        raise ValueError("S must have shape (M, N, N) with same N on both axes")

    M = S.shape[0]

    # Broadcast Zn to shape (M, N)
    Zn = np.asarray(Zn, dtype=complex)
    if Zn.ndim == 0:  # scalar
        Zn = np.full((M, N), Zn)
    elif Zn.ndim == 1:
        if M == N:
            raise ValueError(
                f"When M == N ({M}), 1D Zn arrays are ambiguous. "
                f"Use a 2D array with shape ({M}, {N}) instead."
            )
        elif len(Zn) == N:  # 1D array with shape (N,) - per port
            Zn = np.tile(Zn, (M, 1))
        elif len(Zn) == M:  # 1D array with shape (M,) - per frequency
            Zn = np.tile(Zn.reshape(-1, 1), (1, N))
        else:
            raise ValueError(
                f"1D Zn must have length {N} (ports) or {M} (frequencies), "
                f"got length {len(Zn)}"
            )
    elif Zn.ndim == 2:
        if Zn.shape != (M, N):
            raise ValueError(f"2D Zn must have shape ({M}, {N}), got {Zn.shape}")
    else:
        raise ValueError(f"Zn must be scalar, 1D, or 2D array, got shape {Zn.shape}")

    # Broadcast Z0 to shape (M, N)
    Z0 = np.asarray(Z0, dtype=complex)
    if Z0.ndim == 0:  # scalar
        Z0 = np.full((M, N), Z0)
    elif Z0.ndim == 1:
        if M == N:
            raise ValueError(
                f"When M == N ({M}), 1D Z0 arrays are ambiguous. "
                f"Use a 2D array with shape ({M}, {N}) instead."
            )
        elif len(Z0) == N:  # 1D array with shape (N,) - per port
            Z0 = np.tile(Z0, (M, 1))
        elif len(Z0) == M:  # 1D array with shape (M,) - per frequency
            Z0 = np.tile(Z0.reshape(-1, 1), (1, N))
        else:
            raise ValueError(
                f"1D Z0 must have length {N} (ports) or {M} (frequencies), "
                f"got length {len(Z0)}"
            )
    elif Z0.ndim == 2:
        if Z0.shape != (M, N):
            raise ValueError(f"2D Z0 must have shape ({M}, {N}), got {Z0.shape}")
    else:
        raise ValueError(f"Z0 must be scalar, 1D, or 2D array, got shape {Z0.shape}")

    # Constant matrices
    I_N = np.eye(N, dtype=complex)
    S0 = np.empty_like(S)

    for k in range(M):
        # Extract data for this frequency point
        Znk = Zn[k, :]
        Z0k = Z0[k, :]
        Sk = S[k, :, :]

        # Diagonal matrices related to original reference impedance Zn
        # Fᵢ = 1 / (2 √|Re Zᵢ|)
        F = np.diag(0.5 / np.sqrt(np.abs(np.real(Znk))))
        # Gᵢ = Zᵢ
        G = np.diag(Znk)
        # same for target Z₀ for F' and G'
        Fp = np.diag(0.5 / np.sqrt(np.abs(np.real(Z0k))))
        Gp = np.diag(Z0k)

        # Renormalise S-parameters
        # Γ = (G' - G) (G' + G⁺)⁻¹
        Gamma = (Gp - G) @ np.linalg.inv(Gp + G.conj().T)
        # A = (F')⁻¹ F (I - Γ⁺)
        A = np.linalg.inv(Fp) @ F @ (I_N - Gamma.conj().T)
        # S' = A⁻¹ (S - Γ⁺) (I - Γ S)⁻¹ A⁺
        S0[k, :, :] = (
            np.linalg.inv(A)
            @ (Sk - Gamma.conj().T)
            @ np.linalg.inv(I_N - Gamma @ Sk)
            @ A.conj().T
        )

    return S0


# [Written by Claude]
def _embed_network(
    Sp: np.ndarray,
    Z0: np.ndarray,
    freq: np.ndarray | float,
    td,
    n_pos: list[int],
    m_pos: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Connect the network of a Touchstone file to the ports m_pos of the S-matrices Sp.

    Sp has the shape (..., N, N) with any leading axes (frequency, sweep parameters), Z0 the shape (..., N) and
    freq the shape (...). The file is renormalised from its reference impedance to the impedance of each
    port it connects to, because the S-parameters of the model are normalised to the port impedances.

    Returns:
        tuple[np.ndarray, np.ndarray]: The S-matrices of the ports n_pos with the shape (..., n, n) and the
            coupling from the incident waves at n_pos to the waves into the ports m_pos with the shape (..., m, n).
    """
    lead = Sp.shape[:-2]
    M = len(m_pos)
    f = np.broadcast_to(np.asarray(freq, dtype=float), lead).ravel()
    Zm = np.broadcast_to(np.asarray(Z0, dtype=np.complex128), lead + (Sp.shape[-1],))[..., m_pos].reshape(-1, M)
    if not np.all(np.isfinite(Zm)) or np.any(np.real(Zm) == 0):
        raise ValueError(
            "The ports to embed on need a reference impedance with a non-zero real part, got "
            f"{np.unique(Zm)}."
        )
    S_ext = td.interp_S(f)
    S_ext = renormalise_s(S_ext, td.refimp, Zm).reshape(lead + (M, M))

    S_nn = Sp[..., n_pos, :][..., n_pos]
    S_nm = Sp[..., n_pos, :][..., m_pos]
    S_mn = Sp[..., m_pos, :][..., n_pos]
    S_mm = Sp[..., m_pos, :][..., m_pos]

    term = np.linalg.inv(np.eye(M, dtype=np.complex128) - S_mm @ S_ext)
    coupling = S_ext @ term @ S_mn
    return S_nn + S_nm @ coupling, coupling


def generate_ndim(
    outer_data: dict[str, list[float]],
    inner_data: list[float],
    outer_labels: tuple[str, ...],
) -> tuple[np.ndarray, ...]:
    """
    Generates an N-dimensional grid of values from flattened data, and returns each axis array plus the grid.

    Parameters
    ----------
    outer_data : dict of {label: flat list of coordinates}
        Each key corresponds to one axis label, and the list contains coordinate values for each point.
    inner_data : list of float
        Flattened list of data values corresponding to each set of coordinates.
    outer_labels : tuple of str
        Order of axes (keys of outer_data) which defines the dimension order in the output array.

    Returns
    -------
    *axes : np.ndarray
        One 1D array for each axis, containing the sorted unique coordinates for that dimension,
        in the order specified by outer_labels.
    grid : np.ndarray
        N-dimensional array of shape (n1, n2, ..., nN), where ni is the number of unique
        values along the i-th axis. Missing points are filled with np.nan.
    """
    # Convert inner data to numpy array
    values = np.asarray(inner_data)

    # Determine unique sorted coordinates for each axis
    axes = [np.unique(np.asarray(outer_data[label])) for label in outer_labels]
    grid_shape = tuple(axis.size for axis in axes)

    # Initialize grid with NaNs
    grid = np.full(grid_shape, np.nan, dtype=values.dtype)

    # Build coordinate arrays for each axis
    coords = [np.asarray(outer_data[label]) for label in outer_labels]

    # Map coordinates to indices in the grid for each axis
    idxs = [np.searchsorted(axes[i], coords[i]) for i in range(len(axes))]

    # Assign values into the grid
    grid[tuple(idxs)] = values

    # Return each axis array followed by the grid
    return (*axes, grid)


@dataclass
class Sparam:
    """
    S-parameter matrix indexed by arbitrary port/mode labels (ints or floats).
    Internally stores a square numpy array; externally uses your mapping
    to translate (port1, port2) → (i, j).
    """

    def __init__(self, port_nrs: list[int | float]) -> None:
        # build label → index map
        self.map: dict[int | float, int] = {
            label: idx for idx, label in enumerate(port_nrs)
        }
        n = len(port_nrs)
        # zero‐initialize the S‐parameter matrix
        self.arry: np.ndarray = np.zeros((n, n), dtype=np.complex128)

    def get(self, port1: int | float, port2: int | float) -> complex:
        """
        Return the S-parameter S(port1, port2).
        Raises KeyError if either port1 or port2 is not in the mapping.
        """
        try:
            i = self.map[port1]
            j = self.map[port2]
        except KeyError as e:
            raise KeyError(f"Port/mode {e.args[0]!r} not found in mapping") from None
        return self.arry[i, j]

    def set(self, port1: int | float, port2: int | float, value: complex) -> None:
        """
        Set the S-parameter S(port1, port2) = value.
        Raises KeyError if either port1 or port2 is not in the mapping.
        """
        try:
            i = self.map[port1]
            j = self.map[port2]
        except KeyError as e:
            raise KeyError(f"Port/mode {e.args[0]!r} not found in mapping") from None
        self.arry[i, j] = value

    # allow S(param1, param2) → complex, as before
    def __call__(self, port1: int | float, port2: int | float) -> complex:
        return self.get(port1, port2)

    # allow array‐style access: S[1, 1] → complex
    def __getitem__(self, key: tuple[int | float, int | float]) -> complex:
        port1, port2 = key
        return self.get(port1, port2)

    # allow array‐style setting: S[1, 2] = 0.3 + 0.1j
    def __setitem__(self, key: tuple[int | float, int | float], value: complex) -> None:
        port1, port2 = key
        self.set(port1, port2, value)


@dataclass
class PortProperties(Saveable):
    """The properties of a port mode at one frequency.

    Args:
        port_number (int, optional): The port number. Defaults to -1.
        k0 (float | None, optional): The free space propagation constant. Defaults to None.
        beta (float | None, optional): The propagation constant of the port mode. Defaults to None.
        Z0 (float | complex | None, optional): The port impedance. Defaults to None.
        Pout (float | None, optional): The port mode power. Defaults to None.
        mode_number (int, optional): The mode number. Defaults to 1.
        smat_index (int | float, optional): The S-matrix index of the port mode. Defaults to 1.
    """
    port_number: int = -1
    k0: float | None = None
    beta: float | None = None
    Z0: float | complex | None = None
    Pout: float | None = None
    mode_number: int = 1
    smat_index: int | float = 1


class MWData(Saveable):
    scalar: BaseDataset[MWScalar, MWScalarNdim]
    field: BaseDataset[MWField, None]

    def __init__(self):
        """Container for all microwave simulation results (scalar data, field data and solver reports)."""
        self.scalar = BaseDataset[MWScalar, MWScalarNdim](MWScalar, MWScalarNdim, True)
        self.field = BaseDataset[MWField, None](MWField, None, False)
        self.sim: DataContainer = DataContainer()

    def merge_with(self, *others: MWData) -> MWData:
        """Merges this dataset with other datasets

        Returns:
            MWData: the merged dataset
        """
        self.sim.merge_with(*[other.sim for other in others])
        self.scalar.merge_with(*[other.scalar for other in others])
        self.field.merge_with(*[other.field for other in others])
        return self

    def setreport(self, report, **vars):
        """Store the solver reports for a set of simulation parameters.

        Args:
            report (list[SolveReport]): The solver reports
            **vars: The simulation parameter values the reports belong to
        """
        self.sim.new(**vars).set_reports(report)

    def export_farfields(
        self,
        filename: str,
        face: FaceSelection | GeoSurface,
        thetas: np.ndarray,
        phis: np.ndarray,
        origin: tuple[float, float, float] | None = None,
        syms: list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None = None,
        precision: int = 4,
        frequencies: list[float] | None = None,
        **parameters,
    ) -> None:
        """Exports all farfield data to a file.

        Args:
            filename (str): The filename to export to
            face (FaceSelection | GeoSurface): The integration surface for the farfield calculation.
            thetas (np.ndarray): An optional array of theta angles
            phis (np.ndarray): An optional array of phi angles
            origin (tuple[float, float, float] | None, optional): An optional array for a radiation origin 
                used to determine the normal vectors of farfield boundaries if inside vs. outside 
                is not well defined. Defaults to None.
            syms (list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None, optional): E and H-plane symmetry planes where Ex is E-symmetry in x=0. Defaults to None.
            precision (int, optional): The number of decimals for the output file. Defaults to 4.
            frequencies (list[float] | None, optional): The frequencies to pick for the output. Defaults to None.
        """
        from emsutil.inexport.ffdata import export_ffdata

        if frequencies is None:
            frequencies = self.scalar.axis("freq")

        ffsets = []
        freq_data = []
        for freq in frequencies:
            field = self.field.find(freq=freq, **parameters)
            freq_data.append(field.freq)
            ffsets.append(field.farfield_3d(face, thetas, phis, origin, syms))

        export_ffdata(
            filename, thetas, phis, np.array(freq_data), ffsets, precision=precision
        )


class _EHSign(Saveable):
    """A small class to manage the sign of field components when computing the far-field with Stratton-Chu"""

    def __init__(self):
        self.Ex = 1
        self.Ey = 1
        self.Ez = 1
        self.Hx = 1
        self.Hy = 1
        self.Hz = 1

    def fE(self):
        self.Ex = -1 * self.Ex
        self.Ey = -1 * self.Ey
        self.Ez = -1 * self.Ez

    def fH(self):
        self.Hx = -1 * self.Hx
        self.Hy = -1 * self.Hy
        self.Hz = -1 * self.Hz

    def fX(self):
        self.Ex = -1 * self.Ex
        self.Hx = -1 * self.Hx

    def fY(self):
        self.Ey = -1 * self.Ey
        self.Hy = -1 * self.Hy

    def fZ(self):
        self.Ez = -1 * self.Ez
        self.Hz = -1 * self.Hz

    def apply(self, symmetry: str):
        f, c = symmetry
        if f == "E":
            self.fE()
        elif f == "H":
            self.fH()

        if c == "x":
            self.fX()
        elif c == "y":
            self.fY()
        elif c == "z":
            self.fZ()

    def flip_field(self, E: tuple, H: tuple):
        Ex, Ey, Ez = E
        Hx, Hy, Hz = H
        return (Ex * self.Ex, Ey * self.Ey, Ez * self.Ez), (
            Hx * self.Hx,
            Hy * self.Hy,
            Hz * self.Hz,
        )


def _symmetry_factor(syms: list[str]) -> float:
    """The field scale factor of a model mirrored in len(syms) symmetry planes (normalizes the total input power)."""
    return (0.5 ** len(syms)) ** 0.5


def _mirrored_sources(surface: SurfaceMesh, ehfield: EHField, syms: list[str]):
    """Yield the (surface, E, H) of every mirror image of the integration surface for the given symmetry planes."""
    if len(syms) == 1:
        flip_sets = ((syms[0],),)
    elif len(syms) == 2:
        s1, s2 = syms
        flip_sets = ((s1,), (s2,), (s1, s2))
    elif len(syms) == 3:
        s1, s2, s3 = syms
        flip_sets = ((s1,), (s2,), (s3,), (s1, s2), (s1, s3), (s2, s3), (s1, s2, s3))
    else:
        flip_sets = ()

    for flips in flip_sets:
        surf = surface.copy()
        ehf = _EHSign()
        Ef, Hf = ehfield.E.copy(), ehfield.H.copy()
        for flip in flips:
            ehf.apply(flip)
            surf.flip(flip[1])
        Ef, Hf = ehf.flip_field(Ef, Hf)
        yield surf, np.array(Ef), np.array(Hf)


class MWField(Saveable):
    def __init__(self):
        """The field solution of a single frequency (and parameter) point."""
        self._der: np.ndarray = None
        self._dur: np.ndarray = None
        self._dsig: np.ndarray = None
        self.freq: float = None
        self.Q: float = None
        self.basis: FEMBasis = None
        self._fields: dict[int | int, np.ndarray] = dict()
        self._mode_field: np.ndarray = None
        self.excitation: dict[int | float, complex] = dict()
        self.Nports: int = None
        self.port_modes: list[PortProperties] = []
        self.background_fields: list[bf.BackgroundField] = []
        self.Ex: np.ndarray = None
        self.Ey: np.ndarray = None
        self.Ez: np.ndarray = None
        self.Hx: np.ndarray = None
        self.Hy: np.ndarray = None
        self.Hz: np.ndarray = None
        self.er: np.ndarray = None
        self.ur: np.ndarray = None
        self.sig: np.ndarray = None

        self._rel: bool = False
        self._Sp: np.ndarray | None = None
        self._Texcite: np.ndarray = 1.0
        self._silent: bool = False
        self.vars: dict[str, float | complex] = dict()

        # Ports embedded via embed_external_component are marked inactive
        # here rather than removed -- the port list, _Sp, and _Texcite
        # always keep their original full size, so port labels are
        # permanent and never need renumbering or remapping.
        self._active_ports: set[int | float] | None = None
        self._cache_surface = None
        self._cache_mapping: bool = False
        self._mapping: np.ndarray | None = None
        self._bstags = None
        self._bssurf = None

    def add_port_properties(
        self,
        port_number: int,
        mode_number: int,
        smat_index: int | float,
        k0: float,
        beta: float,
        Z0: float | complex | None,
        Pout: float,
    ) -> None:
        """Store the properties of a port mode of this solution.

        Args:
            port_number (int): The port number
            mode_number (int): The mode number
            smat_index (int | float): The S-matrix index of the port mode
            k0 (float): The free space propagation constant
            beta (float): The propagation constant of the port mode
            Z0 (float | complex | None): The port impedance
            Pout (float): The port mode power
        """
        self.port_modes.append(
            PortProperties(
                port_number=port_number,
                mode_number=mode_number,
                smat_index=smat_index,
                k0=k0,
                beta=beta,
                Z0=Z0,
                Pout=Pout,
            )
        )

    def add_field_properties(self, field: bf.BackgroundField):
        """Store a background field used in this solution.

        Args:
            field (bf.BackgroundField): The background field
        """
        self.background_fields.append(field)

    @property
    def mesh(self) -> Mesh3D:
        """The mesh of this solution."""
        return self.basis.mesh

    @property
    def cache(self) -> MWField:
        """This field, with the interpolation point mapping cached for the next evaluations."""
        self._cache_mapping = True
        return self
    
    @property
    def k0(self) -> float:
        """The free space propagation constant of this solution."""
        return self.freq * 2 * np.pi / 299792458

    @property
    def _field(self) -> np.ndarray:
        if self._mode_field is not None:
            return self._mode_field
        
        if not isinstance(self._Texcite, np.ndarray):
            self._Texcite = np.eye(len(self.port_modes), dtype=np.complex128)
        if len(self.port_modes) > 0:
            avec = np.array([self.excitation[i.smat_index] for i in self.port_modes])
            avec = self._Texcite @ avec
            return sum(
                [
                    avec[i] * self._fields[mode.smat_index]
                    for i, mode in enumerate(self.port_modes)
                ]
            )  # type: ignore

        elif len(self.background_fields) > 0:
            return sum(
                [
                    self.excitation[mode] * self._fields[mode]
                    for mode in self.background_fields if self.excitation[mode] != 0.0
                ]
            )


    # [Written by Claude]
    @property
    def incident_power(self) -> float:
        """The power incident on the ports for the current excitation (W): the sum of |c|² P of all excited ports.

        The field of a port at excitation coefficient c carries |c|² times its port power P. This is the reference
        of the (realized) gain of a far field. Fields without port excitation (background fields) give 1.
        """
        if self._mode_field is not None or len(self.port_modes) == 0:
            return 1.0
        total = 0.0
        for pm in self.port_modes:
            coeff = self.excitation.get(pm.smat_index, 0.0)
            total += abs(coeff) ** 2 * (1.0 if pm.Pout is None else float(pm.Pout))
        return total if total > 0 else 1.0

    # [Written by Claude]
    def _ffield(self, E, H, theta, phi, Ptot, **kwargs) -> EHFieldFF:
        """An EHFieldFF with the incident power of the excitation as the reference of its gain."""
        ff = EHFieldFF(E, H, theta, phi, Ptot, **kwargs)
        ff.Pinc = self.incident_power
        return ff

    @property
    def relative(self) -> MWField:
        """ Returns the same MWField object but with the relative flag turned on
        so that all fields are the relative field instead of the total field.
        """
        self._rel = True
        return self

    def backE(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Compute the background E-field at the provided coordinates.

        Args:
            x (np.ndarray): An array of X-coordinates
            y (np.ndarray): An array of Y-coordinates
            z (np.ndarray): An array of Z-coordinates
            mask (np.ndarray): A binary mask array that tells this funtion on which coordinates to evaluate the field.

        Returns:
            np.ndarray: The (3, N) background E-field, NaN outside the mask
        """
        out = np.zeros((3, x.shape[0]), dtype=np.complex128)
        out[:, ~mask] = np.nan
        for field in self.background_fields:
            out[:, mask] += self.excitation[field] * field.E(x, y, z)[:, mask]
        return out

    def backH(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Compute the background H-field at the provided coordinates.

        Args:
            x (np.ndarray): An array of X-coordinates
            y (np.ndarray): An array of Y-coordinates
            z (np.ndarray): An array of Z-coordinates
            mask (np.ndarray): A binary mask array that tells this funtion on which coordinates to evaluate the field.

        Returns:
            np.ndarray: The (3, N) background H-field, NaN outside the mask
        """
        out = np.zeros((3, x.shape[0]), dtype=np.complex128)
        out[:, ~mask] = np.nan
        for field in self.background_fields:
            out[:, mask] += self.excitation[field] * field.H(x, y, z)[:, mask]
        return out

    def set_field_vector(self) -> None:
        """Defines the default excitation coefficients for the current dataset as an excitation of only the first
        port mode."""
        # Freq sweep with ports. [Written by Claude] The S-matrix index, not the port number: for a port with several
        # modes the port number (1) is no field, its modes are (1.1, 1.2, ...).
        if len(self.port_modes) > 0:
            self.excite_port(self.port_modes[0].smat_index)
        elif len(self.background_fields) > 0:
            self.set_backgroundfield(self.background_fields[0])

    def excite_port(
        self, number: int | float, excitation: complex = 1.0 + 0.0j
    ) -> None:
        """Excite a single port provided by a given port number

        For a port with several modes, give the S-matrix index of the mode, e.g. excite_port(1.2) for the second
        mode of port 1.

        Args:
            number (int | float): The port number (S-matrix index) to excite
            excitation (complex, optional): The port excitation. Defaults to 1.0 + 0.0j

        Raises:
            KeyError: If this field has no port (mode) with this number
        """
        # [Written by Claude] An unknown number used to give a zero field
        if number not in self._fields:
            indices = [pm.smat_index for pm in self.port_modes]
            modes = [pm.smat_index for pm in self.port_modes if pm.port_number == number]
            hint = f" Port {number} has the modes {modes}, e.g. excite_port({modes[0]})." if modes else ""
            raise KeyError(f"There is no port mode {number} in this field.{hint} Port modes: {indices}.")
        if self._active_ports is not None and number not in self._active_ports:
            raise KeyError(
                f"Port {number} has been embedded via embed_external_component "
                f"and can no longer be excited directly. Active ports: "
                f"{sorted(self._active_ports)}."
            )
        self.excitation = {key: 0.0 for key in self._fields.keys()}
        self.excitation[number] = excitation

    def set_excitations(self, *excitations: complex) -> None:
        """Set bulk port excitations by an ordered array of excitation coefficients.

        Args:
            *excitations (complex): The excitation coefficient of each port, in port order.
        """
        self.excitation = {key: 0.0 for key in self._fields.keys()}
        for imode, coeff in enumerate(excitations):
            self.excitation[self.port_modes[imode].smat_index] = coeff

    def set_backgroundfield(self, bf) -> None:
        """Activate a specific background field

        Args:
            bf (BackgroundField): The background field to excite (all others are switched off)
        """
        self.excitation = {key: 0.0 for key in self._fields.keys()}
        self.excitation[bf] = 1.0

    def combine_ports(self, p1: int, p2: int) -> MWField:
        """Combines ports p1 and p2 into a differential and common mode port respectively.

        The p1 index becomes the differential mode port
        The p2 index becomes the common mode port

        Args:
            p1 (int): The first port number
            p2 (int): The second port number

        Returns:
            MWField: This field object (for method chaining)
        """

        fp1 = self._fields[p1]
        fp2 = self._fields[p2]

        self._fields[p1] = (fp1 - fp2) / np.sqrt(2)
        self._fields[p2] = (fp1 + fp2) / np.sqrt(2)
        return self

    def interpolate(
        self, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, usenan: bool = True, mapping: np.ndarray | None = None
    ) -> EHField:
        """Interpolate the dataset in the provided xs, ys, zs values

        Args:
            xs (np.ndarray): The X-coordinates
            ys (np.ndarray): The Y-coordinates
            zs (np.ndarray): The Z-coordinates
            usenan (bool, optional): Return NaN for points outside the mesh (otherwise zero). Defaults to True.
            mapping (np.ndarray | None, optional): A precomputed point to tetrahedron mapping. Defaults to None.

        Returns:
            EHField: The field at the provided coordinates
        """
        # fmt: off
        if isinstance(xs, (float, int, complex)):
            xs = np.array([xs,])
            ys = np.array([ys,])
            zs = np.array([zs,])

        shp = xs.shape
        xf = xs.flatten()
        yf = ys.flatten()
        zf = zs.flatten()

        constants = 1 / (-1j * 2 * np.pi * self.freq * (self._dur * MU0))

        if not self._silent:
            logger.info(f"Interpolating {xf.shape[0]} field points")
        logger.debug('Finding tet_mapping')

        if mapping is None:
            if self._cache_mapping:
                if self._mapping is None:
                    self._mapping = self.basis.interpolate_index(
                        xf, yf, zf, usenan=usenan
                    )
                mapping = self._mapping
            else:
                mapping = self.basis.interpolate_index(
                        xf, yf, zf, usenan=usenan
                    )
                
        logger.debug("Index Interpolation complete")
        Ex, Ey, Ez = self.basis.interpolate(
            self._field, xf, yf, zf, mapping, usenan=usenan
        )
        logger.debug("E Interpolation complete")

        Hx, Hy, Hz = self.basis.interpolate_curl(
            self._field, xf, yf, zf, constants, mapping, usenan=usenan
        )
        logger.debug("H Interpolation complete")

        mask = ~np.isnan(Ex)
        if self._rel:
            Eb = self.backE(xf, yf, zf, mask)
            Ex = Ex - Eb[0, :]
            Ey = Ey - Eb[1, :]
            Ez = Ez - Eb[2, :]

        self.Ex = Ex.reshape(shp)
        self.Ey = Ey.reshape(shp)
        self.Ez = Ez.reshape(shp)

        if self._rel:
            Hb = self.backH(xf, yf, zf, mask)
            Hx = Hx - Hb[0, :]
            Hy = Hy - Hb[1, :]
            Hz = Hz - Hb[2, :]

        self.er = self._der[mapping].reshape(shp)
        self.ur = self._dur[mapping].reshape(shp)
        self.sig = self._dsig[mapping].reshape(shp)

        self.Hx = Hx.reshape(shp)
        self.Hy = Hy.reshape(shp)
        self.Hz = Hz.reshape(shp)

        self._x = xs
        self._y = ys
        self._z = zs

        ehfield = EHField(
            _E=np.array([self.Ex, self.Ey, self.Ez]),
            _H=np.array([self.Hx, self.Hy, self.Hz]),
            x=xs,
            y=ys,
            z=zs,
            freq=self.freq,
            er=self.er,
            ur=self.ur,
            sig=self.sig,
        )
        self._rel = False
        return ehfield

    def _solution_quality(self, faces: "FaceResidualData") -> tuple[np.ndarray, np.ndarray]:
        """The error indicator and the longest edge of every tetrahedron, see compute_balanced_estimate."""
        from .adaptive_mesh import compute_balanced_estimate

        return compute_balanced_estimate(self, faces)

    def integrate(self, surface: FaceSelection, gqo: int = 4) -> EHField:
        """Interpolate the field at the Gauss quadrature points of a surface (deprecated, use int_surf).

        Args:
            surface (FaceSelection): The integration surface
            gqo (int, optional): The Gauss quadrature order. Defaults to 4.

        Returns:
            EHField: The field at the quadrature points, with the areas and weights in its aux data
        """
        from emr.mth import generate_int_data_tri
        from ...mth.integrals import gaus_quad_tri

        logger.warning("Use int_surf instead!")
        DPTS = gaus_quad_tri(gqo)
        tris = self.mesh.get_triangles(surface.tags)

        X, Y, Z, W, A, shape = generate_int_data_tri(
            self.mesh.nodes, self.mesh.tris[:, tris], DPTS
        )

        ehfield = self.interpolate(X, Y, Z, False)
        ehfield.aux["areas"] = A
        ehfield.aux["weights"] = W

        return ehfield

    def int_surf(
        self, surface: FaceSelection, argument: Callable, gqo: int = 4
    ) -> complex | np.ndarray:
        """Performs a surface integral of a quantity computed from the EM field.

        Args:
            surface (FaceSelection): The surface to integrate
            argument (Callable): A function that takes the interpolated EHField and returns the integrand (scalar (N,) or vector (3, N))
            gqo (int, optional): Gauss Quadrature order. Defaults to 4.

        Returns:
            complex | np.ndarray: The integral, a scalar or a vector (3,) for a vector integrand
        """
        from emr.mth import generate_int_data_tri
        from ...mth.integrals import gaus_quad_tri

        DPTS = gaus_quad_tri(gqo)
        tris = self.mesh.get_triangles(surface.tags)

        X, Y, Z, W, A, shape = generate_int_data_tri(
            self.mesh.nodes, self.mesh.tris[:, tris], DPTS
        )

        ehfield = self.interpolate(X, Y, Z, False)

        output = argument(ehfield)

        if len(output.shape) == 2:
            axis = 1
        else:
            axis = 0

        return np.sum(output * A * W, axis=axis)

    def int_vol(
        self, domain: DomainSelection, argument: Callable, gqo: int = 4
    ) -> complex | np.ndarray:
        """Performs a volume integral of a quantity computed from the EM field.

        Args:
            domain (DomainSelection): The domain to integrate
            argument (Callable): A function that takes the interpolated EHField and returns the integrand (scalar (N,) or vector (3, N))
            gqo (int, optional): Gauss Quadrature order. Defaults to 4.

        Returns:
            complex | np.ndarray: The integral, a scalar or a vector (3,) for a vector integrand
        """
        from ...mth.optimized import gaus_quad_tet
        from emr.mth import generate_int_data_tet
        # from ...mth.integrals import gaus_quad_tet

        DPTS = gaus_quad_tet(gqo)
        tets = self.mesh.get_tetrahedra(domain.tags)

        X, Y, Z, W, A, shape = generate_int_data_tet(
            self.mesh.nodes, self.mesh.tets[:, tets], DPTS
        )

        ehfield = self.interpolate(X, Y, Z, False)

        output = argument(ehfield)

        if len(output.shape) == 2:
            axis = 1
        else:
            axis = 0

        return np.sum(output * A * W, axis=axis)

    def int_line(
        self, line: Line | list[tuple[float, float, float]], argument: Callable
    ) -> complex:
        """Performs a line integral on the provided line with the an integral argument.

        Args:
            line (Line | list[tuple[float, float, float]]): Either an emerge.Line object or a list of points that define a discrete integration path.
            argument (Callable): a function that takes an EMfield and returns a scalar argument. Example lambda x: x.Ex

        Returns:
            complex: The line integral
        """
        if not isinstance(line, Line):
            x, y, z = zip(*line)
            line = Line(x, y, z)

        nint = self.interpolate(*line.cpoint)
        dx = np.append(line.dxs, line.dxs[-1])
        dy = np.append(line.dys, line.dys[-1])
        dz = np.append(line.dzs, line.dzs[-1])
        nint.dl = np.array([dx, dy, dz])
        nint.dlx = dx
        nint.dly = dy
        nint.dlz = dz

        return line._integrate(argument(nint))

    def int_lumped_element(
        self,
        lumped_element: LumpedElement,
        axis: Axis | tuple[float, float, float] | np.ndarray,
        quantity: Literal["E", "H", "S"] = "E",
    ) -> complex:
        """Performs a voltage integration of a lumped element.
        It needs an integration direction axis to work.

        Args:
            lumped_element (LumpedElement): The lumped element object.
            axis (Axis | tuple[float, float, float] | np.ndarray): The integration axis direction
            quantity (Literal["E", "H", "S"], optional): The field quantity to integrate along the axis. Defaults to "E".

        Returns:
            complex: The integral (voltage for "E") averaged over all integration lines
        """
        logger.debug(" - Finding Lumped Element integration points")
        field_axis = _parse_axis(axis).np

        points = self.mesh.get_nodes(lumped_element.tags)

        if points.size == 0:
            raise ValueError(
                f"The lumped port {LumpedElement} has no nodes associated with it"
            )

        xs = self.mesh.nodes[0, points]
        ys = self.mesh.nodes[1, points]
        zs = self.mesh.nodes[2, points]

        dotprod = xs * field_axis[0] + ys * field_axis[1] + zs * field_axis[2]

        start_id = np.argwhere(dotprod == np.min(dotprod)).flatten()

        xs = xs[start_id]
        ys = ys[start_id]
        zs = zs[start_id]

        voltages = []
        for x, y, z in zip(xs, ys, zs):
            start = np.array([x, y, z])
            end = start + field_axis * lumped_element.height
            line = Line.from_points(start, end, 51)
            logger.debug(f" - Integration Line {start} -> {end}.")
            V = line.line_integral(
                lambda x, y, z: getattr(self.interpolate(x, y, z), quantity)
            )
            voltages.append(V)
        return sum(voltages) / len(voltages)

    def boundary(self, selection: FaceSelection) -> EHField:
        """Interpolate the field on the node coordinates of the surface.

        Args:
            selection (FaceSelection): The surface

        Returns:
            EHField: The field on the surface nodes
        """
        boundary = self.mesh.boundary_surface(selection.tags)
        x = boundary.nodes[0, :]
        y = boundary.nodes[1, :]
        z = boundary.nodes[2, :]
        ehfield = self.interpolate(x, y, z, False)
        ehfield.aux["tris"] = boundary.tris
        ehfield.aux["boundary"] = True
        ehfield.structure = DataStructure.TRISURF
        return ehfield

    def current_boundary(
        self,
        selection: FaceSelection,
        eps: float = 1e-6,
        n_samples: int = 3,
    ) -> EHField:
        """Estimate surface current density on a boundary.

        Uses:
            Js = n x (H_plus - H_minus)

        evaluated at triangle centers using small offsets along the face normal.
        Triangle currents are projected onto the tangent plane and transferred
        to nodes using area-weighted averaging.

        Args:
            selection (FaceSelection): The boundary surface
            eps (float, optional): The offset distance along the face normal at which H is sampled on both sides. Defaults to 1e-6.
            n_samples (int, optional): The number of offsets (between 0.75 and 1.25 eps) averaged per side. Defaults to 3.

        Returns:
            EHField: The field with the estimated surface current density
        """
        _validate_selection(selection)
        boundary = self.mesh.boundary_surface(selection.tags)

        tris = boundary.tris
        nodes = boundary.nodes
        ns = boundary.normals.astype(float, copy=False)

        # Normalize face normals.
        nmag = np.linalg.norm(ns, axis=0)
        nmag[nmag == 0.0] = 1.0
        ns = ns / nmag[None, :]

        # Triangle vertices.
        p0 = nodes[:, tris[0, :]]
        p1 = nodes[:, tris[1, :]]
        p2 = nodes[:, tris[2, :]]

        # Triangle centers.
        cs = (p0 + p1 + p2) / 3.0

        # Triangle areas.
        cross = np.cross((p1 - p0).T, (p2 - p0).T).T
        areas = 0.5 * np.linalg.norm(cross, axis=0)

        # Estimate H jump. Averaging over several offsets usually gives
        # less noisy results than relying on one exact epsilon.
        dH = np.zeros((3, boundary.n_tris), dtype=np.complex128)

        offsets = eps * np.linspace(0.75, 1.25, n_samples)

        for offset in offsets:
            p_minus = cs - ns * offset
            p_plus = cs + ns * offset

            h_minus = self.interpolate(
                p_minus[0],
                p_minus[1],
                p_minus[2],
                False,
            )

            h_plus = self.interpolate(
                p_plus[0],
                p_plus[1],
                p_plus[2],
                False,
            )

            dH += np.vstack(
                (
                    h_plus.Hx - h_minus.Hx,
                    h_plus.Hy - h_minus.Hy,
                    h_plus.Hz - h_minus.Hz,
                )
            )

        dH /= len(offsets)

        # Js = n x ΔH
        Jst = np.cross(ns.T, dH.T).T

        # Numerical cleanup: Js should be purely tangential.
        normal_component = np.sum(Jst * ns, axis=0)
        Jst -= ns * normal_component[None, :]

        # Transfer triangle values to nodes using area-weighted averaging.
        Js = np.zeros_like(nodes, dtype=np.complex128)
        weights = np.zeros(boundary.n_nodes, dtype=float)

        for i in range(boundary.n_tris):
            nids = tris[:, i]
            w = areas[i]

            Js[:, nids] += Jst[:, i, None] * w
            weights[nids] += w

        valid = weights > 0.0
        Js[:, valid] /= weights[None, valid]

        # Interpolate remaining E/H data at boundary nodes.
        ehfield = self.interpolate(
            nodes[0, :],
            nodes[1, :],
            nodes[2, :],
            False,
        )

        ehfield._Js = Js
        ehfield.aux["tris"] = tris
        ehfield.aux["boundary"] = True

        # Useful for debugging / plotting the unsmoothed result.
        ehfield.aux["Js_faces"] = Jst
        ehfield.aux["face_centers"] = cs
        ehfield.aux["face_areas"] = areas

        ehfield.structure = DataStructure.TRISURF

        return ehfield

    def in_domain(self,
                  selection: DomainSelection,
                  nodes: bool = True,
                  edges: bool = False,
                  tris: bool = False,
                  tets: bool = False) -> EHField:
        """Create an unstructured dataset inside some domain. Can only be used with vector plots

        Args:
            selection (DomainSelection): The domain(s) in which to sample the field.
            nodes (bool, optional): If the nodes should be included. Defaults to True.
            edges (bool, optional): If edge centers should be included. Defaults to False.
            tris (bool, optional): If triangle centers should be included. Defaults to False.
            tets (bool, optional): If tet centroids should be included. Defaults to False.

        Returns:
            EHField: The field sampled at the requested points.
        """
        _validate_selection(selection)
        if not (nodes or edges or tris or tets):
            raise ValueError('At least one of nodes, edges, tris or tets must be True.')

        mesh = self.mesh
        tet_ids = mesh.get_tetrahedra(selection.tags)
        if tet_ids.size == 0:
            raise ValueError(f'Selection {selection} contains no tetrahedra.')

        points = []
        if nodes:
            points.append(mesh.nodes[:, np.unique(mesh.tets[:, tet_ids])])
        if edges:
            points.append(mesh.edge_centers[:, np.unique(mesh.tet_to_edge[:, tet_ids])])
        if tris:
            points.append(mesh.tri_centers[:, np.unique(mesh.tet_to_tri[:, tet_ids])])
        if tets:
            points.append(mesh.centers[:, tet_ids])

        xyz = np.hstack(points)
        field = self.interpolate(xyz[0, :], xyz[1, :], xyz[2, :], False)
        field.structure = DataStructure.UNSTRUCTURED
        return field


    def cutplane(
        self,
        ds: float,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        usenan: bool = True,
    ) -> EHField:
        """Create a cartesian cut plane (XY, YZ or XZ) and compute the E and H-fields there

        Only one coordiante and thus cutplane may be defined. If multiple are defined only the last (x->y->z) is used.

        Args:
            ds (float): The discretization step size
            x (float | None, optional): The X-coordinate in case of a YZ-plane. Defaults to None.
            y (float | None, optional): The Y-coordinate in case of an XZ-plane. Defaults to None.
            z (float | None, optional): The Z-coordinate in case of an XY-plane. Defaults to None.
            usenan (bool, optional): Return NaN for points outside the mesh (otherwise zero). Defaults to True.

        Returns:
            EHField: The resultant EHField object
        """
        xb, yb, zb = self.basis.bounds
        xs = np.linspace(xb[0], xb[1], int((xb[1] - xb[0]) / ds))
        ys = np.linspace(yb[0], yb[1], int((yb[1] - yb[0]) / ds))
        zs = np.linspace(zb[0], zb[1], int((zb[1] - zb[0]) / ds))

        if x is not None:
            Y, Z = np.meshgrid(ys, zs)
            X = x * np.ones_like(Y)
        if y is not None:
            X, Z = np.meshgrid(xs, zs)
            Y = y * np.ones_like(X)
        if z is not None:
            X, Y = np.meshgrid(xs, ys)
            Z = z * np.ones_like(Y)
        field = self.interpolate(X, Y, Z, usenan=usenan)
        field.structure = DataStructure.GRID2D
        return field

    def cutplane_normal(
        self, 
        point: tuple[float, float, float] = (0, 0, 0), 
        normal: tuple[float, float, float] = (0, 0, 1), 
        npoints: int = 300, 
        usenan: bool = True
    ) -> EHField:
        """
        Take a 2D slice of the field along an arbitrary plane.
        Args:
            point: (x0,y0,z0), a point on the plane
            normal: (nx,ny,nz), plane normal vector
            npoints: number of grid points per axis
            usenan (bool, optional): Return NaN for points outside the mesh (otherwise zero). Defaults to True.

        Returns:
            EHField: The field on the cut plane
        """

        n = np.array(normal, dtype=float)
        n /= np.linalg.norm(n)
        point = np.array(point)

        tmp = np.array([1, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1, 0])
        u = np.cross(n, tmp)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)

        xb, yb, zb = self.basis.bounds
        nx, ny, nz = 5, 5, 5
        Xg = np.linspace(xb[0], xb[1], nx)
        Yg = np.linspace(yb[0], yb[1], ny)
        Zg = np.linspace(zb[0], zb[1], nz)
        Xg, Yg, Zg = np.meshgrid(Xg, Yg, Zg, indexing="ij")
        geometry = np.vstack([Xg.ravel(), Yg.ravel(), Zg.ravel()]).T  # Nx3

        rel_pts = geometry - point
        S = rel_pts @ u
        T = rel_pts @ v

        margin = 0.01
        s_min, s_max = S.min(), S.max()
        t_min, t_max = T.min(), T.max()
        s_bounds = (s_min - margin * (s_max - s_min), s_max + margin * (s_max - s_min))
        t_bounds = (t_min - margin * (t_max - t_min), t_max + margin * (t_max - t_min))

        S_grid = np.linspace(s_bounds[0], s_bounds[1], npoints)
        T_grid = np.linspace(t_bounds[0], t_bounds[1], npoints)
        S_mesh, T_mesh = np.meshgrid(S_grid, T_grid)

        X = point[0] + S_mesh * u[0] + T_mesh * v[0]
        Y = point[1] + S_mesh * u[1] + T_mesh * v[1]
        Z = point[2] + S_mesh * u[2] + T_mesh * v[2]

        field = self.interpolate(X, Y, Z, usenan=usenan)
        field.structure = DataStructure.GRID2D
        return field

    def grid(
        self,
        ds: float | None = None,
        N: int = 10_000,
        usenan: bool = True,
        x_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        z_range: tuple[float, float] | None = None,
    ) -> EHField:
        """Interpolate a uniform grid sampled at ds

        Args:
            ds (float, optional): the sampling grid size. Defaults to None (uses N)
            N (int, optional): The approximate total number of sample points. Defaults to 10,000
            usenan (bool, optional): Return NaN for points outside the mesh (otherwise zero). Defaults to True.
            x_range (tuple[float, float] | None, optional): The x-range of the grid. Defaults to None (the mesh bounds).
            y_range (tuple[float, float] | None, optional): The y-range of the grid. Defaults to None (the mesh bounds).
            z_range (tuple[float, float] | None, optional): The z-range of the grid. Defaults to None (the mesh bounds).

        Returns:
            EHField: Storage container for data
        """
        xb, yb, zb = self.basis.bounds
        if x_range is not None:
            xb = x_range
        if y_range is not None:
            yb = y_range
        if z_range is not None:
            zb = z_range
        DX = xb[1] - xb[0]
        DY = yb[1] - yb[0]
        DZ = zb[1] - zb[0]
        if ds is None:
            ds = ((DX * DY * DZ) / N) ** (1 / 3)

        xs = np.linspace(xb[0], xb[1], int(DX / ds) + 1)
        ys = np.linspace(yb[0], yb[1], int(DY / ds) + 1)
        zs = np.linspace(zb[0], zb[1], int(DZ / ds) + 1)
        X, Y, Z = np.meshgrid(xs, ys, zs)
        field = self.interpolate(X, Y, Z, usenan=usenan)
        field.structure = DataStructure.GRID3D
        return field

    def vector(
        self,
        field: Literal["E", "H"],
        metric: Literal["real", "imag", "complex"] = "real",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns the X,Y,Z,Fx,Fy,Fz data to be directly cast into plot functions.

        The field can be selected by a string literal. The metric of the complex vector field by the metric.
        For animations, make sure to always use the complex metric.

        Args:
            field (Literal["E", "H"]): The field to return
            metric (Literal["real", "imag", "complex"], optional): the metric to impose on the field. Defaults to 'real'.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The X,Y,Z,Fx,Fy,Fz arrays
        """
        if field == "E":
            Fx, Fy, Fz = self.Ex, self.Ey, self.Ez
        elif field == "H":
            Fx, Fy, Fz = self.Hx, self.Hy, self.Hz

        if metric == "real":
            Fx, Fy, Fz = Fx.real, Fy.real, Fz.real
        elif metric == "imag":
            Fx, Fy, Fz = Fx.imag, Fy.imag, Fz.imag

        return self._x, self._y, self._z, Fx, Fy, Fz

    def scalar(
        self,
        field: Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "normE", "normH"],
        metric: Literal["abs", "real", "imag", "complex"] = "real",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns the data X, Y, Z, Field based on the interpolation

        For animations, make sure to select the complex metric.

        Args:
            field (Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "normE", "normH"]): The field to plot
            metric (Literal["abs", "real", "imag", "complex"], optional): The metric to impose on the plot. Defaults to 'real'.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The X, Y, Z coordinates plus the field scalar
        """
        field = getattr(self, field)
        if metric == "abs":
            field = np.abs(field)
        elif metric == "real":
            field = field.real
        elif metric == "imag":
            field = field.imag
        elif metric == "complex":
            field = field
        return self._x, self._y, self._z, field

    def farfield_2d(
        self,
        ref_direction: tuple[float, float, float] | Axis,
        plane_normal: tuple[float, float, float] | Axis,
        faces: FaceSelection | GeoSurface,
        ang_range: tuple[float, float] = (-180, 180),
        Npoints: int = 201,
        origin: tuple[float, float, float] | None = None,
        syms: list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None = None,
    ) -> EHFieldFF:  # tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the farfield electric and magnetic field defined by a circle.

        Args:
            ref_direction (tuple[float,float,float] | Axis): The direction for angle=0
            plane_normal (tuple[float,float,float] | Axis): The rotation axis of the angular cutplane
            faces (FaceSelection | GeoSurface): The faces to integrate over
            ang_range (tuple[float, float], optional): The angular rage limits. Defaults to (-180, 180).
            Npoints (int, optional): The number of angular points. Defaults to 201.
            origin (tuple[float, float, float], optional): The farfield origin. Defaults to None.
            syms (list[Literal['Ex','Ey','Ez','Hx','Hy','Hz']], optional): E and H-plane symmetry planes where Ex is E-symmetry in x=0. Defaults to None.

        Returns:
            EHFieldFF: The farfield E and H fields (3,N) at the N sampled angles
        """
        refdir = _parse_axis(ref_direction).np
        plane_normal_parsed = _parse_axis(plane_normal).np
        theta, phi = arc_on_plane(refdir, plane_normal_parsed, ang_range, Npoints)
        E, H, Ptot = self._farfield(theta, phi, faces, origin, syms=syms)
        angs = np.linspace(*ang_range, Npoints) * np.pi / 180
        return self._ffield(E, H, theta, phi, Ptot, ang=angs, freq=self.freq)

    def farfield_3d(
        self,
        faces: FaceSelection | GeoSurface,
        thetas: np.ndarray | None = None,
        phis: np.ndarray | None = None,
        origin: tuple[float, float, float] | None = None,
        syms: list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None = None,
    ) -> EHFieldFF:
        """Compute the farfield in a 3D angular grid

        If thetas and phis are not provided, they default to a sample space of 2 degrees.

        Args:
            faces (FaceSelection | GeoSurface): The integration faces
            thetas (np.ndarray, optional): The 1D array of theta values. Defaults to None.
            phis (np.ndarray, optional): A 1D array of phi values. Defaults to None.
            origin (tuple[float, float, float], optional): The boundary normal alignment origin. Defaults to (0,0,0).
            syms (list[Literal['Ex','Ey','Ez','Hx','Hy','Hz']], optional): E and H-plane symmetry planes where Ex is E-symmetry in x=0. Defaults to None.
        Returns:
            EHFieldFF: The 2D theta, phi, E and H matrices.
        """
        if thetas is None:
            thetas = np.linspace(0, np.pi, 91)
        if phis is None:
            phis = np.linspace(-np.pi, np.pi, 181)

        T, P = np.meshgrid(thetas, phis, indexing='ij')

        E, H, Ptot = self._farfield(
            T.flatten(), P.flatten(), faces, origin=origin, syms=syms
        )
        E = E.reshape((3,) + T.shape)
        H = H.reshape((3,) + T.shape)

        return self._ffield(E, H, T, P, Ptot, freq=self.freq)

    # [Written by Claude]
    def farfield_3d_ports(
        self,
        faces: FaceSelection | GeoSurface,
        thetas: np.ndarray | None = None,
        phis: np.ndarray | None = None,
        origin: tuple[float, float, float] | None = None,
        syms: list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None = None,
        ports: list[int | float] | None = None,
    ) -> dict[int | float, EHFieldFF]:
        """Compute the 3D farfield of every port excited on its own, in one pass.

        Gives the same result as calling excite_port(p) and farfield_3d for every port, but builds the integration
        surface and the phase factors only once. The excitation of this field is left unchanged.

        Args:
            faces (FaceSelection | GeoSurface): The integration faces
            thetas (np.ndarray, optional): The 1D array of theta values. Defaults to None.
            phis (np.ndarray, optional): A 1D array of phi values. Defaults to None.
            origin (tuple[float, float, float], optional): The boundary normal alignment origin. Defaults to None.
            syms (list[Literal['Ex','Ey','Ez','Hx','Hy','Hz']], optional): E and H-plane symmetry planes where Ex is E-symmetry in x=0. Defaults to None.
            ports (list[int | float], optional): The port numbers. Defaults to all active ports.
        Returns:
            dict[int | float, EHFieldFF]: The farfield of every port.
        """
        from .sc_multi import farfield_ports

        return farfield_ports(self, faces, thetas, phis, origin=origin, syms=syms, ports=ports)

    def embed_external_component(
        self, touchstone_file: str, port_indices: list[int | float]
    ) -> None:
        """Embed an external N-port network (given as a Touchstone file) onto a
        subset of this field's ports.

        This does NOT remove ports -- all port_modes/fields remain present
        at their original size forever. Ports are marked inactive in
        `_active_ports` instead of removed, and both `_Sp` and `_Texcite`
        keep their original full shape. This means port numbers never
        change and never need to be remembered/remapped -- calling this
        multiple times with different, still-active port numbers just
        works, and each call correctly folds in the effect of any prior
        embedding.

        Args:
            touchstone_file (str): The filename of the touchstone file to import
            port_indices (list[int | float]): The port numbers (smat_index) of
                this field to connect the touchstone file to. Must all
                currently be active (not already embedded by a previous call).
        """
        from ....read import TouchstoneData

        Nports_total = len(self.port_modes)
        portmap = {p.smat_index: i for i, p in enumerate(self.port_modes)}

        if self._active_ports is None:
            self._active_ports = set(portmap.keys())
        if not isinstance(self._Texcite, np.ndarray):
            self._Texcite = np.eye(Nports_total, dtype=np.complex128)

        missing = [p for p in port_indices if p not in self._active_ports]
        if missing:
            raise KeyError(
                f"Port(s) {missing} are not available (already embedded, or "
                f"don't exist). Active ports: {sorted(self._active_ports)}"
            )
        if len(set(port_indices)) != len(port_indices):
            raise ValueError(f"Duplicate port numbers in port_indices: {port_indices}")

        td = TouchstoneData(touchstone_file)

        m_pos = [portmap[p] for p in port_indices]
        n_labels = sorted(self._active_ports - set(port_indices), key=lambda l: portmap[l])
        n_pos = [portmap[l] for l in n_labels]

        Z0 = np.array([np.nan if p.Z0 is None else p.Z0 for p in self.port_modes], dtype=np.complex128)
        S_red, coupling = _embed_network(self._Sp, Z0, self.freq, td, n_pos, m_pos)

        # Fold the embedding into the effective S among still-active ports,
        # so a SUBSEQUENT embedding call sees the correct effective network.
        # A copy, so the S-parameters of the scalar data are never changed.
        self._Sp = self._Sp.copy()
        self._Sp[np.ix_(n_pos, n_pos)] = S_red
        # Mark embedded ports as no longer meaningful.
        self._Sp[m_pos, :] = np.nan
        self._Sp[:, m_pos] = np.nan

        # Excitation transform stays a fixed NxN throughout -- no resizing
        # needed since dimensions never change.
        local_T = np.zeros((Nports_total, Nports_total), dtype=np.complex128)
        local_T[np.ix_(n_pos, n_pos)] = np.eye(len(n_pos))
        local_T[np.ix_(m_pos, n_pos)] = coupling
        self._Texcite = self._Texcite @ local_T

        self._active_ports -= set(port_indices)

        logger.info(
            f"Embedded {touchstone_file!r} on ports {port_indices}. "
            f"Active ports remaining: {sorted(self._active_ports)}"
        )

    def farfield(
        self,
        theta: np.ndarray,
        phi: np.ndarray,
        faces: FaceSelection | GeoSurface,
        origin: tuple[float, float, float] | None = None,
        syms: list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None = None,
    ) -> EHFieldFF:
        """Compute the farfield at the provided theta and phi angles.

        Args:
            theta (np.ndarray): The theta angles (any shape)
            phi (np.ndarray): The phi angles (same shape as theta)
            faces (FaceSelection | GeoSurface): The integration faces
            origin (tuple[float, float, float] | None, optional): The boundary normal alignment origin. Defaults to None.
            syms (list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None, optional): E and H-plane symmetry planes where Ex is E-symmetry in x=0. Defaults to None.

        Returns:
            EHFieldFF: The farfield E and H fields with shape (3,) + theta.shape
        """
        E, H, Ptot = self._farfield(
            theta.flatten(), phi.flatten(), faces, origin=origin, syms=syms
        )
        E = E.reshape((3,) + theta.shape)
        H = H.reshape((3,) + theta.shape)

        return self._ffield(E, H, theta, phi, Ptot, freq=self.freq)
        
    def _farfield(
        self,
        theta: np.ndarray,
        phi: np.ndarray,
        faces: FaceSelection | GeoSurface,
        origin: tuple[float, float, float] | None = None,
        syms: list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute the farfield at the provided theta/phi coordinates

        Args:
            theta (np.ndarray): The Theta coordinates as (N,) 1D Array
            phi (np.ndarray): The Phi coordinates as (N,) 1D Array
            faces (FaceSelection | GeoSurface): the faces to use as integration boundary
            origin (tuple[float, float, float], optional): A normal alignment origin. Optional use in cases where the "inside" is not clear.
            syms (list[Literal['Ex','Ey','Ez','Hx','Hy','Hz']], optional): E and H-plane symmetry planes where Ex is E-symmetry in x=0. Defaults to None.

        Returns:
            tuple[np.ndarray, np.ndarray, float]: The E and H field as (3,N) arrays and the total radiated power
        """
        if syms is None:
            syms = []

        from .sc import stratton_chu

        surface = self._integration_surface(faces, origin)
        x, y, z, tets = self._surface_samples(surface)
        ehfield = self.interpolate(x, y, z, mapping=tets)

        Eff, Hff, wns = stratton_chu(ehfield.E, ehfield.H, surface, theta, phi, self.k0)

        Ptot = np.sum(
            ehfield.Smx * wns[0, :] + ehfield.Smy * wns[1, :] + ehfield.Smz * wns[2, :]
        ).real

        if len(syms) == 0:
            return Eff, Hff, Ptot

        factor = _symmetry_factor(syms)
        for surf, Ef, Hf in _mirrored_sources(surface, ehfield, syms):
            E2, H2, wns = stratton_chu(Ef, Hf, surf, theta, phi, self.k0)
            Eff = Eff + E2
            Hff = Hff + H2

        return Eff * factor, Hff * factor, Ptot  # [Written by Claude] Ptot of the simulated part already is the power of the full structure at 1 W

    # [Written by Claude]
    def _surface_samples(self, surface: SurfaceMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The points where the fields of an integration surface are sampled, its edge centres, and the tetrahedron
        each one is evaluated in.

        The tetrahedron is one of the two next to a triangle of the edge, so no point location search is needed and
        the side of the surface is a choice, not chance: the tetrahedron against the outward normal (inside the
        surface), which on an air/PML interface is the air. Where that one is missing (an outer boundary of the mesh)
        or has no field (a conductor, e.g. the surface of a PEC scatterer), the one on the outside.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The x, y and z coordinates and the tetrahedra
        """
        mesh = surface.original
        # [Written by Claude] One surface triangle per edge (any of them: the edge centre lies on both)
        edge_tri = np.zeros(surface.n_edges, dtype=np.int64)
        for k in range(3):
            edge_tri[surface.tri_to_edge[k, :]] = np.arange(surface.n_tris)
        tris = np.asarray(surface._tri_ids)[edge_tri]
        normals = np.asarray(surface.normals)[:, edge_tri]

        tets = mesh.tri_to_tet[:, tris]
        valid = tets != _MISSING_ID
        safe = np.where(valid, tets, 0)
        centers = mesh.nodes[:, mesh.tets[:, safe]].mean(axis=1)  # (3, 2, n)
        side = np.einsum("ikn,in->kn", centers - mesh.tri_centers[:, tris][:, None, :], normals)
        inside = np.where(valid & (side < 0), tets, _MISSING_ID).max(axis=0)
        outside = np.where(valid & (side >= 0), tets, _MISSING_ID).max(axis=0)

        fieldless = self._fieldless_tets()

        def has_field(t: np.ndarray) -> np.ndarray:
            return (t != _MISSING_ID) & ~fieldless[np.where(t != _MISSING_ID, t, 0)]

        use_inside = has_field(inside) | (~has_field(outside) & (inside != _MISSING_ID))
        chosen = np.where(use_inside, inside, outside)

        x, y, z = surface.edge_centers
        return x, y, z, chosen

    # [Written by Claude]
    def _fieldless_tets(self) -> np.ndarray:
        """The tetrahedra whose degrees of freedom are zero in every solution, e.g. those inside a PEC object.

        Returns:
            np.ndarray: A boolean per tetrahedron
        """
        solutions = list(self._fields.values())
        if self._mode_field is not None:
            solutions.append(self._mode_field)
        if not solutions:
            return np.zeros(self.basis.tet_to_field.shape[1], dtype=bool)
        nonzero = np.zeros(self.basis.n_field, dtype=bool)
        for solution in solutions:
            nonzero |= np.asarray(solution).ravel()[: self.basis.n_field] != 0
        return ~nonzero[self.basis.tet_to_field].any(axis=0)

    def _integration_surface(
        self, faces: FaceSelection | GeoSurface, origin: tuple[float, float, float] | None
    ) -> SurfaceMesh:
        """The boundary surface mesh with outward normals used by the Stratton-Chu integrals (cached if enabled)."""
        if self._cache_mapping and self._cache_surface is not None:
            return self._cache_surface
        surface = self.basis.mesh.boundary_surface(faces.tags, inward_normal=False, origin=origin, consistent=True)
        if getattr(self.basis, "curved", None) is not None:
            surface.curve(self.basis.curved)
        if self._cache_mapping:
            self._cache_surface = surface
        return surface

    # [Written by Claude]
    def nearfield(
        self,
        x: np.ndarray | float,
        y: np.ndarray | float,
        z: np.ndarray | float,
        faces: FaceSelection | GeoSurface,
        origin: tuple[float, float, float] | None = None,
        syms: list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None = None,
        structure: Literal["none", "grid1d", "grid2d", "grid3d", "trisurf", "unstructured"] | DataStructure = "none",
    ) -> EHField:
        """Compute the E and H-field at arbitrary points in space from the fields on a closed surface (Stratton-Chu).

        This is the near-field counterpart of farfield(): the fields on the faces are radiated to the provided
        coordinates through the free space Green's function, so the points do not have to be inside the mesh.
        The result is only valid for points outside the closed integration surface (in free space); points
        inside it ideally give zero field. A point exactly on a surface sample point is singular.

        The coordinates may have any (broadcastable) shape. They are flattened for the computation and the
        fields are reshaped back to (3,) + shape, just like interpolate().

        Args:
            x (np.ndarray | float): The X-coordinates
            y (np.ndarray | float): The Y-coordinates
            z (np.ndarray | float): The Z-coordinates
            faces (FaceSelection | GeoSurface): The integration faces
            origin (tuple[float, float, float] | None, optional): The boundary normal alignment origin. Defaults to None.
            syms (list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None, optional): E and H-plane symmetry planes where Ex is E-symmetry in x=0. Defaults to None.
            structure (str | DataStructure, optional): The data structure of the coordinates, stored in the EHField for plotting
                ("grid1d", "grid2d", "grid3d", "trisurf" or "unstructured"). Defaults to "none".

        Returns:
            EHField: The E and H fields with shape (3,) + x.shape
        """
        xs, ys, zs = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            np.asarray(z, dtype=np.float64),
        )
        shp = xs.shape
        xyz = np.array([xs.flatten(), ys.flatten(), zs.flatten()])

        E, H = self._nearfield(xyz, faces, origin=origin, syms=syms)

        if isinstance(structure, str):
            structure = DataStructure[structure.upper()]

        return EHField(
            _E=E.reshape((3,) + shp),
            _H=H.reshape((3,) + shp),
            x=xs.copy(),
            y=ys.copy(),
            z=zs.copy(),
            freq=self.freq,
            structure=structure,
            er=np.ones(shp, dtype=np.complex128),
            ur=np.ones(shp, dtype=np.complex128),
            sig=np.zeros(shp, dtype=np.float64),
        )

    def _nearfield(
        self,
        xyz: np.ndarray,
        faces: FaceSelection | GeoSurface,
        origin: tuple[float, float, float] | None = None,
        syms: list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the near field at the provided (3, N) coordinates.

        Args:
            xyz (np.ndarray): The (3, N) target coordinates
            faces (FaceSelection | GeoSurface): the faces to use as integration boundary
            origin (tuple[float, float, float], optional): A normal alignment origin. Optional use in cases where the "inside" is not clear.
            syms (list[Literal['Ex','Ey','Ez','Hx','Hy','Hz']], optional): E and H-plane symmetry planes where Ex is E-symmetry in x=0. Defaults to None.

        Returns:
            tuple[np.ndarray, np.ndarray]: The E and H field as (3,N) arrays
        """
        if syms is None:
            syms = []

        from .sc import stratton_chu_near

        surface = self._integration_surface(faces, origin)
        x, y, z, tets = self._surface_samples(surface)
        ehfield = self.interpolate(x, y, z, mapping=tets)

        Enf, Hnf = stratton_chu_near(ehfield.E, ehfield.H, surface, xyz, self.k0)

        if len(syms) == 0:
            return Enf, Hnf

        factor = _symmetry_factor(syms)
        for surf, Ef, Hf in _mirrored_sources(surface, ehfield, syms):
            E2, H2 = stratton_chu_near(Ef, Hf, surf, xyz, self.k0)
            Enf = Enf + E2
            Hnf = Hnf + H2

        return Enf * factor, Hnf * factor

    def optycal_surface(self, faces: FaceSelection | GeoSurface | None = None) -> tuple:
        """Export this models exterior to an Optical acceptable dataset

        Args:
            faces (FaceSelection | GeoSurface | None, optional): The faces to export. Defaults to None (the exterior faces).

        Returns:
            tuple: The vertices, triangles, edges, normals, E-field, H-field and k0
        """
        if faces is None:
            tags = self.mesh.exterior_face_tags
        else:
            tags = faces.tags

        center = np.mean(self.mesh.nodes, axis=1).squeeze()
        surface = self.basis.mesh.boundary_surface(tags, False, center)
        field = self.interpolate(*surface.exyz)
        vertices = surface.nodes
        triangles = surface.tris
        edges = surface.edges
        E = field.E
        H = field.H
        k0 = self.k0
        return vertices, triangles, edges, surface.normals, E, H, k0

    def optycal_antenna(
        self,
        faces: FaceSelection | GeoSurface | None = None,
        origin: tuple[float, float, float] | None = None,
        syms: list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None = None,
    ) -> dict:
        """Export this models exterior to an Optical acceptable dataset

        Args:
            faces (FaceSelection | GeoSurface): The faces to export. Defaults to None
            origin (tuple[float, float, float] | None, optional): The radiation origin used to orient the farfield surface normals. Defaults to None.
            syms (list[Literal["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]] | None, optional): E and H-plane symmetry planes where Ex is E-symmetry in x=0. Defaults to None.

        Returns:
            dict: The frequency and the farfield function f(theta, phi, k0) -> Ex, Ey, Ez, Hx, Hy, Hz
        """
        freq = self.freq

        def function(theta: np.ndarray, phi: np.ndarray, k0: float):
            E, H, _ = self._farfield(theta, phi, faces, origin, syms)
            return E[0, :], E[1, :], E[2, :], H[0, :], H[1, :], H[2, :]

        return dict(freq=freq, ff_function=function)

    def _field_weight(self, ehfield, weight_by: str) -> np.ndarray:
        """Evaluate a scalar 'energy density' proxy from an interpolated EHField,
        used to importance-weight seed-point sampling.

        Args:
            ehfield: An EHField (e.g. from self.interpolate(...)).
            weight_by: 'E' -> |E|, 'H' -> |H|, 'EH' -> |E|*|H|.

        Returns:
            np.ndarray: weight per sample point.
        """
        if weight_by == "E":
            return np.sqrt(np.abs(ehfield.Ex)**2 + np.abs(ehfield.Ey)**2 + np.abs(ehfield.Ez)**2)
        if weight_by == "H":
            return np.sqrt(np.abs(ehfield.Hx)**2 + np.abs(ehfield.Hy)**2 + np.abs(ehfield.Hz)**2)
        if weight_by == "EH":
            Emag = np.sqrt(np.abs(ehfield.Ex)**2 + np.abs(ehfield.Ey)**2 + np.abs(ehfield.Ez)**2)
            Hmag = np.sqrt(np.abs(ehfield.Hx)**2 + np.abs(ehfield.Hy)**2 + np.abs(ehfield.Hz)**2)
            return Emag * Hmag
        raise ValueError(f"weight_by must be 'E', 'H', or 'EH', got {weight_by!r}")


    def _normalize_weights(self, w: np.ndarray) -> np.ndarray:
        """Turn a nonnegative weight array into a probability distribution,
        falling back to uniform if the total weight is degenerate."""
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        w = np.clip(w, 0.0, None)
        total = w.sum()
        if not np.isfinite(total) or total <= 0:
            return np.full(w.shape, 1.0 / w.shape[0])
        return w / total


    def _weighted_seed_points_surface(self, surface, n_particles: int, weight_by: str, quad_order: int = 4):
        """Importance-sample seed points on a FaceSelection, concentrated on
        triangles (and sub-triangle locations) with high |E|, |H|, or |E|*|H|.
        Uses the same Gauss-quadrature machinery as int_surf."""
        from emr.mth import generate_int_data_tri
        from ...mth.integrals import gaus_quad_tri

        DPTS = gaus_quad_tri(quad_order)
        tris = self.mesh.get_triangles(surface.tags)
        X, Y, Z, W, A, shape = generate_int_data_tri(self.mesh.nodes, self.mesh.tris[:, tris], DPTS)

        ehfield = self.interpolate(X, Y, Z, usenan=True)
        w = self._field_weight(ehfield, weight_by) * np.abs(W) * np.abs(A)
        probs = self._normalize_weights(w)

        M = X.shape[0]
        replace = n_particles > M
        sel = np.random.choice(M, size=n_particles, replace=replace, p=probs)
        return X[sel].copy(), Y[sel].copy(), Z[sel].copy()


    def _weighted_seed_points_domain(self, domain, n_particles: int, weight_by: str, quad_order: int = 4):
        """Importance-sample seed points in a DomainSelection, concentrated on
        tets (and sub-tet locations) with high |E|, |H|, or |E|*|H|.
        Uses the same Gauss-quadrature machinery as int_vol."""
        from ...mth.optimized import gaus_quad_tet
        from emr.mth import generate_int_data_tet

        DPTS = gaus_quad_tet(quad_order)
        tets = self.mesh.get_tetrahedra(domain.tags)
        X, Y, Z, W, A, shape = generate_int_data_tet(self.mesh.nodes, self.mesh.tets[:, tets], DPTS)

        ehfield = self.interpolate(X, Y, Z, usenan=True)
        w = self._field_weight(ehfield, weight_by) * np.abs(W) * np.abs(A)
        probs = self._normalize_weights(w)

        M = X.shape[0]
        replace = n_particles > M
        sel = np.random.choice(M, size=n_particles, replace=replace, p=probs)
        return X[sel].copy(), Y[sel].copy(), Z[sel].copy()


    def _seed_candidates(self, selection, is_domain: bool, density: str) -> np.ndarray:
        """Build a (3, M) candidate seed-point cloud from a FaceSelection or
        DomainSelection at a given density level, by progressively unioning
        mesh entity centers:

            'sparse' -> nodes only
            'medium' -> nodes + edge centers
            'dense'  -> nodes + edge centers + triangle centers
                        (or + tet centroids, for a DomainSelection)

        Args:
            selection: FaceSelection or DomainSelection to seed from.
            is_domain: True if `selection` is a DomainSelection (uses tet
                centroids at 'dense'), False if it's a FaceSelection (uses
                triangle centers at 'dense').
            density: 'sparse' | 'medium' | 'dense'.

        Returns:
            np.ndarray: (3, M) candidate seed points.
        """
        if density not in ("sparse", "medium", "dense"):
            raise ValueError(f"density must be 'sparse', 'medium', or 'dense', got {density!r}")

        tags = selection.tags
        node_ids = self.mesh.get_nodes(tags)
        parts = [self.mesh.nodes[:, node_ids]]

        if density in ("medium", "dense"):
            edge_ids = self.mesh.get_edges(tags)
            parts.append(self.mesh.edge_centers[:, edge_ids])

        if density == "dense":
            if is_domain:
                tet_ids = self.mesh.get_tetrahedra(tags)
                parts.append(self.mesh.centroids[:, tet_ids])
            else:
                tri_ids = self.mesh.get_triangles(tags)
                parts.append(self.mesh.tri_centers[:, tri_ids])

        return np.hstack(parts)


    def trace_poynting_lines(
        self,
        seed_points=None,          # (3,N) array or (xs, ys, zs) tuple of user coordinates
        seed_surface=None,         # FaceSelection -> seeds from nodes/edges/tris
        seed_domain=None,          # DomainSelection -> seeds from nodes/edges/tets
        density: str = "medium",   # 'sparse' | 'medium' | 'dense' -- unweighted seeding only
        weight_by: Literal['E','H','EH'] | None = None,   # None | 'E' | 'H' | 'EH' -- importance-weighted seeding
        quad_order: int = 4,       # Gauss quadrature order used when weight_by is set
        n_particles: int | None = None,   # cap on seed count; required if weight_by is set
        max_steps: int = 5000,
        ds_init: float | None = None,
        ds_min: float | None = None,
        ds_max: float | None = None,
        rtol: float = 1e-4,
        atol: float = 1e-9,
        normalize: bool = True,
        direction: int = 1,        # +1 along S, -1 against S
        stagnation_eps: float = 1e-12,
        safety: float = 0.9,
        verbose: bool = False,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
    ) -> list[np.ndarray]:
        """Trace particle/field-line trajectories through the time-averaged Poynting
        vector field using an adaptive-step embedded RK4(5) (Dormand-Prince) integrator.

        Each returned trajectory is a (4, n_i) array: rows 0-2 are x,y,z and row 3
        is the local wave impedance Z = |E|/|H| at that point.

        Args:
            seed_points (np.ndarray | tuple | None, optional): Explicit start coordinates, either shape (3,N) or a tuple
                (xs, ys, zs) of 1D arrays. Takes priority over everything else. Defaults to None.
            seed_surface (FaceSelection | None, optional): FaceSelection to seed particles from. Defaults to None.
            seed_domain (DomainSelection | None, optional): DomainSelection to seed particles from. Defaults to None.
            density (str, optional): 'sparse' (just nodes), 'medium' (+ edge centers), or
                'dense' (+ triangle centers / tet centroids -- everything).
                Only used for *unweighted* seeding (weight_by is None), with
                seed_surface or seed_domain. Defaults to 'medium'.
            weight_by (Literal['E','H','EH'] | None, optional): If set to 'E', 'H', or 'EH', seed points are instead
                importance-sampled from Gauss-quadrature points across the
                surface/domain, weighted by |E|, |H|, or |E|*|H| (times the
                local area/volume element) -- i.e. more seeds land on
                triangles/tets with higher local field energy, with
                sub-triangle/sub-tet placement precision. Requires
                seed_surface or seed_domain, and an explicit n_particles. Defaults to None.
            quad_order (int, optional): Gauss quadrature order used to generate the candidate
                points when weight_by is set (higher = more candidate points
                per triangle/tet = finer sub-element resolution, at the cost
                of more field evaluations). Defaults to 4, matching int_surf/int_vol.
            n_particles (int | None, optional): Cap on the number of seed points. Default None means
                "use every candidate point at the chosen density" for
                unweighted seeding -- only when a limit is given does it
                randomly subsample down to that many points. Required
                (must not be None) when weight_by is set, since importance
                sampling needs an explicit target count. For the fallback
                random-bounding-box seeding (no seed source given at all),
                None falls back to 200 points.
            max_steps (int, optional): Hard cap on integrator iterations (safety stop). Defaults to 5000.
            ds_init (float | None, optional): The initial arc-length step size. Defaults to None (derived from the model's bounding-box diagonal).
            ds_min (float | None, optional): The minimum arc-length step size. Defaults to None (derived from the model's bounding-box diagonal).
            ds_max (float | None, optional): The maximum arc-length step size. Defaults to None (derived from the model's bounding-box diagonal).
            rtol (float, optional): Relative local error tolerance for step control. Defaults to 1e-4.
            atol (float, optional): Absolute local error tolerance for step control. Defaults to 1e-9.
            normalize (bool, optional): If True (recommended), integrate the unit tangent dr/ds =
                S/|S| (stable arc-length parameterization). If False, integrates
                the raw field as a literal velocity field (dr/dt = S). Defaults to True.
            direction (int, optional): +1 to trace along the Poynting vector, -1 to trace against it. Defaults to 1.
            stagnation_eps (float, optional): |S| below this is treated as a stagnation point (terminate). Defaults to 1e-12.
            safety (float, optional): Safety factor (<1) applied to the adaptive step-size update. Defaults to 0.9.
            verbose (bool, optional): Print periodic progress. Defaults to False.
            dx (float, optional): Constant x-offset applied to all generated seed points. Defaults to 0.0.
            dy (float, optional): Constant y-offset applied to all generated seed points. Defaults to 0.0.
            dz (float, optional): Constant z-offset applied to all generated seed points. Defaults to 0.0.

        Returns:
            list[np.ndarray]: one (4, n_i) array per particle: [x, y, z, Z_local].
        """
        self._silent = True
        # -----------------------------------------------------------------
        # 1. Generate the initial particle coordinates (seed points)
        # -----------------------------------------------------------------
        if seed_points is not None:
            pts = np.asarray(seed_points, dtype=float)
            if pts.shape[0] != 3:
                pts = pts.T
            x0, y0, z0 = pts[0].copy(), pts[1].copy(), pts[2].copy()

        elif weight_by is not None:
            if n_particles is None:
                raise ValueError("weight_by requires an explicit n_particles (target seed count).")
            if seed_surface is not None:
                x0, y0, z0 = self._weighted_seed_points_surface(seed_surface, n_particles, weight_by, quad_order)
            elif seed_domain is not None:
                x0, y0, z0 = self._weighted_seed_points_domain(seed_domain, n_particles, weight_by, quad_order)
            else:
                raise ValueError("weight_by requires seed_surface or seed_domain to sample from.")

        elif seed_surface is not None:
            candidates = self._seed_candidates(seed_surface, is_domain=False, density=density)
            if n_particles is not None and candidates.shape[1] > n_particles:
                sel = np.random.choice(candidates.shape[1], n_particles, replace=False)
                candidates = candidates[:, sel]
            x0, y0, z0 = candidates[0], candidates[1], candidates[2]

        elif seed_domain is not None:
            candidates = self._seed_candidates(seed_domain, is_domain=True, density=density)
            if n_particles is not None and candidates.shape[1] > n_particles:
                sel = np.random.choice(candidates.shape[1], n_particles, replace=False)
                candidates = candidates[:, sel]
            x0, y0, z0 = candidates[0], candidates[1], candidates[2]

        else:
            # --- placeholder: default seeding strategy ---
            n_fallback = n_particles if n_particles is not None else 200
            xb, yb, zb = self.basis.bounds
            x0 = np.random.uniform(xb[0], xb[1], n_fallback)
            y0 = np.random.uniform(yb[0], yb[1], n_fallback)
            z0 = np.random.uniform(zb[0], zb[1], n_fallback)

        x0 = x0 + dx
        y0 = y0 + dy
        z0 = z0 + dz
        N = x0.shape[0]
        pos = np.vstack([x0, y0, z0]).astype(float)          # (3, N) current positions

        # -----------------------------------------------------------------
        # 2. Step-size bounds, derived from the model's bounding-box diagonal
        # -----------------------------------------------------------------
        xb, yb, zb = self.basis.bounds
        diag = np.sqrt((xb[1] - xb[0])**2 + (yb[1] - yb[0])**2 + (zb[1] - zb[0])**2)
        if ds_init is None:
            ds_init = diag / 500
        if ds_min is None:
            ds_min = diag / 1e6
        if ds_max is None:
            ds_max = diag / 20

        h = np.full(N, ds_init, dtype=float)     # per-particle current step size
        active = np.ones(N, dtype=bool)          # per-particle still-running mask

        # --- Dormand-Prince RK45 tableau ---
        a21 = 1 / 5
        a31, a32 = 3 / 40, 9 / 40
        a41, a42, a43 = 44 / 45, -56 / 15, 32 / 9
        a51, a52, a53, a54 = 19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729
        a61, a62, a63, a64, a65 = 9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656
        a71, a72, a73, a74, a75, a76 = 35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84
        b5 = np.array([35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0])
        b4 = np.array([5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40])

        imp_eps = 1e-30  # guards |E|/|H| against division by ~0

        def field(p: np.ndarray) -> np.ndarray:
            """Evaluate the (optionally normalized) time-averaged Poynting vector
            at positions p, shape (3, M). NaN in -> NaN out (outside domain)."""
            ehfield = self.interpolate(p[0], p[1], p[2], usenan=True)
            S = np.vstack([ehfield.Smx, ehfield.Smy, ehfield.Smz]).real
            if normalize:
                mag = np.linalg.norm(S, axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    S = np.where(mag > stagnation_eps, S / mag, np.nan)
            return direction * S

        def field_with_impedance(p: np.ndarray):
            """Same as field(), but also returns the local wave impedance
            Z = |E|/|H| at p (shape (M,)). Reuses the same interpolate() call,
            so this costs nothing extra beyond a normal field evaluation."""
            ehfield = self.interpolate(p[0], p[1], p[2], usenan=True)
            S = np.vstack([ehfield.Smx, ehfield.Smy, ehfield.Smz]).real
            Emag = np.sqrt(np.abs(ehfield.Ex)**2 + np.abs(ehfield.Ey)**2 + np.abs(ehfield.Ez)**2)
            Hmag = np.sqrt(np.abs(ehfield.Hx)**2 + np.abs(ehfield.Hy)**2 + np.abs(ehfield.Hz)**2)
            with np.errstate(invalid="ignore", divide="ignore"):
                Z = np.where(Hmag > imp_eps, Emag / Hmag, np.nan)
            if normalize:
                mag = np.linalg.norm(S, axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    S = np.where(mag > stagnation_eps, S / mag, np.nan)
            return direction * S, Z

        # Initial impedance sample at each seed point
        _, Z0 = field_with_impedance(pos)
        paths = [[np.array([pos[0, i], pos[1, i], pos[2, i], Z0[i]])] for i in range(N)]

        # -----------------------------------------------------------------
        # 3. Main adaptive integration loop
        # -----------------------------------------------------------------
        step_count = 0
        while active.any() and step_count < max_steps:
            step_count += 1
            idx = np.where(active)[0]
            p0 = pos[:, idx]
            hs = h[idx]

            k1 = field(p0)
            k2 = field(p0 + hs * a21 * k1)
            k3 = field(p0 + hs * (a31 * k1 + a32 * k2))
            k4 = field(p0 + hs * (a41 * k1 + a42 * k2 + a43 * k3))
            k5 = field(p0 + hs * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4))
            k6 = field(p0 + hs * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5))
            p5 = p0 + hs * (a71 * k1 + a72 * k2 + a73 * k3 + a74 * k4 + a75 * k5 + a76 * k6)
            # k7 is evaluated at p5, which (by the FSAL property of Dormand-Prince)
            # is exactly the accepted 5th-order next position -- so we grab the
            # local impedance there for free.
            k7, Z_next = field_with_impedance(p5)

            ks = np.stack([k1, k2, k3, k4, k5, k6, k7], axis=0)     # (7, 3, M)
            sol5 = p0 + hs * np.einsum('i,ijk->jk', b5, ks)
            sol4 = p0 + hs * np.einsum('i,ijk->jk', b4, ks)

            stage_invalid = np.any(np.isnan(ks), axis=(0, 1)) | np.any(np.isnan(sol5), axis=0)

            err = np.linalg.norm(np.nan_to_num(sol5 - sol4, nan=np.inf), axis=0)
            scale = atol + rtol * np.maximum(np.linalg.norm(p0, axis=0), np.linalg.norm(sol5, axis=0))
            err_ratio = err / np.maximum(scale, 1e-300)

            accept = (~stage_invalid) & (err_ratio <= 1.0)

            # PI-style step-size update (standard RK45 exponent)
            factor = safety * np.power(np.maximum(err_ratio, 1e-12), -0.2)
            factor = np.clip(factor, 0.2, 5.0)
            new_h = np.clip(hs * factor, ds_min, ds_max)

            for j, i in enumerate(idx):
                if stage_invalid[j]:
                    # A trial stage (or the final point) left the domain, or the
                    # field vanished. Shrink and retry; terminate only once we
                    # can't shrink any further.
                    if hs[j] <= ds_min * 1.0001:
                        active[i] = False
                    else:
                        h[i] = max(hs[j] * 0.25, ds_min)
                    continue

                if accept[j]:
                    pos[:, i] = sol5[:, j]
                    paths[i].append(np.array([pos[0, i], pos[1, i], pos[2, i], Z_next[j]]))
                    h[i] = new_h[j]
                else:
                    h[i] = new_h[j]   # rejected step: same position, smaller h next try

            if verbose and step_count % 100 == 0:
                print(f"step {step_count}: {active.sum()} / {N} particles still active")

        self._silent = False
        return [np.array(p).T for p in paths]   # each entry: (4, n_i) -> x, y, z, Z_local

class MWScalar(Saveable):
    """The MWDataSet class stores solution data of FEM Time Harmonic simulations."""

    _fields: list[str] = ["freq", "k0", "Sp", "beta", "Pout", "Z0"]
    _copy: list[str] = ["_portmap", "_portnumbers", "port_modes", "_aaa_tol"]

    def __init__(self):
        self.freq: float = None
        self.k0: float = None
        self.Q: float = None
        self.Sp: np.ndarray = None
        self.beta: np.ndarray = None
        self.Z0: np.ndarray = None
        self.Pout: np.ndarray = None
        self._portmap: dict[int | float, int] = dict()
        self._portnumbers: list[int | float] = []
        self.port_modes: list[PortProperties] = []
        self.vars: dict[str, float | complex] = dict()
        # AAA fit tolerance if sampled by run_adaptive_sweep, else None
        self._aaa_tol: float | None = None
        
    def init_sp(self, portnumbers: list[int | float]) -> None:
        """Initialize the S-parameter dataset with the given port numbers.

        Args:
            portnumbers (list[int | float]): The port (mode) numbers
        """
        self._portnumbers = portnumbers
        i = 0
        for n in portnumbers:
            self._portmap[n] = i
            i += 1

        self.Sp = np.zeros((i, i), dtype=np.complex128)
        self.Z0 = np.zeros((i,), dtype=np.complex128)
        self.Pout = np.zeros((i,), dtype=np.float64)
        self.beta = np.zeros((i,), dtype=np.complex128)

    def write_S(self, i: int | float, j: int | float, value: complex) -> None:
        """Write an S-parameter.

        Args:
            i (int | float): The receiving port number
            j (int | float): The excited port number
            value (complex): The S-parameter value
        """
        self.Sp[self._portmap[i], self._portmap[j]] = value

    def S(self, i: int | float, j: int | float) -> complex:
        """Return the S-parameter corresponding to the given set of indices:

        S11 = obj.S(1,1)

        Args:
            i (int | float): The first port index
            j (int | float): The second port index

        Returns:
            complex: The S-parameter
        """
        return self.Sp[self._portmap[i], self._portmap[j]]

    def add_port_properties(
        self,
        port_number: int,
        mode_number: int,
        smat_index: int | float,
        k0: float,
        beta: float,
        Z0: float | complex,
        Pout: float,
    ) -> None:
        """Store the properties of a port mode.

        Args:
            port_number (int): The port number
            mode_number (int): The mode number
            smat_index (int | float): The S-matrix index of the port mode
            k0 (float): The free space propagation constant
            beta (float): The propagation constant of the port mode
            Z0 (float | complex): The port impedance
            Pout (float): The port mode power
        """
        i = self._portmap[smat_index]
        self.beta[i] = beta
        self.Z0[i] = Z0
        self.Pout[i] = Pout


class MWScalarNdim(Saveable):
    _fields: list[str] = ["freq", "k0", "Sp", "beta", "Pout", "Z0"]
    _copy: list[str] = ["_portmap", "_portnumbers", "_aaa_tol"]

    def __init__(self):
        """The scalar (S-parameter) results of a sweep as N-dimensional arrays."""
        self.freq: np.ndarray = None
        self.k0: np.ndarray = None
        self.Sp: np.ndarray = None
        self.Q: np.ndarray = None
        self.beta: np.ndarray = None
        self.Z0: np.ndarray = None
        self.Pout: np.ndarray = None
        self._portmap: dict[int | float, int] = dict()
        self._portnumbers: list[int | float] = []
        self._dense_frequencies: np.ndarray = None
        self._aaa_tol: float | None = None

        # Ports embedded via embed_external_component are marked inactive
        # here rather than removed -- Sp, _portmap and _portnumbers always
        # keep their original full size, so port labels/positions are
        # permanent and never need renumbering or remapping.
        self._active_ports: set[int | float] | None = None

    def renormalize(self, Z0ref: np.ndarray | float | complex) -> MWScalarNdim:
        """Renormalize the S-parameters to a new reference impedance.

        Args:
            Z0ref (np.ndarray | float | complex): The new reference impedance (per port or a single value)

        Returns:
            MWScalarNdim: A new dataset with the renormalized S-parameters
        """
        if isinstance(Z0ref, (float, complex, int)):
            Z0ref = np.ones_like(self.Z0) * Z0ref

        # Shape is (..., M, N, N) — last 3 axes are the core S-parameter array
        leading_shape = self.Sp.shape[:-3]

        if leading_shape:
            Sout = np.empty_like(self.Sp)
            for idx in np.ndindex(leading_shape):
                Sout[idx] = renormalise_s(self.Sp[idx], self.Z0[idx], Z0ref[idx])
        else:
            # Simple (M, N, N) case — no sweep dimensions
            Sout = renormalise_s(self.Sp, self.Z0, Z0ref)

        newndim = MWScalarNdim()
        newndim.freq = self.freq
        newndim.k0 = self.k0
        newndim.Sp = Sout
        newndim.beta = self.beta
        newndim.Z0 = Z0ref
        newndim.Pout = self.Pout
        newndim._portmap = self._portmap
        newndim._portnumbers = self._portnumbers
        newndim._dense_frequencies = self._dense_frequencies
        newndim._aaa_tol = self._aaa_tol
        newndim._active_ports = (
            set(self._active_ports) if self._active_ports is not None else None
        )
        return newndim

    def dense_f(
        self, N: int | None = None, frequencies: list[float] | np.ndarray | None = None
    ) -> np.ndarray:
        """Specify a frequency subsample point density or provide a list of denser frequency points.

        Args:
            N (int): The number of frequency points
            frequencies (list[float] | np.ndarray | None, optional): A list of frequency points. Defaults to None.

        Returns:
            np.ndarray: The new list of frequency points
        """
        if frequencies is not None:
            self._dense_frequencies = np.array(frequencies)
            return frequencies
        self._dense_frequencies = np.linspace(np.min(self.freq), np.max(self.freq), N)
        return self._dense_frequencies

    def S(self, i: int | float, j: int | float) -> np.ndarray:
        """Get the S-parameter for the given port(port mode) index.

        Single mode ports are numbered like: 1, 2, 3 etc
        Ports with multiple modes are numbered. 1.1, 1.2, 1.3 etc

        Args:
            i (int | float): The i-index
            j (int | float): The j-index

        Returns:
            np.ndarray: The resultant S-parameters
        """
        return self.Sp[..., self._portmap[i], self._portmap[j]]

    def combine_ports(
        self, p1: int, p2: int, Z0renorm: np.ndarray | float | complex | None = None
    ) -> MWScalarNdim:
        """Combine ports p1 and p2 into a differential and common mode port respectively.

        The p1 index becomes the differential mode port
        The p2 index becomes the common mode port

        The mixed-mode conversion is only exact if both single-ended ports share the same
        reference impedance Z. The differential port is then referenced to 2·Z and the common
        mode port to Z/2. For ports whose reference impedance differs per port or is complex
        (e.g. modal ports, whose Z0 is the computed mode impedance), provide Z0renorm to first
        renormalize all ports to a common reference.

        The stored Z0 of the two combined ports remains the single-ended reference Z, so
        S(p1, p1) is the differential mode reflection referenced to 2·Z and S(p2, p2) the common
        mode reflection referenced to Z/2. Keep this in mind when renormalizing or exporting
        the result afterwards.

        Args:
            p1 (int): The first port number (becomes the differential mode port)
            p2 (int): The second port number (becomes the common mode port)
            Z0renorm (np.ndarray | float | complex | None, optional): If given, first renormalize
                all ports to this reference impedance (and store it as the new Z0). Defaults to None
                (use the S-parameters as they are, referenced to the current port impedances).

        Returns:
            MWScalarNdim: This dataset with the combined ports
        """
        if p1 == p2:
            raise ValueError("p1 and p2 must be different port numbers")
        if p1 not in self._portmap or p2 not in self._portmap:
            raise KeyError(
                f"Port(s) {p1}, {p2} not found. Available ports: "
                f"{sorted(self._portmap)}"
            )

        F, N, _ = self.Sp.shape
        # Resolve via the port map instead of assuming array position == port
        # number - 1, so this stays correct even after embed_external_component
        # has marked some ports inactive.
        ii = self._portmap[p1]
        jj = self._portmap[p2]

        S = self.Sp
        if Z0renorm is not None:
            S = renormalise_s(S, self.Z0, Z0renorm)
            self.Z0 = np.broadcast_to(
                np.asarray(Z0renorm, dtype=np.complex128), self.Z0.shape
            ).copy()
        Sout = S.copy()

        idx = np.ones(N, dtype=np.bool)
        idx[[ii, jj]] = False
        others = np.nonzero(idx)[0]
        isqrt2 = 1.0 / np.sqrt(2.0)

        Sout[:, others, ii] = (S[:, others, ii] - S[:, others, jj]) * isqrt2
        Sout[:, others, jj] = (S[:, others, ii] + S[:, others, jj]) * isqrt2
        Sout[:, ii, others] = (S[:, ii, others] - S[:, jj, others]) * isqrt2
        Sout[:, jj, others] = (S[:, ii, others] + S[:, jj, others]) * isqrt2

        Sii = S[:, ii, ii]
        Sij = S[:, ii, jj]
        Sji = S[:, jj, ii]
        Sjj = S[:, jj, jj]

        Sout[:, ii, ii] = 0.5 * (Sii - Sij - Sji + Sjj)
        Sout[:, ii, jj] = 0.5 * (Sii + Sij - Sji - Sjj)
        Sout[:, jj, ii] = 0.5 * (Sii - Sij + Sji - Sjj)
        Sout[:, jj, jj] = 0.5 * (Sii + Sij + Sji + Sjj)

        self.Sp = Sout

        return self

    def embed_external_component(
        self, touchstone_file: str, port_indices: list[int]
    ) -> "MWScalarNdim":
        """Embed an external N-port network (given as a Touchstone file) onto
        a subset of this dataset's ports.

        This does NOT remove ports -- `Sp`, `_portmap`, and `_portnumbers`
        keep their original full size forever. Eliminated ports are marked
        inactive (their rows/cols in `Sp` become NaN) instead of being
        deleted. This means port labels and array positions are permanent
        for the lifetime of the object: calling this repeatedly with
        different, still-active port numbers just works, with no
        renumbering, remapping, or caller-side bookkeeping required, and
        each call correctly folds in the effect of any prior embedding.

        Args:
            touchstone_file (str): The filename of the touchstone file to import
            port_indices (list[int]): The port numbers of this dataset to
                connect the touchstone file to.

        Returns:
            MWScalarNdim: self, with the embedded ports marked inactive.
        """
        from ....read import TouchstoneData

        if self._active_ports is None:
            self._active_ports = set(self._portnumbers)

        missing = [p for p in port_indices if p not in self._active_ports]
        if missing:
            raise KeyError(
                f"Port(s) {missing} are not available (already embedded, or "
                f"don't exist). Active ports: {sorted(self._active_ports)}"
            )
        if len(set(port_indices)) != len(port_indices):
            raise ValueError(f"Duplicate port numbers in port_indices: {port_indices}")

        td = TouchstoneData(touchstone_file)

        m_pos = [self._portmap[p] for p in port_indices]
        n_labels = sorted(
            self._active_ports - set(port_indices), key=lambda l: self._portmap[l]
        )
        n_pos = [self._portmap[l] for l in n_labels]

        # Works for any leading axes: (F, N, N) or (*sweep, F, N, N)
        S_red, _ = _embed_network(self.Sp, self.Z0, self.freq, td, n_pos, m_pos)

        # Fold the embedding into the effective S among still-active ports,
        # so a SUBSEQUENT embedding call sees the correct effective network.
        self.Sp[..., np.array(n_pos)[:, None], np.array(n_pos)[None, :]] = S_red
        # Mark eliminated ports as no longer meaningful.
        self.Sp[..., m_pos, :] = np.nan
        self.Sp[..., :, m_pos] = np.nan

        self._active_ports -= set(port_indices)

        logger.info(
            f"Embedded {touchstone_file!r} on ports {port_indices}. "
            f"Active ports remaining: {sorted(self._active_ports)}"
        )
        return self

    @property
    def Smat(self) -> np.ndarray:
        """Returns the full S-matrix

        Returns:
            np.ndarray: The S-matrix with shape (nF, nP, nP). Includes all
                original ports; ports eliminated by embed_external_component
                are NaN.
        """
        return self.Sp

    def emmodel(
        self, f_sample: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns the required date for a Heavi S-parameter component

        Args:
            f_sample (np.ndarray | None, optional): The frequencies at which to evaluate the S-parameter model. Defaults to None (the simulated frequencies).

        Returns:
            tuple[np.ndarray, np.ndarray]: Heavi data
        """

        if f_sample is not None:
            f = f_sample
            S = self.model_Smat(f_sample)
        else:
            f = self.freq
            S = self.Smat

        Z0s = self.Z0
        S = renormalise_s(S, Z0s, 50.0)
        return f, S

    # [Written by Claude]
    def _aaa_Smat(self, freq: np.ndarray, tol: float | None) -> np.ndarray:
        """Joint AAA model of all active ports evaluated at freq.

        Returns an array of shape (*dims, len(freq), P, P); inactive ports are NaN.
        """
        if tol is None:
            tol = self._aaa_tol if self._aaa_tol is not None else 5e-4
        active = self._active_ports if self._active_ports is not None else self._portnumbers
        rows, cols = np.ix_(*[[self._portmap[p] for p in active]] * 2)

        dims = self.freq.shape[:-1]
        P = len(self._portmap)
        Smat = np.full(dims + (len(freq), P, P), np.nan, dtype=np.complex128)
        for ids in np.ndindex(*dims):
            model = RationalModel(self.freq[ids], self.Sp[ids][:, rows, cols], tol)
            Smat[ids][:, rows, cols] = model(freq)
        return Smat

    def model_S(
        self,
        i: int,
        j: int,
        freq: np.ndarray | None = None,
        Npoles: int | Literal["auto"] = "auto",
        inc_real: bool = True,
        maxpoles: int = 30,
        minpoles: int = 1,
        method: Literal["auto", "aaa", "vf"] = "auto",
        tol: float | None = None,
        _warn: bool = True,
    ) -> np.ndarray:
        """Returns an S-parameter model object at a dense frequency range.
        This method fits a rational model through the datasets frequency points to determine a model for the linear system.
        If no frequency array is provided the .dense_f(NF) method should have been called.

        Two methods are available: 'vf' (Vector Fitting) and 'aaa' (AAA rational approximation of all
        ports jointly). 'auto' uses 'aaa' for data from run_adaptive_sweep, which is the model the
        adaptive sweep was converged on, and 'vf' otherwise.

        Args:
            i (int): The first S-parameter index
            j (int): The second S-parameter index
            freq (np.ndarray | None, optional): The frequency sample points. Defaults to None
            Npoles (int | Literal["auto"], optional): VF only: The number of poles to use (approx 2x divice order). Defaults to 'auto'.
            inc_real (bool, optional): VF only: Wether to allow for a real-pole. Defaults to True.
            maxpoles (int, optional): VF only: the maximum number of poles. Defaults to 30.
            minpoles (int, optional): VF only: the minimum number of poles. Defaults to 1.
            method (Literal["auto", "aaa", "vf"], optional): The fitting method. Defaults to 'auto'.
            tol (float | None, optional): AAA only: The fit tolerance. Defaults to that of the adaptive sweep, or 5e-4.

        Returns:
            np.ndarray: The modelled S-parameter
        """
        if freq is None:
            if self._dense_frequencies is None:
                raise ValueError(
                    "No dense frequency space is defined. Either provide a dense frequency grid or call the .dense_f() method."
                )
            else:
                freq = self._dense_frequencies

        if method == "auto":
            method = "aaa" if self._aaa_tol is not None else "vf"
        if method == "aaa":
            return self._aaa_Smat(freq, tol)[..., self._portmap[i], self._portmap[j]]

        shape = np.squeeze(self.S(i, j)).shape
        if len(shape) > 1:
            *dims, nf = self.S(i, j).shape
            nf = len(freq)
            Sarray = np.zeros(tuple(dims) + (nf,), dtype=np.complex128)
            for ids in np.ndindex(*dims):
                Sarray[ids, :] = SparamModel(
                    np.squeeze(self.freq[(*ids, slice(None))]),
                    np.squeeze(self.S(i, j)[(*ids, slice(None))]),
                    n_poles=Npoles,
                    inc_real=inc_real,
                    maxpoles=maxpoles,
                    minpoles=minpoles,
                    _warn=_warn,
                )(freq)
            return Sarray
        else:
            return SparamModel(
                np.squeeze(self.freq),
                np.squeeze(self.S(i, j)),
                n_poles=Npoles,
                inc_real=inc_real,
                maxpoles=maxpoles,
                minpoles=minpoles,
                _warn=_warn,
            )(freq)

    def model_Smat(
        self,
        frequencies: np.ndarray | None = None,
        Npoles: int = 10,
        inc_real: bool = True,
        method: Literal["auto", "aaa", "vf"] = "auto",
        tol: float | None = None,
        _warn: bool = True,
    ) -> np.ndarray:
        """Generates a full S-parameter matrix on the provided frequency points using a rational model.

        This function output can be used directly with the .save_matrix() method.
        See .model_S() for the available methods.

        Args:
            frequencies (np.ndarray): The sample frequencies
            Npoles (int, optional): VF only: The number of poles to fit. Defaults to 10.
            inc_real (bool, optional): VF only: Wether allow for a real pole. Defaults to True.
            method (Literal["auto", "aaa", "vf"], optional): The fitting method. Defaults to 'auto'.
            tol (float | None, optional): AAA only: The fit tolerance. Defaults to that of the adaptive sweep, or 5e-4.

        Returns:
            np.ndarray: The (Nf,Np,Np) S-parameter matrix. Entries for
                ports eliminated by embed_external_component are NaN
                (they are not vector-fit since their data is NaN).
        """
        if frequencies is None:
            if self._dense_frequencies is None:
                raise ValueError(
                    "No dense frequency space is defined. Either provide a dense frequency grid or call the .dense_f() method."
                )
            else:
                frequencies = self._dense_frequencies

        if method == "auto":
            method = "aaa" if self._aaa_tol is not None else "vf"
        if method == "aaa":
            return self._aaa_Smat(frequencies, tol)

        Nports = len(self._portmap)
        nfreq = frequencies.shape[0]

        Smat = np.full((nfreq, Nports, Nports), np.nan, dtype=np.complex128)
        active = self._active_ports if self._active_ports is not None else set(self._portnumbers)

        for i in active:
            for j in active:
                S = self.model_S(
                    i, j, frequencies, Npoles=Npoles, inc_real=inc_real, method="vf", _warn=_warn
                )
                Smat[:, self._portmap[i], self._portmap[j]] = S
        return Smat

    def export_touchstone(
        self,
        filename: str,
        Z0ref: float | None = None,
        format: Literal["RI", "MA", "DB"] = "RI",
        custom_comments: list[str] | None = None,
        funit: Literal["Hz", "KHz", "MHz", "GHz"] = "GHz",
        dense_freq: np.ndarray | None = None,
    ):
        """Export the S-parameter data to a touchstone file

        Only ports still active (not eliminated via embed_external_component)
        are exported -- a Touchstone file can't represent internal/embedded
        ports.

        Additionally, one may provide a reference impedance. If this argument is provided, a port impedance renormalization
        will be performed to that common impedance.

        Args:
            filename (str): The File name
            Z0ref (float): The reference impedance to normalize to. Defaults to None
            format (Literal["RI", "MA", "DB"]): The dataformat used in the touchstone file.
            custom_comments : list[str], optional. List of custom comment strings to add to the touchstone file header.
                                                    Each string will be prefixed with "! " automatically.
            funit (Literal["Hz", "KHz", "MHz", "GHz"], optional): The frequency unit written to the file. Defaults to "GHz".
            dense_freq (np.ndarray | None, optional): An optional dense interpolation frequency range
        """

        logger.info(f"Exporting S-data to {filename}")

        active = self._active_ports if self._active_ports is not None else set(self._portnumbers)
        active_ports = sorted(active, key=lambda p: self._portmap[p])
        active_pos = [self._portmap[p] for p in active_ports]

        if dense_freq is None:
            freqs = self.freq
            Smat = self.Sp[:, active_pos][:, :, active_pos]
        else:
            freqs = dense_freq
            full_dense = self.model_Smat(dense_freq)
            Smat = full_dense[:, active_pos][:, :, active_pos]

        Z0_active = self.Z0[:, active_pos]

        self.save_smatrix(
            filename,
            Smat,
            freqs,
            format=format,
            Z0ref=Z0ref,
            custom_comments=custom_comments,
            funit=funit,
            Z0_override=Z0_active,
        )

    def save_smatrix(
        self,
        filename: str,
        Smatrix: np.ndarray,
        frequencies: np.ndarray,
        Z0ref: float | None = None,
        format: Literal["RI", "MA", "DB"] = "RI",
        custom_comments: list[str] | None = None,
        funit: Literal["Hz", "KHz", "MHz", "GHz"] = "GHz",
        Z0_override: np.ndarray | None = None,
    ) -> None:
        """Save an S-parameter matrix to a touchstone file.

        Additionally, a reference impedance may be supplied. In this case, a port renormalization will be performed on the S-matrix.

        Args:
            filename (str): The filename
            Smatrix (np.ndarray): The S-parameter matrix with shape (Nfreq, Nport, Nport)
            frequencies (np.ndarray): The frequencies with size (Nfreq,)
            Z0ref (float, optional): An optional reference impedance to normalize to. Defaults to None.
            format (Literal["RI","MA",'DB], optional): The S-parameter format. Defaults to 'RI'.
            custom_comments : list[str], optional. List of custom comment strings to add to the touchstone file header.
                                                    Each string will be prefixed with "! " automatically.
            funit (Literal["Hz", "KHz", "MHz", "GHz"], optional): The frequency unit written to the file. Defaults to "GHz".
            Z0_override (np.ndarray | None, optional): Reference impedance array
                matching Smatrix's port axis, for when it's a subset of the
                full self.Z0 (e.g. active ports only). Defaults to self.Z0.
        """
        from .touchstone import generate_touchstone

        if Z0ref is not None:
            Z0s = Z0_override if Z0_override is not None else self.Z0
            logger.debug(f"Renormalizing impedances {Z0s}Ω to {Z0ref}Ω")
            # This can be the case if the S-matrix data is interpolated with vectorfitting
            nz, nport = Z0s.shape
            ns = Smatrix.shape[0]
            if Z0s.shape[0] != Smatrix.shape[0]:
                Z0s_out = np.empty((ns, nport), dtype=np.complex128)
                sparse = np.linspace(0, 1, nz)
                dense = np.linspace(0, 1, ns)
                for i in range(nport):
                    Z0s_out[:, i] = np.interp(dense, sparse, Z0s[:, i])
                Z0s = Z0s_out
            Smatrix = renormalise_s(Smatrix, Z0s, Z0ref)

        generate_touchstone(
            filename, frequencies, Smatrix, format, custom_comments, funit
        )

        logger.info("Export complete!")