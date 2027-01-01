from ....selection import Selection, FaceSelection
from ....cs import CoordinateSystem, Axis, _parse_axis
from ....coord import Line
from ....geometry import GeoSurface, GeoObject
from ....const import Z0,EPS0, MU0
from ....cs import GCS
from ...._global import _GlobalHandler
from ....attributes import LumpedPortAttribute

from emsutil import Saveable
from typing import Literal
import numpy as np
from .boundary_conditions import RobinBC
from typing import Generator, Callable
from loguru import logger
from collections import defaultdict
from .portmode import PortMode


class BoundaryConditionError(Exception):
    pass

############################################################
#                     UTILITY FUNCTIONS                    #
############################################################


def _inner_product(
    function: Callable, x: np.ndarray, y: np.ndarray, z: np.ndarray, ax: Axis
) -> float:
    Exyz = function(x, y, z)
    return np.sum(Exyz[0, :] * ax.x + Exyz[1, :] * ax.y + Exyz[2, :] * ax.z)


class PortBC(RobinBC, Saveable):
    Zvac: float = Z0
    _color: str = "#e1bd1c"
    _texture: str = "tex5.png"
    _name: str = "PortBC"
    dim: int = 2
    # [Written by Claude] Treat the port face as homogeneous without checking its materials (see assume_homogeneous)
    _assume_homogeneous: bool = False

    def __init__(self, face: FaceSelection | GeoSurface):
        """(DO NOT USE) A generalization of the Port boundary condition.

        DO NOT USE THIS TO DEFINE PORTS. This class is only indeded for
        class inheritance and type checking.

        Args:
            face (FaceSelection | GeoSurface): The port face
        """
        super().__init__(face)
        self.port_number: int = -1
        self.cs: CoordinateSystem = GCS
        self.selected_mode: int = 0
        self.port_modes: dict[int, tuple[complex, ...]] = {1: (1.0 + 0.0j,)}
        self.Z0: complex | float | None = None
        self.active: bool | None = False
        self.driven: bool = True
        self.power: float = 1.0
        self.v_integration: bool = False
        self.voltage_integration_line: list[Line] = []
        self.current_integration_line: list[Line] = []

    @property
    def voltage(self) -> complex | None:
        """The port voltage, None if it is not defined for this port type."""
        return None

    # [Written by Claude]
    def assume_homogeneous(self, active: bool = True) -> "PortBC":
        """Treat the port face as one homogeneous material, without checking the materials on it.

        The modes of a homogeneous port are solved once and scaled analytically to the other frequencies:
        β² = β_ref² + εr·μr (k0² - k0_ref²) for TE and TM modes (with the mean εr·μr of the face), β ∝ k0 for TEM
        modes, which keeps the effective permittivity of a quasi-TEM line. The mode shapes are taken frequency
        independent, so dispersion of an inhomogeneous line (microstrip at a high frequency·thickness) is ignored.

        Changing the setting clears the modes computed so far. It has no effect on ports without a modal analysis.

        Args:
            active (bool, optional): Whether to assume a homogeneous port face. Defaults to True.

        Returns:
            PortBC: This port
        """
        active = bool(active)
        if active != self._assume_homogeneous and hasattr(self, "clear_modes"):
            self.clear_modes()
        self._assume_homogeneous = active
        return self

    def smatrix_index(self, mode_nr: int = 1) -> int | float:
        """The S-matrix index of port mode mode_nr, to read the results with (data.scalar.grid.S(i, j)).

        A port with one mode has its port number as index. With more modes the index is port.mode: 1.1, 1.2, ...
        and from 10 modes on the mode number has two digits: 1.01, 1.02, ..., 1.12.

        Args:
            mode_nr (int, optional): The port mode number (1-based). Defaults to 1.

        Returns:
            int | float: The S-matrix index
        """
        return self._gen_port_number(mode_nr)

    def _gen_port_number(self, mode_nr: int) -> int | float:
        if len(self.port_modes) == 1:
            return self.port_number
        # [Written by Claude] Zero-pad the mode number when the port has 10 or more modes: otherwise mode 10 gives
        # float("1.10") == 1.1, the label of mode 1 (20 gives 1.2, ...), and the S-matrix silently overwrites the
        # entries of those modes. Ports with up to 9 modes keep the labels 1.1 ... 1.9. (From asirinelli's 2.8.9 patch)
        width = len(str(max(self.port_modes)))
        return float(f"{self.port_number}.{mode_nr:0{width}d}")

    def _iter_port_numbers(self) -> Generator[tuple[int | float, int], None, None]:
        """Iterates over all the mode/port numbers to include.

        Returns:
            _type_: _description_

        Yields:
            Generator[int | float, None, None]: _description_
        """
        if len(self.port_modes) == 1:
            yield self.port_number, 1
        else:
            for number in sorted(self.port_modes.keys()):
                yield self._gen_port_number(number), number

    def _iter_modes(
        self, k0: float
    ) -> Generator[tuple[int | float, Callable], None, None]:
        if len(self.port_modes) == 1:

            def Ufunc(x, y, z):
                return self.get_Uinc(x, y, z, k0)

            yield self.port_number, Ufunc
        else:
            for mode_nr in sorted(self.port_modes.keys()):

                def Ufunc(x, y, z):
                    return self.get_Uinc(x, y, z, k0, mode_nr=mode_nr)

                yield self._gen_port_number(mode_nr), Ufunc

    # [Written by Claude] Per mode properties used by the S-parameter post processing. Ports whose modes
    # differ in β (WavePort, FloquetPort) override these.
    _self_normalized: bool = False  # the port modes are normalized to 1 W already (no power correction)

    def mode_beta(self, k0: float, mode_nr: int = 1) -> complex:
        """The propagation constant of port mode mode_nr."""
        return self.get_beta(k0)

    def mode_Z0(self, k0: float, mode_nr: int = 1) -> complex | float | None:
        """The characteristic impedance of port mode mode_nr."""
        return self.portZ0(k0)

    def is_propagating(self, k0: float, mode_nr: int = 1) -> bool:
        """Whether port mode mode_nr carries power at k0 (else its S-parameters are amplitude ratios)."""
        return True

    def sparam_projection(
        self,
        nodes: np.ndarray,
        tri_vertices: np.ndarray,
        mode_nr: int,
        active: bool,
        k0: float,
        fieldf: Callable,
        gq_order: int = 5,
    ) -> tuple[complex, complex] | None:
        """The pair (outgoing mode amplitude integral, mode norm integral) of a port with its own projection,
        or None for the default conjugate projection (sparam_field_power / sparam_mode_power)."""
        return None

    def get_basis(self) -> np.ndarray:
        """The basis of the local port coordinate system.

        Returns:
            np.ndarray: The (3, 3) basis matrix
        """
        return self.cs._basis

    def get_inv_basis(self) -> np.ndarray:
        """The inverse basis of the local port coordinate system.

        Returns:
            np.ndarray: The (3, 3) inverse basis matrix
        """
        return self.cs._basis_inv

    def portZ0(self, k0: float) -> complex | float | None:
        """Returns the port characteristic impedance given a phase constant

        Args:
            k0 (float): The phase constant

        Returns:
            complex | float | None: The port impedance
        """
        return self.Z0

    @property
    def mode_number(self) -> int:
        """The (1-based) number of the selected port mode."""
        return self.selected_mode + 1

    def get_beta(self, k0) -> float:
        """Return the out of plane propagation constant. βz.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            float: The out of plane propagation constant βz (rad/m)
        """
        return k0

    def get_gamma(self, k0) -> complex:
        """Computes the γ-constant for matrix assembly. This constant is required for the Robin boundary condition.

        Args:
            k0 (float): The free space propagation constant.

        Returns:
            complex: The γ-constant
        """
        return 1j * self.get_beta(k0)

    def get_Uinc(
            self,
            x_global: np.ndarray,
            y_global: np.ndarray,
            z_global: np.ndarray,
            k0: float,
            mode_nr: int = 1,
        ) -> np.ndarray:
            """The incident field excitation term of the port at global coordinates.

            Args:
                x_global (np.ndarray): The global X-coordinates
                y_global (np.ndarray): The global Y-coordinates
                z_global (np.ndarray): The global Z-coordinates
                k0 (float): The free space propagation constant
                mode_nr (int, optional): The port mode number. Defaults to 1.

            Returns:
                np.ndarray: The (3, N) excitation field
            """
            return (
                -2
                * 1j
                * self.get_beta(k0)
                * self.port_mode_3d_global(
                    x_global, y_global, z_global, k0, mode_nr=mode_nr
                )
            )
    
    def port_mode_3d(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        k0: float,
        which: Literal["E", "H"] = "E",
        mode_nr: int = 1,
    ) -> np.ndarray:
        """Compute the port mode field in local coordinates (XY) + Z out of plane.

        Args:
            xs (np.ndarray): The local X-coordinates
            ys (np.ndarray): The local Y-coordinates
            k0 (float): The free space propagation constant
            which (Literal["E", "H"], optional): Which field to return. Defaults to "E".
            mode_nr (int, optional): The port mode number. Defaults to 1.

        Returns:
            np.ndarray: The (3, N) port mode field in local coordinates
        """
        raise NotImplementedError("port_mode_3d not implemented for Port class")

    def port_mode_3d_global(
        self,
        x_global: np.ndarray,
        y_global: np.ndarray,
        z_global: np.ndarray,
        k0: float,
        which: Literal["E", "H"] = "E",
        mode_nr: int = 1,
    ) -> np.ndarray:
        """Compute the port mode field for global xyz coordinates.

        Args:
            x_global (np.ndarray): The global X-coordinates
            y_global (np.ndarray): The global Y-coordinates
            z_global (np.ndarray): The global Z-coordinates
            k0 (float): The free space propagation constant
            which (Literal["E", "H"], optional): Which field to return. Defaults to "E".
            mode_nr (int, optional): The port mode number. Defaults to 1.

        Returns:
            np.ndarray: The (3, N) port mode field in global coordinates
        """
        xl, yl, _ = self.cs.in_local_cs(x_global, y_global, z_global)
        Ex, Ey, Ez = self.port_mode_3d(xl, yl, k0, mode_nr=mode_nr)
        Exg, Eyg, Ezg = self.cs.in_global_basis(Ex, Ey, Ez)
        return np.array([Exg, Eyg, Ezg])


class ModalPort(PortBC, Saveable):
    _include_stiff: bool = True
    _include_mass: bool = False
    _include_force: bool = True
    _color: str = "#e1bd1c"
    _texture: str = "tex5.png"
    _name: str = "ModalPort"
    dim: int = 2

    def __init__(
        self,
        face: FaceSelection | GeoSurface,
        port_number: int,
        cs: CoordinateSystem | None = None,
        power: float = 1,
        modetype: Literal["TE", "TM", "TEM","any"] | None = None,
        number_of_modes: int = 1,
        impedance_definition: Literal["PV", "PI", "VI"] = "PV",
        assume_homogeneous: bool = False,
        target_neff: float | None = None,
    ):
        """Generes a ModalPort boundary condition for a port that requires eigenmode solutions for the mode.

        The boundary condition requires a FaceSelection (or GeoSurface related) object for the face and a port
        number.
        If the face coordinate system is not provided a local coordinate system will be derived automatically
        by finding the plane that spans the face nodes with minimial out-of-plane error.

        All modal ports require the execution of a .modal_analysis() by the physics class to define
        the port mode.

        The modes are solved as few times as possible. On a homogeneous, lossless and non-dispersive port face
        they are solved once and scaled analytically to the other frequencies, otherwise at every frequency.

        Args:
            face (FaceSelection | GeoSurface): The port mode face
            port_number (int): The port number as an integer
            cs (CoordinateSystem, optional): The local coordinate system of the port face. Defaults to None.
            power (float, optional): The radiated power. Defaults to 1.
            modetype (Literal["TE", "TM", "TEM","any"] | None, optional): Force the port mode type (None selects
                automatically). "TE" or "TM" only accepts modes of that type. "TEM" treats every mode as (quasi-)TEM,
                so a quasi-TEM mode that is classified as TE or TM (settings.qtem_limit) still gets a characteristic
                impedance and its sign from the voltage. Defaults to None.
            number_of_modes (int, optional): The number of port modes to compute. Defaults to 1.
            impedance_definition (Literal["PV", "PI", "VI"], optional): How the characteristic impedance is computed: from power and voltage, power and current, or voltage and current. Defaults to "PV".
            assume_homogeneous (bool, optional): Treat the port face as homogeneous without checking its
                materials, see .assume_homogeneous(). Defaults to False.
            target_neff (float | None, optional): The effective mode index β/k0 of the wanted mode. The first
                modal analysis searches around it and the modes are ordered by their distance to it, so mode 1
                is the mode closest to target_neff. At the next frequencies the mode is followed from the
                previous one. None searches around the mean of the largest and smallest εr·μr of the port face
                and orders the modes by β. Defaults to None.
        """
        super().__init__(face)

        self.port_number: int = port_number
        self.active: bool = False
        self.power: float = power
        self.alignment_vectors: list[Axis] = []

        self.selected_mode: int = 0
        self.available_modes: dict[float, list[PortMode]] = defaultdict(list)
        self.port_modes: dict[int | float, tuple[complex, ...]] = dict()

        for i in range(1, number_of_modes + 1):
            vec = [0.0 + 0.0j for _ in range(number_of_modes)]
            vec[i - 1] = 1.0 + 0.0j
            self.port_modes[i] = vec

        self._desired_number_of_modes: int = number_of_modes
        self.forced_modetype: Literal["TE", "TM", "TEM","any"] | None = modetype
        self._assume_homogeneous: bool = bool(assume_homogeneous)
        if target_neff is not None and not target_neff > 0:
            raise ValueError(f"target_neff must be positive, not {target_neff}.")
        self.target_neff: float | None = target_neff
        self.initialized: bool = False
        self._last_k0: float | None = None
        # [Written by Claude] Set by the modal analysis: whether the port face has a single (isotropic) material,
        # and its εr·μr (the mean over the face otherwise).
        self._homogeneous: bool = False
        self._ermur: complex = 1.0
        self._ermur_max: float = 1.0
        # [Written by Claude] The mode set (Microwave3D._port_modes): fixed at k0 = _k0_ref, then scaled to the other
        # frequencies (_scalable, see Microwave3D._port_scalable) or followed by solving (the tracks: per mode the
        # (k0, β²) history and the transverse field). _scalable None: no mode set yet.
        self._scalable: bool | None = None
        self._k0_ref: float | None = None
        self._tracks: list[dict] = []
        # Per frequency the field overlap (CMAC) of each tracked mode with the mode at the previous frequency
        self._track_quality: dict[float, np.ndarray] = {}
        # WavePort(number_of_modes=None): every mode that propagates at the reference frequency
        self._all_propagating: bool = False
        # The surface basis, μr and inward normal of the last port solve
        self._mode_basis: tuple | None = None

        self.plus_terminal: list[tuple[int, int]] = []
        self.minus_terminal: list[tuple[int, int]] = []
        # [Written by Claude] A point on the positive conductor, set for PCB ports (the trace)
        self._signal_point: np.ndarray | None = None
        self.N_mesh_tris: int = 50
        self.impedance_definition: Literal["PV", "PI", "VI"] = impedance_definition

        if cs is None:
            logger.info("Constructing coordinate system from port normal")
            self.cs = Axis(self.selection.normal).construct_cs()  # type: ignore
        else:
            # A copy, because the modal analysis may flip the z-axis of the port coordinate system in place.
            self.cs = cs.copy()
        # self._er: np.ndarray | None = None
        # self._ur: np.ndarray | None = None

        self.voltage_integration_line: list[Line] = []
        self.current_integration_line: list[Line] = []

    def neff_estimate(self, k0: float) -> float | None:
        """The effective index of the first computed port mode.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            float | None: The effective mode index, None if no modes have been computed yet
        """
        if len(self.available_modes) == 0:
            return None
        else:
            return self.get_modes(k0)[0].neff

    @property
    def _size_constraint(self) -> float:
        area = self.selection.area
        return np.sqrt(area / self.N_mesh_tris * 4 / np.sqrt(3))

    def set_integration_line(
        self,
        c1: tuple[float, float, float],
        c2: tuple[float, float, float],
        N: int = 51,
    ) -> None:
        """Define the integration line start and end point

        Args:
            c1 (tuple[float, float, float]): The start coordinate
            c2 (tuple[float, float, float]): The end coordinate
            N (int, optional): The number of integration points. Defaults to 21.
        """
        self.voltage_integration_line.append(Line.from_points(c1, c2, N))

    def reset(self) -> None:
        """Clear all computed modes. The terminal assignment (.set_terminals) is kept."""
        self._island_cache = None
        self._last_k0 = None
        self.clear_modes()

    def portZ0(self, k0: float) -> complex | float | None:
        return self.get_modes(k0)[0].Z0

    def modetype(self, k0: float) -> Literal["TEM", "TE", "TM"]:
        """The mode type of the port.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            Literal["TEM", "TE", "TM"]: The mode type
        """
        return self.get_modes(k0)[0].modetype

    def get_mode_EH(self, k0: float) -> tuple[Callable, Callable, np.ndarray, float]:
        """The E and H field functions of the first port mode.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            tuple[Callable, Callable, np.ndarray, float]: The E-field function, the H-field function and the amplitude (1.0)
        """
        mode = self.get_modes(k0)[0]
        return mode.E_function, mode.H_function, 1.0

    def align_modes(self, *axes: tuple | np.ndarray | Axis) -> None:
        """Set a reriees of Axis objects that define a sequence of mode field
        alignments.

        The modes will be sorted to maximize the inner product: |∬ E(x,y) · ax dS|

        Args:
            *axes (tuple | np.ndarray | Axis): The alignment vectors.
        """
        self.alignment_vectors = [_parse_axis(ax) for ax in axes]

    def set_terminals(
        self,
        positive: Selection | GeoObject | None = None,
        negative: Selection | GeoObject | None = None,
        ground: Selection | GeoObject | None = None,
    ) -> None:
        """Define which objects/faces/selection should be assigned the positive terminal
        and which one the negative terminal.

        The terminal assignment will be used to find an integration line for the impedance calculation.

        Note: Ground is currently unused.

        Args:
            positive (Selection | GeoObject | None, optional): The postive terminal. Defaults to None.
            negative (Selection | GeoObject | None, optional): The negative terminal. Defaults to None.
            ground (Selection | GeoObject | None, optional): The ground terminal (currently unused). Defaults to None.
        """
        if positive is not None:
            self.plus_terminal = positive.dimtags
        if negative is not None:
            self.minus_terminal = negative.dimtags

    @property
    def nmodes(self) -> int:
        """The number of port modes found by the modal analysis."""
        if self._last_k0 is None:
            _GlobalHandler.active().debugcollector.add_report(
                "The modal analysis turned up with no solutions. This can be because:\n"
                " - You assigned the wrong materials to geometries.\n"
                + " - You simulate at a frequency that is too low.\n"
                + " - Your mode face is not appropriately supporting a modal solution."
            )
            raise BoundaryConditionError(
                "ModalPort could find no modes and thus the simulation can't run. Double check your port mode and port geometry to make sure modes exist that aren't in cutoff."
            )
        return len(self.available_modes[self._last_k0])

    @property
    def voltage(self) -> complex:
        """The port mode voltage √Z0 of a unit power mode."""
        mode = self.get_modes(0)[0]
        return np.sqrt(mode.Z0)

    def _check_mode_betas(self) -> None:
        """Performs a check if the port mode vectors are properly configured"""
        if len(self.port_modes) <= 1:
            return
        for k0, modes in self.available_modes.items():
            if len(modes) == 1:
                continue
            betas = [np.real(mode.beta) for mode in modes]
            mean_beta = sum(betas) / len(betas)
            std_beta = (
                sum([(beta - mean_beta) ** 2 for beta in betas]) / len(betas)
            ) ** 0.5
            str_betas = ",".join([f"{beta:.1f}" for beta in betas])
            if std_beta / mean_beta > 1e-2:
                logger.warning(
                    f"A variation in port mode propagation constants (k0={k0:.1f}) of {std_beta / mean_beta * 100:.2f}% is detected. Only multi mode ports with similar"
                    + f"propagation constants are suppored. Betas are {str_betas}"
                )
                _GlobalHandler.active().debugcollector.add_report(
                    "A variation in port mode propagation constants (k0={k0:.1f}) is detected. Only multi mode ports with similar"
                    + f"propagation constants are suppored. Betas are {str_betas}"
                )

    # [Written by Claude]
    def _candidate_key(self, mode: PortMode, k0: float) -> float:
        """The order of the candidate modes of a modal analysis: by the distance of their effective index to
        target_neff if given, else by propagation constant (largest first)."""
        if self.target_neff is not None:
            return abs(np.real(mode.beta) / k0 - self.target_neff)
        return -np.real(mode.beta)

    # [Written by Claude]
    def _order_candidates(self, k0: float, align: bool = False) -> None:
        """Orders the modes stored at k0 (_candidate_key). With align, the modes that match the alignment vectors
        (.align_modes) come first, in the order of the vectors, each with a positive inner product with its vector
        unless a positive terminal voltage already set its sign (PortMode.voltage_signed)."""
        modes = sorted(self.available_modes.get(k0, []), key=lambda m: self._candidate_key(m, k0))
        if not modes:
            self.available_modes.pop(k0, None)
            return
        if align and self.alignment_vectors:
            X, Y, Z = (c.flatten() for c in self.selection.sample(5))
            chosen: list[PortMode] = []
            for ax in self.alignment_vectors:
                # identity, not ==: PortMode is a dataclass with array fields
                rest = [m for m in modes if not any(m is c for c in chosen)]
                if not rest:
                    break
                integrals = [_inner_product(m.E_function, X, Y, Z, ax) for m in rest]
                i = int(np.argmax(np.abs(integrals)))
                if np.real(integrals[i]) < 0 and not rest[i].voltage_signed:
                    logger.debug(f"{self}: mode {len(chosen) + 1} inverted to align with {ax}")
                    rest[i].flip_polarity()
                chosen.append(rest[i])
            modes = chosen + [m for m in modes if not any(m is c for c in chosen)]
        self.available_modes[k0] = modes

    def get_modes(self, k0: float) -> list[PortMode]:
        """Returns a list of mode solution in the form of a PortMode object for a specific k0.

        Args:
            k0 (float): The propagation constant

        Returns:
            list[PortMode]: The requested PortMode object
        """
        options = self.available_modes[
            min(self.available_modes.keys(), key=lambda k: abs(k - k0))
        ]
        return options

    def global_field_function(
        self, k0: float = 0, which: Literal["E", "H"] = "E", mode_nr: int = 1
    ) -> Callable:
        """The field function used to compute the E-field.
        This field-function is defined in global coordinates (not local coordinates).

        Args:
            k0 (float): The free space propagation constant
            which (Literal["E", "H"], optional): Which field to return. Defaults to "E".
            mode_nr (int, optional): The port mode number. Defaults to 1.

        Returns:
            Callable: A function f(x, y, z) that returns the (3, N) mode field
        """
        modes = self.get_modes(k0)

        if which == "E":

            def modef(x, y, z):
                amplitudes = self.port_modes[mode_nr]
                out = np.zeros((3, x.shape[0]), dtype=np.complex128)
                for amp, mode in zip(amplitudes, modes):
                    if amp == 0:
                        continue
                    out += amp * (mode.E_function(x, y, z))
                return out

            return modef
        elif which == "Exy":

            def modef(x, y, z):
                amplitudes = self.port_modes[mode_nr]
                out = np.zeros((3, x.shape[0]), dtype=np.complex128)
                for amp, mode in zip(amplitudes, modes):
                    if amp == 0:
                        continue
                    out += amp * (mode.E_function.calcExy(x, y, z))
                return out

            return modef
        elif which == "gradE":

            def modef(x, y, z):
                amplitudes = self.port_modes[mode_nr]
                out = np.zeros((3, x.shape[0]), dtype=np.complex128)
                for amp, mode in zip(amplitudes, modes):
                    if amp == 0:
                        continue
                    out += amp * (mode.E_function.calcEzGrad(x, y, z))
                return out

            return modef
        elif which == "modprof":

            def modef(x, y, z):
                amplitudes = self.port_modes[mode_nr]
                out = np.zeros((3, x.shape[0]), dtype=np.complex128)
                for amp, mode in zip(amplitudes, modes):
                    if amp == 0:
                        continue
                    out += amp * (mode.E_function.calc_eff_modeprofile(x, y, z))
                return out

            return modef
        elif which == "Ez":

            def modef(x, y, z):
                amplitudes = self.port_modes[mode_nr]
                out = np.zeros((3, x.shape[0]), dtype=np.complex128)
                for amp, mode in zip(amplitudes, modes):
                    if amp == 0:
                        continue
                    out += amp * (mode.E_function.calcEz(x, y, z))
                return out

            return modef
        else:

            def modef(x, y, z):
                amplitudes = self.port_modes[mode_nr]
                out = np.zeros((3, x.shape[0]), dtype=np.complex128)
                for amp, mode in zip(amplitudes, modes):
                    if amp == 0:
                        continue
                    out += amp * (mode.H_function(x, y, z))
                return out

            return modef

    def clear_modes(self) -> None:
        """Clear all port mode data, also the mode set and its tracks."""
        self.available_modes = dict()
        self.initialized = False
        self._scalable = None
        self._k0_ref = None
        self._tracks = []
        self._track_quality = {}

    # [Written by Claude]
    def _discard_modes_at(self, k0: float) -> None:
        """Removes the modes stored for k0, so a new modal analysis at k0 replaces them instead of adding to them."""
        if k0 in self.available_modes:
            logger.debug(f"{self}: replacing the {len(self.available_modes[k0])} modes stored for k0={k0:.3f} rad/m")
            del self.available_modes[k0]
            if self._last_k0 == k0:
                # [Written by Claude] the new analysis may find none (below cutoff): the nearest modes stay in use
                self._last_k0 = min(self.available_modes, key=lambda k: abs(k - k0)) if self.available_modes else None

    def try_add_mode(
        self,
        field: np.ndarray,
        E_function: Callable,
        H_function: Callable,
        beta: float,
        k0: float,
        freq: float,
    ) -> PortMode | None:
        """Add a mode function to the ModalPort

        Args:
            field (np.ndarray): The field value array
            E_function (Callable): The E-field callable
            H_function (Callable): The H-field callable
            beta (float): The out-of-plane propagation constant
            k0 (float): The free space phase constant
            freq (float): The frequency of the port mode

        Returns:
            PortMode: The port mode object.
        """
        mode = PortMode(field, E_function, H_function, k0, beta, freq=freq)
        # Evanescent modes (Re(beta) ~ 0) carry no power and cannot be power normalized.
        if mode.energy * np.real(beta) < 1e-8:
            logger.debug(f"Ignoring mode due to a low mode energy or no propagation: energy {mode.energy}, beta {beta}")
            return None
        self.available_modes.setdefault(k0, []).append(mode)
        self.initialized = True
        self._last_k0 = k0
        return mode

    def get_basis(self) -> np.ndarray:
        return self.cs._basis

    def get_inv_basis(self) -> np.ndarray:
        return self.cs._basis_inv

    ############################################################
    #                   MODE SET AND TRACKING                  #
    ############################################################

    @property
    def solved_frequencies(self) -> list[float]:
        """The frequencies at which the port modes have been computed."""
        return [k * 299792458 / (2 * np.pi) for k in self.available_modes]

    def _set_number_of_modes(self, n: int) -> None:
        """Sets the number of port modes (and their S-matrix indices)."""
        self._desired_number_of_modes = n
        self.port_modes = {
            i: [1.0 + 0.0j if j == i - 1 else 0.0 + 0.0j for j in range(n)] for i in range(1, n + 1)
        }

    def _fix_mode_set(self, k0: float) -> None:
        """Fixes the port modes from the candidate modes at k0 (the reference frequency) and starts their tracks:
        the modes that match the alignment vectors, then the first by _candidate_key, number_of_modes in total.

        Args:
            k0 (float): The free space propagation constant of the candidate modes
        """
        self._order_candidates(k0, align=True)
        cands = self.available_modes.get(k0, [])
        if self._all_propagating:
            self._set_number_of_modes(max(sum(np.real(m.beta**2) > 0 for m in cands), 1))
        N = self._desired_number_of_modes
        if len(cands) > N and abs(cands[N].beta**2 - cands[N - 1].beta**2) < 1e-3 * self._ermur_max * k0**2:
            logger.warning(
                f"{self}: port modes {N} and {N + 1} have the same propagation constant. With only one of them "
                f"the port cannot absorb all fields of this β; include both (number_of_modes={N + 1})."
            )
        chosen = cands[:N]
        self.available_modes[k0] = chosen
        self._k0_ref = k0
        self._tracks = [{k0: (complex(m.beta**2), m.modefield[: m._nxy].copy())} for m in chosen]
        for i, m in enumerate(chosen):
            logger.info(f"{self}: mode {i + 1} = {m.modetype}, β = {complex(m.beta):.2f} rad/m")

    def _predict_beta2(self, k0: float) -> np.ndarray:
        """Per tracked mode the β² at k0 predicted with the secant in k0² through the two nearest computed
        frequencies. With one frequency the slope is εr·μr, which is exact for a homogeneous port face."""
        preds = []
        for track in self._tracks:
            ks = sorted(track, key=lambda k: abs(k - k0))
            k1 = ks[0]
            b1 = track[k1][0]
            # The mean of a sweep, where it starts, may be its middle frequency up to rounding: no slope between the two
            k2 = next((k for k in ks[1:] if abs(k - k1) > 1e-6 * k1), None)
            slope = self._ermur if k2 is None else (b1 - track[k2][0]) / (k1**2 - k2**2)
            preds.append(b1 + slope * (k0**2 - k1**2))
        return np.array(preds)

    # [Written by Claude]
    def _predict_line_beta2(self, k0: float, preds: np.ndarray) -> np.ndarray:
        """The β² at k0 of the tracked modes that _predict_beta2 puts below cutoff, if they are modes of a line.

        The effective permittivity β²/k0² of a quasi-TEM mode (microstrip, coplanar line) rises with frequency, so the
        secant of β² over k0² through two frequencies turns negative far below them. But such a mode has no cutoff: it
        is expected with the β²/k0² of the nearest computed frequency.

        Args:
            k0 (float): The free space propagation constant
            preds (np.ndarray): The predicted β² of the tracked modes (_predict_beta2)

        Returns:
            np.ndarray: The β² of these modes, and preds for the other modes
        """
        lines = preds.copy()
        for i, track in enumerate(self._tracks):
            k1 = min(track, key=lambda k: abs(k - k0))
            if np.real(preds[i]) <= 0 < np.real(track[k1][0]):
                lines[i] = track[k1][0] * (k0 / k1) ** 2
        return lines

    # [Written by Claude]
    def _prediction_error(self, k0: float, preds: np.ndarray, beta2: np.ndarray) -> np.ndarray:
        """The distance of each candidate β² (columns) to the predicted β² of each tracked mode (rows), relative to
        the largest εr·μr of the port face times k0²."""
        lines = self._predict_line_beta2(k0, preds)
        error = np.minimum(np.abs(beta2[None, :] - preds[:, None]), np.abs(beta2[None, :] - lines[:, None]))
        return error / (self._ermur_max * k0**2)

    # [Written by Claude]
    def _pick_candidates(
        self, k0: float, beta2: np.ndarray, fields: np.ndarray, ids: np.ndarray, overlap: float
    ) -> np.ndarray:
        """Of all modes that the eigen solver found at k0 those that continue the tracked modes, one for each, matched
        as in _continue_tracks. The modes closest to the predictions alone need not contain them: after the reference
        frequency the prediction is rough, and the modes of the box around a line lie in between.

        Args:
            k0 (float): The free space propagation constant of the modes
            beta2 (np.ndarray): Their β²
            fields (np.ndarray): Their transverse field coefficients, one column per mode (any scale and phase)
            ids (np.ndarray): The coefficients of a mode field that the rows of fields are
            overlap (float): The least overlap (CMAC) with the tracked mode

        Returns:
            np.ndarray: The columns of the chosen modes in the given order, fewer than the tracked modes if some of
                them are not among the modes found
        """
        from scipy.optimize import linear_sum_assignment

        refs = np.array([track[min(track, key=lambda k: abs(k - k0))][1][ids] for track in self._tracks])
        norms = np.outer(np.linalg.norm(refs, axis=1), np.linalg.norm(fields, axis=0))
        cmac = np.abs(refs.conj() @ fields) ** 2 / norms**2
        error = self._prediction_error(k0, self._predict_beta2(k0), beta2)
        rows, cols = linear_sum_assignment(-cmac + 0.5 * error)
        # Modes with the same β² may return in another combination: the overlap with all of them counts
        same = np.abs(beta2[cols][:, None] - beta2[None, :]) < 1e-3 * self._ermur_max * k0**2
        return np.sort(cols[np.sum(cmac[rows] * same, axis=1) >= overlap])

    def _continue_tracks(self, k0: float, preds: np.ndarray) -> None:
        """Matches the candidate modes at k0 to the tracked modes and makes them the port modes at k0.

        Every tracked mode is assigned a candidate by the overlap of the transverse fields with the mode at
        the nearest computed frequency (CMAC) and the distance to the predicted β². The phase of each mode
        is aligned with that mode, so the modes, and the S-parameters, vary smoothly with frequency.

        Args:
            k0 (float): The free space propagation constant of the candidate modes
            preds (np.ndarray): The predicted β² of the tracked modes (_predict_beta2)
        """
        from scipy.optimize import linear_sum_assignment

        cands = self.available_modes[k0]
        refs = [track[min(track, key=lambda k: abs(k - k0))][1] for track in self._tracks]
        vecs = [m.modefield[: m._nxy] for m in cands]
        overlap = np.array([[np.vdot(r, v) for v in vecs] for r in refs])
        norms = np.outer([np.linalg.norm(r) for r in refs], [np.linalg.norm(v) for v in vecs])
        cmac = np.abs(overlap) ** 2 / norms**2
        b2 = np.array([complex(m.beta**2) for m in cands])
        rows, cols = linear_sum_assignment(-cmac + 0.5 * self._prediction_error(k0, preds, b2))

        chosen = []
        for m_i, c_i in zip(rows, cols):
            mode = cands[c_i]
            if cmac[m_i, c_i] < 0.7:
                logger.warning(
                    f"{self}: mode {m_i + 1} at k0 = {k0:.2f} overlaps only {cmac[m_i, c_i]:.2f} with the mode at "
                    "the previous frequency. Use more frequency points if the S-parameters jump."
                )
            phase = np.conj(overlap[m_i, c_i]) / abs(overlap[m_i, c_i])
            mode.E_function.constant *= phase
            mode.H_function.constant *= phase
            chosen.append(mode)
            self._tracks[m_i][k0] = (complex(mode.beta**2), mode.modefield[: mode._nxy] * phase)
            logger.debug(
                f"{self}: mode {m_i + 1}: β² = {b2[c_i]:.1f} (predicted {preds[m_i]:.1f}), CMAC {cmac[m_i, c_i]:.3f}"
            )
        self.available_modes[k0] = chosen
        self._track_quality[k0] = cmac[rows, cols]

    def _mode(self, k0: float, mode_nr: int) -> PortMode:
        modes = self.get_modes(k0)
        return modes[min(mode_nr, len(modes)) - 1]

    def get_beta(self, k0: float, mode_nr: int = 1) -> complex:
        """The propagation constant of port mode mode_nr (1-based) at k0, from the mode of the nearest frequency
        with PortMode.beta_at: also between solved frequencies, and β = -jα below cutoff."""
        return self._mode(k0, mode_nr).beta_at(k0, self._ermur)

    def get_gamma(self, k0: float) -> complex:
        # [Written by Claude] The Robin coefficient of the first mode times 1/μr of the port face: jβ for TE and TEM
        # modes, j k²/β for TM modes (e.g. a waveguide with PMC walls). It used to be jβ for every mode and without
        # 1/μr, which reflected TM modes and every mode of a port in magnetic material.
        # γ = jβ + c with c = ∫∇e_z·e_t dS / ∫e_t·e_t dS = -j kc²/β for a TM mode. A mode taken from another
        # frequency (below cutoff, see Microwave3D._scale_port_modes) keeps its kc², so c scales with 1/β.
        mode = self.get_modes(k0)[0]
        beta = self.get_beta(k0)
        gamma = 1j * beta + (mode.robin_gamma() - 1j * mode.beta) * mode.beta / beta
        return gamma * mode.urinv_t()

    # [Written by Claude]
    def get_Uinc(
        self,
        x_global: np.ndarray,
        y_global: np.ndarray,
        z_global: np.ndarray,
        k0: float,
        mode_nr: int = 1,
    ) -> np.ndarray:
        """The incident field excitation term -2γ e of the port (see get_gamma) at global coordinates."""
        return -2 * self.get_gamma(k0) * self.port_mode_3d_global(x_global, y_global, z_global, k0, mode_nr=mode_nr)

    def port_mode_3d(
        self,
        x_local: np.ndarray,
        y_local: np.ndarray,
        k0: float,
        which: Literal["E", "H"] = "E",
        mode_nr: int = 1,
    ) -> np.ndarray:
        x_global, y_global, z_global = self.cs.in_global_cs(
            x_local, y_local, 0 * x_local
        )

        Egxyz = self.port_mode_3d_global(
            x_global, y_global, z_global, k0, which=which, mode_nr=mode_nr
        )

        Ex, Ey, Ez = self.cs.in_local_basis(Egxyz[0, :], Egxyz[1, :], Egxyz[2, :])

        Exyz = np.array([Ex, Ey, Ez])
        return Exyz

    def port_mode_3d_global(
        self,
        x_global: np.ndarray,
        y_global: np.ndarray,
        z_global: np.ndarray,
        k0: float,
        which: Literal["E", "H", "gradE"] = "E",
        mode_nr: int = 1,
    ) -> np.ndarray:
        Ex, Ey, Ez = self.global_field_function(k0, which, mode_nr)(
            x_global, y_global, z_global
        )
        Exyz = np.array([Ex, Ey, Ez])
        return Exyz


# [Written by Claude] WavePort replaces WavePortIH (single mode) and the hertzon MultiModeWavePort.
class WavePort(ModalPort, Saveable):
    _include_stiff: bool = True
    _include_mass: bool = False
    _include_force: bool = True
    _color: str = "#e1bd1c"
    _texture: str = "tex5.png"
    _name: str = "WavePort"
    dim: int = 2
    absorb_rest: bool = False

    def __init__(
        self,
        face: FaceSelection | GeoSurface,
        port_number: int,
        cs: CoordinateSystem | None = None,
        power: float = 1,
        number_of_modes: int | None = 1,
        impedance_definition: Literal["PV", "PI", "VI"] = "PV",
        modetype: Literal["TE", "TM", "TEM", "any"] | None = None,
        assume_homogeneous: bool = False,
        absorb_rest: bool = False,
    ):
        """A wave port that absorbs and excites each of its modes with the mode's own propagation constant.

        The port uses the dense wave port boundary condition (one rank-1 term per mode):

            n×∇×E = Σ_m w_m ∫E_t·w_m dS / ∫e_tm·w_m dS - 2 a_m w_m,    w_m = γ_m e_tm + ∇e_zm

        Because w_m is proportional to h_tm × n, ∫e_tn·w_m dS is the modal orthogonality integral
        ∫(e_n × h_m)·n dS, which vanishes for n ≠ m. Every mode is terminated without reflection, also when
        the modes have different propagation constants, and the S-parameters are extracted with the same
        projection on w_m. Inhomogeneous ports (microstrip, quasi-TEM and hybrid modes) are supported.

        The port modes are fixed by the highest simulation frequency: the number_of_modes modes with the largest
        propagation constant there. The same modes are followed down to the lowest frequency (re-solved at
        every frequency and matched by their field profile), so the S-matrix indices never change. A mode
        that is below cutoff at a frequency stays in the port as an evanescent mode (β = -jα). It is absorbed
        by the port, so the port may be placed close to a discontinuity. Evanescent modes carry no power: they
        are normalized to |1/2 ∬ (e × h)·n dS| = 1 and their S-parameters are amplitude ratios, not power
        ratios.

        On a homogeneous, lossless and non-dispersive port face the modes are solved once at the highest
        frequency and scaled analytically to the other frequencies instead of followed by solving.

        A field that is not one of the port modes meets a magnetic wall at the port and is reflected. That is right
        as long as the port has all modes that propagate. An open line has more: a bend, a taper or a splitter of a
        dielectric waveguide radiates, and what it radiates along the line also arrives at the port. With
        absorb_rest the port absorbs the field that is left without its modes as an absorbing boundary of first
        order (γ = j k0 √(εr/μr) of the material at the port). The port modes do not notice it: they are absorbed
        and excited as before, and the absorbed rest is missing in the S-parameters like any radiated power. Place
        the port away from a discontinuity then, because modes below cutoff lose power in it too.

        Args:
            face (FaceSelection | GeoSurface): The port mode face
            port_number (int): The port number as an integer
            cs (CoordinateSystem | None, optional): The local coordinate system of the port face. Defaults to None.
            power (float, optional): The radiated power. Defaults to 1.
            number_of_modes (int | None, optional): The number of port modes. None includes every mode that
                propagates at the highest frequency. Defaults to 1.
            impedance_definition (Literal["PV", "PI", "VI"], optional): How the characteristic impedance is computed:
                from power and voltage, power and current, or voltage and current. Defaults to "PV".
            modetype (Literal["TE", "TM", "TEM", "any"] | None, optional): Only accept port modes of this type.
                None or "any" accepts all modes. Defaults to None.
            assume_homogeneous (bool, optional): Treat the port face as homogeneous without checking its
                materials, see .assume_homogeneous(). Defaults to False.
            absorb_rest (bool, optional): Absorb the fields that are not one of the port modes, instead of
                reflecting them. Defaults to False.
        """
        super().__init__(
            face,
            port_number,
            cs=cs,
            power=power,
            modetype=modetype,
            number_of_modes=1 if number_of_modes is None else number_of_modes,
            impedance_definition=impedance_definition,
            assume_homogeneous=assume_homogeneous,
        )
        # None: all modes that propagate at the highest frequency, counted by the mode selection
        self._all_propagating: bool = number_of_modes is None
        self.available_modes: dict[float, list[PortMode]] = dict()
        # The tracked modes: per mode the (k0, β²) history and the transverse field of the last frequency.
        self._tracks: list[dict] = []
        # Per frequency the field overlap (CMAC) of each mode with the mode at the previous frequency
        self._track_quality: dict[float, np.ndarray] = {}
        self.absorb_rest = absorb_rest

    def rest_gamma(self, k0: float, er: np.ndarray) -> np.ndarray:
        """The Robin coefficient γ = j k0 √(εr/μr) for the fields that are not a mode of the port (absorb_rest).

        Args:
            k0 (float): The free space wavenumber
            er (np.ndarray): The relative permittivity at the port, one value per triangle

        Returns:
            np.ndarray: γ of every triangle
        """
        # The tiny loss selects the decaying field in a metal without loss (εr < 0)
        return 1j * k0 * np.sqrt(er * self.get_modes(k0)[0].urinv_t() - 1e-12j)

    def _check_mode_betas(self) -> None:
        """Modes with different propagation constants are supported by this port."""
        return

    def _candidate_key(self, mode: PortMode, k0: float) -> float:
        """Candidates by β² (largest first), evanescent modes included."""
        return -np.real(mode.beta**2)

    def _has_mode_set(self, k0: float) -> bool:
        """Whether the candidate modes at k0 contain the full mode set: number_of_modes modes, or with
        number_of_modes=None all propagating modes (once an evanescent mode is found, as the modes come in
        order of β²)."""
        cands = self.available_modes.get(k0, [])
        if self._all_propagating:
            return len(cands) > sum(np.real(m.beta**2) > 0 for m in cands)
        return len(cands) >= self._desired_number_of_modes

    def try_add_mode(
        self,
        field: np.ndarray,
        E_function: Callable,
        H_function: Callable,
        beta: complex,
        k0: float,
        freq: float,
    ) -> PortMode | None:
        """Add a mode candidate, also when it is evanescent.

        Args:
            field (np.ndarray): The field value array
            E_function (Callable): The E-field callable
            H_function (Callable): The H-field callable
            beta (complex): The out-of-plane propagation constant (Im(β) <= 0)
            k0 (float): The free space phase constant
            freq (float): The frequency of the port mode

        Returns:
            PortMode | None: The port mode object.
        """
        mode = PortMode(field, E_function, H_function, k0, beta, freq=freq)
        if mode.energy < 1e-12:
            logger.debug(f"Ignoring mode without field energy: beta {beta}")
            return None
        self.available_modes.setdefault(k0, []).append(mode)
        self.initialized = True
        self._last_k0 = k0
        return mode

    def portZ0(self, k0: float, mode_nr: int = 1) -> complex | float | None:
        return self._mode(k0, mode_nr).Z0

    _self_normalized: bool = True

    def mode_beta(self, k0: float, mode_nr: int = 1) -> complex:
        return self.get_beta(k0, mode_nr)

    def mode_Z0(self, k0: float, mode_nr: int = 1) -> complex | float | None:
        return self.portZ0(k0, mode_nr)

    def is_propagating(self, k0: float, mode_nr: int = 1) -> bool:
        """True if port mode mode_nr carries power at k0 (|Re β| > |Im β|)."""
        beta = complex(self.get_beta(k0, mode_nr))
        return abs(beta.real) > abs(beta.imag)

    def get_Uinc(
        self,
        x_global: np.ndarray,
        y_global: np.ndarray,
        z_global: np.ndarray,
        k0: float,
        mode_nr: int = 1,
    ) -> np.ndarray:
        """Excitation field for the WPBC: -2 (γ e_t + ∇e_z) of the port mode.

        This is the same effective mode profile as the dense WPBC matrix term (assemble_wpbc_multimode),
        including the E_z part of quasi-TEM / hybrid modes. The assembler normally uses the excitation vector
        computed with the matrix term; this is the fallback when the matrix term is not assembled
        (bc._assemble_matrix=False or a PML-backed WPBC).

        Args:
            x_global (np.ndarray): The global X-coordinates
            y_global (np.ndarray): The global Y-coordinates
            z_global (np.ndarray): The global Z-coordinates
            k0 (float): The free space propagation constant
            mode_nr (int, optional): The port mode number. Defaults to 1.

        Returns:
            np.ndarray: The (3, N) excitation field
        """
        return -2 * self.port_mode_3d_global(
            x_global, y_global, z_global, k0, which="modprof", mode_nr=mode_nr
        )

    def get_modepf_kappa(
        self, k0: float, nodes: np.ndarray, tris: np.ndarray
    ) -> tuple[Callable, Callable, complex]:
        """The mode profile function γe_tm + ∇e_zm, the transverse mode field function and kappa of the first mode.

        Args:
            k0 (float): The free space propagation constant
            nodes (np.ndarray): The mesh node coordinates
            tris (np.ndarray): The port face triangle node indices

        Returns:
            tuple[Callable, Callable, complex]: The mode profile function, the transverse mode field function and kappa
        """
        mode = self.get_modes(k0)[0]

        def fmp(x, y, z):
            return mode.E_function.calc_eff_modeprofile(x, y, z)

        def fxy(x, y, z):
            return mode.E_function.calcExy(x, y, z)

        return fmp, fxy, mode.compute_kappa(nodes, tris)

    def get_modepf_kappa_all(
        self, k0: float, nodes: np.ndarray, tris: np.ndarray
    ) -> list[tuple[int | float, Callable, complex]]:
        """The S-matrix index, the mode profile function γ_m e_tm + ∇e_zm and kappa_m of every port mode.

        Args:
            k0 (float): The free space propagation constant
            nodes (np.ndarray): The mesh node coordinates
            tris (np.ndarray): The port face triangle node indices

        Returns:
            list[tuple[int | float, Callable, complex]]: One (S-matrix index, mode profile, kappa) per mode
        """
        modes = self.get_modes(k0)
        out = []
        for (number, mode_nr), mode in zip(self._iter_port_numbers(), modes):
            def fmp(x, y, z, mode=mode):
                return mode.E_function.calc_eff_modeprofile(x, y, z)

            # [Written by Claude] The port term is (1/μr) n×∇×E: scale the mode profile and kappa with 1/μr
            urinv = mode.urinv_t()

            def fmp_ur(x, y, z, fmp=fmp, urinv=urinv):
                return urinv * fmp(x, y, z)

            out.append((number, fmp_ur, urinv * mode.compute_kappa(nodes, tris)))
        return out

    def sparam_projection(
        self,
        nodes: np.ndarray,
        tri_vertices: np.ndarray,
        mode_nr: int,
        active: bool,
        k0: float,
        fieldf: Callable,
        gq_order: int = 5,
    ) -> tuple[complex, complex]:
        """The outgoing amplitude of mode mode_nr, as the pair (∫(E - Q e_m)·w_m dS, ∫e_tm·w_m dS).

        Their ratio is the amplitude of mode m in the field E (Q = 1 removes the incident mode of the
        active port). Unlike the conjugate projection ∫E·e_m* of ModalPort, this projection separates
        modes that are orthogonal in power but not in E_t (coupled microstrip lines).
        """
        from ....mth.integrals import surface_integral

        Q = 1 if active else 0
        const = np.ones((tri_vertices.shape[1],), dtype=np.complex128)

        def field_dot_w(x, y, z):
            w = self.port_mode_3d_global(x, y, z, k0, which="modprof", mode_nr=mode_nr)
            e = self.port_mode_3d_global(x, y, z, k0, which="Exy", mode_nr=mode_nr)
            E = fieldf(x, y, z) - Q * e
            return E[0] * w[0] + E[1] * w[1] + E[2] * w[2]

        def mode_dot_w(x, y, z):
            w = self.port_mode_3d_global(x, y, z, k0, which="modprof", mode_nr=mode_nr)
            e = self.port_mode_3d_global(x, y, z, k0, which="Exy", mode_nr=mode_nr)
            return e[0] * w[0] + e[1] * w[1] + e[2] * w[2]

        return (
            surface_integral(nodes, tri_vertices, field_dot_w, const, gq_order=gq_order),
            surface_integral(nodes, tri_vertices, mode_dot_w, const, gq_order=gq_order),
        )


# [Written by Claude]
class WavePortIH(WavePort, Saveable):
    _name: str = "WavePortIH"

    def __init__(
        self,
        face: FaceSelection | GeoSurface,
        port_number: int,
        cs: CoordinateSystem | None = None,
        power: float = 1,
        number_of_modes: int = 1,
        impedance_definition: Literal["PV", "PI", "VI"] = "PV",
    ):
        """Deprecated: use WavePort. A WavePort that only accepts TEM (and quasi-TEM) modes.

        Args:
            face (FaceSelection | GeoSurface): The port mode face
            port_number (int): The port number as an integer
            cs (CoordinateSystem | None, optional): The local coordinate system of the port face. Defaults to None.
            power (float, optional): The radiated power. Defaults to 1.
            number_of_modes (int, optional): The number of port modes. Defaults to 1.
            impedance_definition (Literal["PV", "PI", "VI"], optional): How the characteristic impedance is computed:
                from power and voltage, power and current, or voltage and current. Defaults to "PV".
        """
        logger.warning("WavePortIH is deprecated and will be removed, use WavePort(..., modetype='TEM') instead.")
        super().__init__(face, port_number, cs, power, number_of_modes, impedance_definition, modetype="TEM")


# [Written by Claude]
class FloquetPort(PortBC, Saveable):
    _include_stiff: bool = True
    _include_mass: bool = False
    _include_force: bool = True
    _color: str = "#e1bd1c"
    _texture: str = "tex5.png"
    _name: str = "FloquetPort"
    dim: int = 2

    def __init__(
        self,
        face: FaceSelection | GeoSurface,
        port_number: int,
        cs: CoordinateSystem | None = None,
        polarization_deg: float = 0.0,
        power: float = 1.0,
        er: float = 1.0,
        number_of_modes: int | None = 1,
    ):
        """A port on the face of a periodic unit cell that excites and absorbs Floquet modes.

        The fields above a periodic surface are a sum of Floquet harmonics (m, n) with the transverse wave vector
        k_t,mn = k_t,00 + m b1 + n b2 (b1, b2 the reciprocal lattice vectors, k_t,00 set by the scan angle),
        each as a TE and a TM plane wave with k_z,mn = sqrt(εr k0² - |k_t,mn|²). The port absorbs every mode
        of its basis exactly, with the admittance of that mode (γ_TE = j k_z, γ_TM = j εr k0² / k_z), through
        a dense projection term on the port face. The rest of the field sees a first order absorbing
        boundary (γ = j k0 √εr). The TE and TM modes of the (0, 0) harmonic are always in the basis.

        The modes are fixed by the highest simulation frequency, as for the WavePort: a grating mode that
        propagates there stays in the S-matrix at lower frequencies as an evanescent mode (k_z = -jα).
        Propagating modes carry 1 W; evanescent modes are normalized to the same amplitude with |k_z|.

        Args:
            face (FaceSelection | GeoSurface): The port face
            port_number (int): The port number
            cs (CoordinateSystem | None, optional): Not used, the modes are defined in the global XY plane.
                Defaults to None.
            polarization_deg (float, optional): For number_of_modes=1: the polarization of the single port mode,
                0 = TE (S), 90 = TM (P). Defaults to 0.0.
            power (float, optional): The port power. Defaults to 1.0.
            er (float, optional): The relative permittivity of the medium at the port. Defaults to 1.0.
            number_of_modes (int | None, optional): The number of port modes in the S-matrix. 1: one mode of the
                (0, 0) harmonic with the given polarization (both polarizations are still absorbed). 2: TE00 and
                TM00. More: also the grating modes (m, n) ≠ (0, 0), ordered by their cutoff at the highest
                frequency. None: every mode that propagates at the highest frequency. Defaults to 1.
        """
        super().__init__(face)
        if cs is None:
            cs = GCS
        self.port_number: int = port_number
        self.active: bool = False
        self.power: float = power
        self.type: str = "TEM"
        self.er: float = er
        self.cs: CoordinateSystem = cs
        self.scan_theta: float = 0
        self.scan_phi: float = 0
        self.polarization_deg: float = polarization_deg
        self.number_of_modes: int | None = number_of_modes
        self.area: float = 1
        self.width: float | None = None
        self.height: float | None = None
        # The two lattice vectors of the cell in the XY plane, set by MWBoundaryConditionSet.floquet_port
        self.lattice: tuple[np.ndarray, np.ndarray] | None = None
        # The z component of the inward normal: the propagation direction of the incident modes
        self._inward_z: float = -1.0
        # The basis modes (m, n, "TE" | "TM") and per S-matrix mode its coefficients on the basis
        self._harmonics: list[tuple[int, int, str]] = [(0, 0, "TE"), (0, 0, "TM")]
        self._coeffs: dict[int, np.ndarray] = {}
        self._set_port_modes(2 if number_of_modes is None else number_of_modes)

    ############################################################
    #                       MODE SELECTION                     #
    ############################################################

    def _set_port_modes(self, n: int) -> None:
        """Sets the S-matrix modes: the polarization mix of the (0, 0) harmonic for n = 1, else the first n basis modes."""
        if n == 1:
            pol = self.polarization_deg * np.pi / 180
            self._coeffs = {1: np.array([np.cos(pol), np.sin(pol)] + [0.0] * (len(self._harmonics) - 2), dtype=complex)}
        else:
            # (before _prepare the basis holds only the (0, 0) modes; the S-matrix indices are known already)
            basis = np.eye(max(n, len(self._harmonics)), dtype=complex)
            self._coeffs = {i: basis[i - 1] for i in range(1, n + 1)}
        self.port_modes = {i: tuple(c) for i, c in self._coeffs.items()}

    def set_polarization(self, polarization_deg: float) -> None:
        """Set the polarization angle of a single mode port from 0deg = S (TE) to 90deg = P (TM).

        Args:
            polarization_deg (float): The polarization angle in degrees
        """
        self.polarization_deg = polarization_deg
        if len(self._coeffs) == 1:
            self._set_port_modes(1)

    def floquet_modes(self) -> list[tuple[int | float, int, int, str]]:
        """The port modes: per mode its S-matrix index, Floquet order (m, n) and polarization ("TE" or "TM").

        The modes are selected at the highest frequency when the simulation runs, so call this after run_sweep().
        A port with number_of_modes=1 has one mode of order (0, 0) whose polarization is "mixed" unless the
        polarization angle is 0 (TE) or 90 (TM) degrees.

        Returns:
            list[tuple[int | float, int, int, str]]: (S-matrix index, m, n, polarization) per port mode
        """
        out = []
        for mode_nr, coeffs in sorted(self._coeffs.items()):
            nonzero = np.flatnonzero(np.abs(coeffs) > 1e-12)
            m, n, pol = self._harmonics[nonzero[0]]
            out.append((self.smatrix_index(mode_nr), m, n, pol if len(nonzero) == 1 else "mixed"))
        return out

    def order_direction(self, freq: float, m: int, n: int) -> tuple[float, float] | None:
        """The direction of Floquet order (m, n) at freq, away from the cell through this port.

        Args:
            freq (float): The frequency in Hz
            m (int): The order along the first lattice vector
            n (int): The order along the second lattice vector

        Returns:
            tuple[float, float] | None: The angles (θ, φ) in degrees from the port normal, None if the order is
            evanescent at freq.
        """
        k0 = 2 * np.pi * freq / 299792458
        kt = self._kt(k0, m, n)
        k = k0 * np.sqrt(self.er)
        if kt @ kt >= k**2:
            return None
        theta = np.degrees(np.arcsin(np.linalg.norm(kt) / k))
        phi = np.degrees(np.arctan2(kt[1], kt[0]))
        return float(theta), float(phi)

    def _reciprocal(self) -> tuple[np.ndarray, np.ndarray]:
        """The reciprocal lattice vectors b1, b2 (b_i · a_j = 2π δ_ij)."""
        if self.lattice is None:
            raise ValueError("FloquetPort: grating modes need the lattice vectors of the cell (use bc.floquet_port).")
        a1, a2 = self.lattice

        def rot(v):
            return np.array([v[1], -v[0]])

        return 2 * np.pi * rot(a2) / (a1 @ rot(a2)), 2 * np.pi * rot(a1) / (a2 @ rot(a1))

    def _kt(self, k0: float, m: int, n: int) -> np.ndarray:
        """The transverse wave vector of harmonic (m, n)."""
        kt = k0 * np.sin(self.scan_theta) * np.array([np.cos(self.scan_phi), np.sin(self.scan_phi)])
        if m or n:
            b1, b2 = self._reciprocal()
            kt = kt + m * b1 + n * b2
        return kt

    def _prepare(self, k0max: float, mesh) -> None:
        """Sets the port geometry and selects the basis modes at the highest frequency (and the current scan angle).

        Args:
            k0max (float): The free space propagation constant at the highest simulation frequency
            mesh (Mesh3D): The mesh, for the inward normal and the area of the port face
        """
        self._inward_z = float(np.sign(mesh.inward_normal(self.tags)[2])) or -1.0
        p = mesh.nodes
        tris = mesh.tris[:, mesh.get_triangles(self.tags)]
        cross = np.cross(p[:, tris[1]] - p[:, tris[0]], p[:, tris[2]] - p[:, tris[0]], axis=0)
        self.area = float(0.5 * np.linalg.norm(cross, axis=0).sum())
        nmodes = self.number_of_modes
        if nmodes is not None and nmodes <= 2:
            self._harmonics = [(0, 0, "TE"), (0, 0, "TM")]
            self._set_port_modes(nmodes)
            return

        k2 = self.er * k0max**2
        b1, b2 = self._reciprocal()
        bmin = min(np.linalg.norm(b1), np.linalg.norm(b2))
        M = int(np.ceil(2 * np.sqrt(k2) / bmin + np.sqrt(nmodes or 1))) + 2
        cands = [(m, n) for m in range(-M, M + 1) for n in range(-M, M + 1) if (m, n) != (0, 0)]
        kt2 = {mn: float(np.sum(self._kt(k0max, *mn) ** 2)) for mn in cands}
        cands.sort(key=lambda mn: (kt2[mn], abs(mn[0]) + abs(mn[1]), mn))
        order = [(0, 0)] + cands  # the specular (0, 0) harmonic first, also when a grating mode has a smaller k_t
        if nmodes is None:
            order = [(0, 0)] + [mn for mn in cands if kt2[mn] < k2]
            nmodes = 2 * len(order)
        else:
            nh = (nmodes + 1) // 2
            if nh < len(order) and nh > 1 and abs(kt2[order[nh]] - kt2[order[nh - 1]]) < 1e-9 * k2:
                logger.warning(
                    f"FloquetPort {self.port_number}: {nmodes} modes split a group of grating modes with the same "
                    "propagation constant; the left out modes are only absorbed approximately."
                )
            order = order[:nh]
        self._harmonics = [(m, n, pol) for m, n in order for pol in ("TE", "TM")][:max(nmodes, 2)]
        self._set_port_modes(nmodes)
        logger.debug(f"FloquetPort {self.port_number} modes: {self._harmonics}")

    ############################################################
    #                        MODE FIELDS                       #
    ############################################################

    def _basis_mode(self, k0: float, i: int) -> tuple[np.ndarray, complex, np.ndarray, complex, float]:
        """Of basis mode i: the transverse wave vector, k_z, the unit E_t direction, γ and the amplitude."""
        m, n, pol = self._harmonics[i]
        kt = self._kt(k0, m, n)
        kz = np.sqrt(complex(self.er * k0**2 - kt @ kt))
        if kz.imag > 0:
            kz = np.conj(kz)
        if abs(kz) < 1e-6 * k0:
            logger.warning(f"FloquetPort {self.port_number}: mode {m, n, pol} is at cutoff (Wood anomaly).")
            kz = -1j * 1e-6 * k0
        ktn = np.linalg.norm(kt)
        if ktn > 1e-9 * k0:
            t = kt / ktn
        else:
            t = np.array([np.cos(self.scan_phi), np.sin(self.scan_phi)])
        if pol == "TE":
            u = np.array([-t[1], t[0]])
            gamma = 1j * kz
            amp = np.sqrt(2 * k0 * Z0 * self.power / (self.area * abs(kz)))
        else:
            u = -t
            gamma = 1j * self.er * k0**2 / kz
            amp = np.sqrt(2 * Z0 * abs(kz) * self.power / (self.area * k0 * self.er))
        return kt, kz, u, gamma, amp

    @property
    def n_basis(self) -> int:
        return len(self._harmonics)

    def basis_gamma(self, k0: float, i: int) -> complex:
        """The Robin coefficient γ of basis mode i."""
        return self._basis_mode(k0, i)[3]

    def basis_norm(self, k0: float, i: int) -> float:
        """∬ |e_t,i|² dS of basis mode i."""
        return self._basis_mode(k0, i)[4] ** 2 * self.area

    def basis_field(
        self, k0: float, i: int, x: np.ndarray, y: np.ndarray, which: Literal["E", "Exy", "H"] = "E"
    ) -> np.ndarray:
        """The (3, N) field of basis mode i at global coordinates x, y of the port face."""
        kt, kz, u, _, amp = self._basis_mode(k0, i)
        phase = amp * np.exp(-1j * (kt[0] * x + kt[1] * y))
        kzv = kz * self._inward_z  # the incident mode travels along the inward normal
        ez = 0.0 if self._harmonics[i][2] == "TE" else -(kt @ u) / kzv
        E = np.array([u[0] * phase, u[1] * phase, ez * phase])
        if which == "Exy":
            E[2] = 0
            return E
        if which == "E":
            return E
        if which == "H":
            kv = np.array([kt[0], kt[1], kzv])
            return np.cross(kv, E, axis=0) / (k0 * Z0)
        raise ValueError("Field parameter 'which' must be 'E', 'Exy' or 'H'.")

    def _mode_coeffs(self, mode_nr: int) -> np.ndarray:
        return self._coeffs[mode_nr]

    def get_amplitude(self, k0: float) -> float:
        """The E_t amplitude of the TE00 mode."""
        return self._basis_mode(k0, 0)[4]

    def get_beta(self, k0: float, mode_nr: int = 1) -> complex:
        """The propagation constant k_z of port mode mode_nr (of its first basis mode). Evanescent: k_z = -jα."""
        i = int(np.flatnonzero(self._coeffs[mode_nr])[0])
        return self._basis_mode(k0, i)[1]

    def portZ0(self, k0: float | None = None, mode_nr: int = 1) -> complex | float | None:
        return Z0

    _self_normalized: bool = True

    def mode_beta(self, k0: float, mode_nr: int = 1) -> complex:
        return self.get_beta(k0, mode_nr)

    def mode_Z0(self, k0: float, mode_nr: int = 1) -> complex | float | None:
        return self.portZ0(k0, mode_nr)

    def is_propagating(self, k0: float, mode_nr: int = 1) -> bool:
        """True if port mode mode_nr carries power at k0."""
        beta = complex(self.get_beta(k0, mode_nr))
        return abs(beta.real) > abs(beta.imag)

    def get_gamma(self, k0: float) -> complex:
        """γ of the first order absorbing term for the field outside the mode basis: j k0 √εr.

        The basis modes are absorbed with their own γ by the dense projection term (assemble_floquet_port).
        """
        return 1j * k0 * np.sqrt(self.er)

    def get_Uinc(
        self,
        x_global: np.ndarray,
        y_global: np.ndarray,
        z_global: np.ndarray,
        k0: float,
        mode_nr: int = 1,
    ) -> np.ndarray:
        """The excitation -2 Σ c_i γ_i e_t,i of port mode mode_nr."""
        out = np.zeros((3, np.asarray(x_global).size), dtype=np.complex128)
        for i, c in enumerate(self._coeffs[mode_nr]):
            if c != 0:
                out += -2 * c * self.basis_gamma(k0, i) * self.basis_field(k0, i, x_global, y_global, "Exy")
        return out

    def port_mode_3d_global(
        self,
        x_global: np.ndarray,
        y_global: np.ndarray,
        z_global: np.ndarray,
        k0: float,
        which: Literal["E", "Exy", "H"] = "E",
        mode_nr: int = 1,
    ) -> np.ndarray:
        """Compute the port mode field for global xyz coordinates.

        Args:
            x_global (np.ndarray): The global X-coordinates
            y_global (np.ndarray): The global Y-coordinates
            z_global (np.ndarray): The global Z-coordinates
            k0 (float): The free space propagation constant
            which (Literal["E", "Exy", "H"], optional): Which field to return. Defaults to "E".
            mode_nr (int, optional): The port mode number. Defaults to 1.

        Returns:
            np.ndarray: The (3, N) port mode field in global coordinates
        """
        out = np.zeros((3, np.asarray(x_global).size), dtype=np.complex128)
        for i, c in enumerate(self._coeffs[mode_nr]):
            if c != 0:
                out += c * self.basis_field(k0, i, x_global, y_global, which)
        return out

    def port_mode_3d(
        self,
        x_local: np.ndarray,
        y_local: np.ndarray,
        k0: float,
        which: Literal["E", "Exy", "H"] = "E",
        mode_nr: int = 1,
    ) -> np.ndarray:
        """The port mode field, with the global X and Y coordinates as local coordinates."""
        return self.port_mode_3d_global(x_local, y_local, 0 * x_local, k0, which, mode_nr)

    def sparam_projection(
        self,
        nodes: np.ndarray,
        tri_vertices: np.ndarray,
        mode_nr: int,
        active: bool,
        k0: float,
        fieldf: Callable,
        gq_order: int = 5,
    ) -> tuple[complex, complex]:
        """The pair (∬ (E - Q e)·e* dS, ∬ e·e* dS) of port mode mode_nr; their ratio is its outgoing amplitude.

        The Floquet modes are orthogonal in ∬ e_m·e_n* dS over the cell, so the conjugate projection separates them.
        """
        from ....mth.integrals import surface_integral

        Q = 1 if active else 0
        const = np.ones((tri_vertices.shape[1],), dtype=np.complex128)

        def field_dot_e(x, y, z):
            e = self.port_mode_3d_global(x, y, z, k0, which="Exy", mode_nr=mode_nr)
            E = fieldf(x, y, z) - Q * e
            return E[0] * np.conj(e[0]) + E[1] * np.conj(e[1])

        norm = sum(abs(c) ** 2 * self.basis_norm(k0, i) for i, c in enumerate(self._coeffs[mode_nr]))
        return surface_integral(nodes, tri_vertices, field_dot_e, const, gq_order=gq_order), norm


class RectangularWaveguide(PortBC, Saveable):
    _include_stiff: bool = True
    _include_mass: bool = False
    _include_force: bool = True
    _color: str = "#e1bd1c"
    _name: str = "RectWG"
    _texture: str = "tex5.png"

    def __init__(
        self,
        face: FaceSelection | GeoSurface,
        port_number: int,
        mode: tuple[int, int] = (1, 0),
        mode_type: Literal["TE", "TM"] = "TE",
        er: float = 1.0,
        cs: CoordinateSystem | None = None,
        dims: tuple[float, float] | None = None,
        power: float = 1,
    ):
        """Creates a rectangular waveguide as a port boundary condition.

        Supports arbitrary TE_mn and TM_mn modes. The mode field is derived
        analytically from the standard rectangular waveguide mode expressions.
        TM modes require both m > 0 and n > 0, since TM_m0 and TM_0n modes are
        identically zero.

        Args:
            face (FaceSelection | GeoSurface): The port boundary face selection
            port_number (int): The port number
            mode (tuple[int, int], optional): The mode number (m, n). Defaults to (1, 0).
            mode_type (Literal["TE", "TM"], optional): The mode family. Defaults to "TE".
            er (float, optional): The Dielectric constant. Defaults to 1.0.
            cs (CoordinateSystem, optional): The local coordinate system. Defaults to None.
            dims (tuple[float, float], optional): The port face. Defaults to None.
            power (float): The port power. Default to 1.
        """
        super().__init__(face)

        self.port_number: int = port_number
        self.active: bool = False
        self.power: float = power
        self.type: str = mode_type
        self.mode: tuple[int, int] = mode
        self.mode_axis: Axis | None = None
        self.er: float = er
        self._polarization: float = 1.0

        m, n = self.mode
        if self.type not in ("TE", "TM"):
            raise ValueError(f"mode_type must be 'TE' or 'TM', got {self.type!r}")
        if m == 0 and n == 0:
            raise ValueError("Mode (0, 0) does not exist for either TE or TM.")
        if self.type == "TM" and (m == 0 or n == 0):
            raise ValueError(
                f"TM modes require m > 0 and n > 0 (got mode=({m}, {n})); "
                "TM_m0 and TM_0n modes are identically zero."
            )

        if dims is None:
            logger.debug(
                f" - Establishing RectangularWaveguide port face based on selection {self.selection}"
            )
            cs, (width, height) = self.selection.rect_basis()  # type: ignore
            self.cs = cs  # type: ignore
            self.dims = (width, height)
            logger.debug(f" - Port CS: {self.cs}")
            logger.debug(
                f" - Detected port {self.port_number} size = {width * 1000:.1f} mm x {height * 1000:.1f} mm"
            )
        else:
            self.dims = dims
            self.cs = cs

        if self.cs is None:
            logger.info(" - Constructing coordinate system from port normal")
            self.cs = Axis(self.selection.normal).construct_cs()
            logger.debug(f" - Port CS: {self.cs}")

    def align_modes(self, axis: Axis) -> None:
        """Defines the positive E-field direction for the fundamental TE mode.

        Args:
            axis (Axis): The alignment vector for the mode
        """
        self.mode_axis = axis
        self._polarization: float = float(np.sign(self.cs.yax.dot(self.mode_axis)))
        if self._polarization == 0.0:
            self._polarization = 1.0

    def get_basis(self) -> np.ndarray:
        return self.cs._basis

    def get_inv_basis(self) -> np.ndarray:
        return self.cs._basis_inv

    def portZ0(self, k0: float) -> complex:
        """Return the modal wave impedance, TE or TM as appropriate.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            complex: The modal wave impedance in Ohm
        """
        beta = self.get_beta(k0)
        omega = k0 * 299792458.0
        if self.type == "TE":
            return omega * MU0 / beta
        elif self.type == "TM":
            return beta / (omega * EPS0 * self.er)
        else:
            raise ValueError(f"Unsupported mode type: {self.type!r}")

    def modetype(self, k0):
        """The mode type of the port.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            Literal["TEM", "TE", "TM"]: The mode type
        """
        return self.type

    def get_amplitude(self, k0: float) -> float:
        """Modal amplitude scaling Ex and Ey such that the mode carries `self.power`.

        Derived by integrating the Poynting flux of the transverse fields over
        the port face and solving for the amplitude at fixed power. Reduces
        exactly to the original TE0n normalisation in that special case.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            float: The mode amplitude
        """
        width, height = self.dims
        m, n = self.mode
        Z0 = self.portZ0(k0)

        if self.type == "TE":
            eps_m = 2.0 if m == 0 else 1.0
            eps_n = 2.0 if n == 0 else 1.0
            bracket = (n * np.pi / height) ** 2 * eps_m + (m * np.pi / width) ** 2 * eps_n
            return np.sqrt(8.0 * self.power * Z0 / (width * height * bracket))
        elif self.type == "TM":
            kc2 = (np.pi * m / width) ** 2 + (np.pi * n / height) ** 2
            return np.sqrt(8.0 * self.power * Z0 / (width * height * kc2))
        else:
            raise ValueError(f"Unsupported mode type: {self.type!r}")

    def get_beta(self, k0: float) -> float:
        """Return the out of plane propagation constant. βz.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            float: The out of plane propagation constant βz (rad/m)
        """
        width = self.dims[0]
        height = self.dims[1]
        beta = np.emath.sqrt(
            self.er * k0**2
            - (np.pi * self.mode[0] / width) ** 2
            - (np.pi * self.mode[1] / height) ** 2
        )
        # [Written by Claude] Below cutoff β = -jα, the decaying mode (np.sqrt of a negative float gave nan)
        return np.conj(beta) if np.imag(beta) > 0 else beta

    def get_gamma(self, k0: float) -> complex:
        """Computes the γ-constant for matrix assembly (Robin boundary condition).

        Args:
            k0 (float): The free space propagation constant

        Returns:
            complex: The γ-constant (j·β)
        """
        return 1j * self.get_beta(k0)


    def port_mode_3d(
        self,
        x_local: np.ndarray,
        y_local: np.ndarray,
        k0: float,
        mode_nr: int = None,
        which: Literal["E", "H"] = "E",
    ) -> np.ndarray:
        """Compute the port mode field in local coordinates (XY) + Z out of plane.

        NOTE: the local coordinate system is centred on the port face
        (x_local, y_local in [-w/2, w/2] x [-h/2, h/2]), whereas the standard
        mode expressions are written for a corner-origin face. The x_local/
        y_local inputs are therefore shifted by half the face dimension
        (xs, ys) before the trig patterns are evaluated.

        TE_mn: Ex ∝ (n/height) cos(mπxs/w) sin(nπys/h)
               Ey ∝ -(m/width) sin(mπxs/w) cos(nπys/h)
               Ez = 0

        TM_mn: Ex ∝ -(m/width) cos(mπxs/w) sin(nπys/h)
               Ey ∝ -(n/height) sin(mπxs/w) cos(nπys/h)
               Ez ∝ sin(mπxs/w) sin(nπys/h)

        Args:
            x_local (np.ndarray): The local X-coordinates
            y_local (np.ndarray): The local Y-coordinates
            k0 (float): The free space propagation constant
            mode_nr (int, optional): The port mode number. Defaults to 1.
            which (Literal["E", "H"], optional): Which field to return. Defaults to "E".

        Returns:
            np.ndarray: The (3, N) port mode field in local coordinates
        """
        width, height = self.dims
        m, n = self.mode
        amplitude = self.get_amplitude(k0)

        # Shift from centred local coords to the corner-origin frame
        # the mode formulas are written in.
        xs = x_local + width / 2.0
        ys = y_local + height / 2.0

        cos_x = np.cos(np.pi * m * xs / width)
        sin_x = np.sin(np.pi * m * xs / width)
        cos_y = np.cos(np.pi * n * ys / height)
        sin_y = np.sin(np.pi * n * ys / height)

        if self.type == "TE":
            Ex = self._polarization * amplitude * (n * np.pi / height) * cos_x * sin_y
            Ey = -self._polarization * amplitude * (m * np.pi / width) * sin_x * cos_y
            Ez = 0.0 * Ex
        elif self.type == "TM":
            beta = self.get_beta(k0)
            kc2 = (np.pi * m / width) ** 2 + (np.pi * n / height) ** 2
            Ex = -self._polarization * amplitude * (m * np.pi / width) * cos_x * sin_y
            Ey = -self._polarization * amplitude * (n * np.pi / height) * sin_x * cos_y
            Ez = self._polarization * amplitude * (kc2 / beta) * sin_x * sin_y
        else:
            raise ValueError(
                f"Unsupported mode type: {self.type!r}; expected 'TE' or 'TM'"
            )

        if which == "E":
            return np.array([Ex, Ey, Ez])
        elif which == "Exy":
            return np.array([Ex, Ey, 0 * Ez])
        elif which == "H":
            Z0 = self.portZ0(k0)
            if self.type == "TE":
                omega = k0 * 299792458.0
                kc2 = (np.pi * m / width) ** 2 + (np.pi * n / height) ** 2
                Hx = Ey / Z0
                Hy = -Ex / Z0
                Hz = self._polarization * amplitude * (kc2 / (omega * MU0)) * cos_x * cos_y
            else:  # TM
                Hx = -Ey / Z0
                Hy = Ex / Z0
                Hz = 0.0 * Ex
            return np.array([Hx, Hy, Hz])
        else:
            raise ValueError(
                f"Field parameter 'which' must be either 'E' or 'H', not {which}"
            )

    def port_mode_3d_global(
        self,
        x_global: np.ndarray,
        y_global: np.ndarray,
        z_global: np.ndarray,
        k0: float,
        mode_nr: int = None,
        which: Literal["E", "H"] = "E",
    ) -> np.ndarray:
        """Compute the port mode field for global xyz coordinates.

        Args:
            x_global (np.ndarray): The global X-coordinates
            y_global (np.ndarray): The global Y-coordinates
            z_global (np.ndarray): The global Z-coordinates
            k0 (float): The free space propagation constant
            mode_nr (int, optional): The port mode number. Defaults to 1.
            which (Literal["E", "H"], optional): Which field to return. Defaults to "E".

        Returns:
            np.ndarray: The (3, N) port mode field in global coordinates
        """
        xl, yl, _ = self.cs.in_local_cs(x_global, y_global, z_global)
        Ex, Ey, Ez = self.port_mode_3d(xl, yl, k0, which=which)
        Exg, Eyg, Ezg = self.cs.in_global_basis(Ex, Ey, Ez)
        return np.array([Exg, Eyg, Ezg])


class CoaxPort(PortBC, Saveable):
    _include_stiff: bool = True
    _include_mass: bool = False
    _include_force: bool = True
    _color: str = "#e1bd1c"
    _name: str = "Coax"
    _texture: str = "tex5.png"

    def __init__(
        self,
        face: FaceSelection | GeoSurface,
        port_number: int,
        rad_in_out: tuple[float, float],
        cs: CoordinateSystem,
        er: float = 1.0,
        power: float = 1,
    ):
        """Creates a coaxial (TEM) port boundary condition with an analytic mode field.

        The TEM mode field is derived analytically from the conductor radii, centered on the origin of the
        provided coordinate system.

        Args:
            face (FaceSelection | GeoSurface): The port boundary face selection
            port_number (int): The port number
            rad_in_out (tuple[float, float]): The inner and outer conductor radius (meters)
            cs (CoordinateSystem): The local coordinate system with its origin at the coax center and Z-axis along the coax.
            er (float, optional): The dielectric constant of the coax filling. Defaults to 1.0.
            power (float, optional): The port power. Defaults to 1.
        """
        super().__init__(face)

        self.port_number: int = port_number
        self.active: bool = False
        self.power: float = power
        self.type: str = "TEM"
        self.er: float = er
        self._polarization: float = 1.0
        self.rad_in_out: tuple[float, float] = rad_in_out
        self.cs: CoordinateSystem = cs
        self.center: np.ndarray = self.cs.origin
        self.normal: Axis = self.cs.zax
        self.N_mesh_tris: int = 50
        # points = self.selection.points

    @property
    def _size_constraint(self) -> float:
        area = self.selection.area
        return np.sqrt(area / self.N_mesh_tris * 4 / np.sqrt(3))

    def get_basis(self) -> np.ndarray:
        return self.cs._basis

    def get_inv_basis(self) -> np.ndarray:
        return self.cs._basis_inv

    def portZ0(self, k0: float) -> complex:
        return k0 * 299792458 * MU0 / self.get_beta(k0)

    def modetype(self, k0):
        """The mode type of the port.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            Literal["TEM", "TE", "TM"]: The mode type
        """
        return self.type

    def get_amplitude(self, k0: float) -> float:
        """The amplitude of the port mode field such that the mode carries the port power.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            float: The mode amplitude
        """
        Zte = Z0
        amplitude = np.sqrt(self.power * 4 * Zte / (self.dims[0] * self.dims[1]))
        return amplitude

    def get_beta(self, k0: float) -> float:
        """Return the out of plane propagation constant. βz.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            float: The out of plane propagation constant βz (rad/m)
        """
        return np.sqrt(self.er) * k0

    def get_gamma(self, k0: float) -> complex:
        """Computes the γ-constant for matrix assembly. This constant is required for the Robin boundary condition.

        Args:
            k0 (float): The free space propagation constant.

        Returns:
            complex: The γ-constant
        """
        return 1j * self.get_beta(k0)



    def port_mode_3d(
        self,
        x_local: np.ndarray,
        y_local: np.ndarray,
        k0: float,
        mode_nr: int = None,
        which: Literal["E", "H"] = "E",
    ) -> np.ndarray:
        """Compute the port mode E-field in local coordinates (XY) + Z out of plane.

        Args:
            x_local (np.ndarray): The local X-coordinates
            y_local (np.ndarray): The local Y-coordinates
            k0 (float): The free space propagation constant
            mode_nr (int, optional): The port mode number. Defaults to 1.
            which (Literal["E", "H"], optional): Which field to return. Defaults to "E".

        Returns:
            np.ndarray: The (3, N) port mode E-field in local coordinates
        """
        # Constants
        eta = Z0 / np.sqrt(self.er)

        Ri, Ro = self.rad_in_out

        pZ0 = (eta / (2 * np.pi)) * np.log(Ro / Ri)

        # 2. Relate Power to Voltage Amplitude: Pout = |V0|^2 / (2 * Z0)
        V0 = np.sqrt(2 * pZ0 * self.power)

        # 3. Geometric calculations
        rho = np.sqrt(x_local**2 + y_local**2)
        phi = np.arctan2(y_local, x_local)

        # 4. Magnitude of Eradial
        E_rho_mag = V0 / (rho * np.log(Ro / Ri))

        # 5. Account for Phase (Propagation along z)
        E_rho = E_rho_mag

        # 6. Convert Cylindrical (rho) to Cartesian (x, y)
        Ex = (E_rho * np.cos(phi)).astype(np.complex128)
        Ey = (E_rho * np.sin(phi)).astype(np.complex128)
        Ez = 0.0 * Ex  # TEM mode has no longitudinal component

        Exyz = np.array([Ex, Ey, Ez])
        if which == "E":
            Exyz = np.array([Ex, Ey, Ez])
            return Exyz
        if which == "Exy":
            Exyz = np.array([Ex, Ey, Ez])
            return Exyz
        elif which == "H":
            Hx = -Ey / eta
            Hy = Ex / eta
            Hz = 0.0 * Hx

            Hxyz = np.array([Hx, Hy, Hz])
            return Hxyz
        else:
            raise ValueError("Field parameter 'which' must be either 'E' or 'H'.")

    def port_mode_3d_global(
        self,
        x_global: np.ndarray,
        y_global: np.ndarray,
        z_global: np.ndarray,
        k0: float,
        mode_nr: int = None,
        which: Literal["E", "H"] = "E",
    ) -> np.ndarray:
        """Compute the port mode field for global xyz coordinates.

        Args:
            x_global (np.ndarray): The global X-coordinates
            y_global (np.ndarray): The global Y-coordinates
            z_global (np.ndarray): The global Z-coordinates
            k0 (float): The free space propagation constant
            mode_nr (int, optional): The port mode number. Defaults to 1.
            which (Literal["E", "H"], optional): Which field to return. Defaults to "E".

        Returns:
            np.ndarray: The (3, N) port mode E-field in global coordinates
        """
        xl, yl, _ = self.cs.in_local_cs(x_global, y_global, z_global)
        Ex, Ey, Ez = self.port_mode_3d(xl, yl, k0, which=which)
        Exg, Eyg, Ezg = self.cs.in_global_basis(Ex, Ey, Ez)
        return np.array([Exg, Eyg, Ezg])


def _f_zero(k0, x, y, z):
    "Zero field function"
    return np.zeros_like(x, dtype=np.complex128)


class UserDefinedPort(PortBC, Saveable):
    _include_stiff: bool = True
    _include_mass: bool = False
    _include_force: bool = True
    _color: str = "#be9f11"
    _name: str = "UserDefined"
    _texture: str = "tex5.png"
    skip_fields = ("_fex", "_fey", "_fez", "_fkz")
    dim: int = 2

    def __init__(
        self,
        face: FaceSelection | GeoSurface,
        port_number: int,
        Ex: Callable | None = None,
        Ey: Callable | None = None,
        Ez: Callable | None = None,
        kz: Callable | None = None,
        power: float = 1.0,
        modetype: Literal["TEM", "TE", "TM"] = "TEM",
        cs: CoordinateSystem | None = None,
    ):
        """Creates a user defined port field

        The UserDefinedPort is defined based on user defined field callables. All undefined callables will default to 0 field or k0.

        All spatial field functions should be defined using the template:
        >>> def Ec(k0: float, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray
        >>>     return #shape like x

        Args:
            face (FaceSelection | GeoSurface): The port boundary face selection
            port_number (int): The port number
            Ex (Callable): The Ex(k0,x,y,z) field
            Ey (Callable): The Ey(k0,x,y,z) field
            Ez (Callable): The Ez(k0,x,y,z) field
            kz (Callable): The out of plane propagation constant kz(k0)
            power (float): The port output power
            modetype (Literal["TEM", "TE", "TM"], optional): The mode type of the port. Defaults to "TEM".
            cs (CoordinateSystem | None, optional): The local coordinate system of the port face. Defaults to None.
        """
        super().__init__(face)
        if cs is None:
            cs = GCS

        self.cs = cs
        self.port_number: int = port_number
        self.active: bool = False
        self.power: float = power
        self.type: str = "TE"
        if Ex is None:
            Ex = _f_zero
        if Ey is None:
            Ey = _f_zero
        if Ez is None:
            Ez = _f_zero
        if kz is None:
            kz = lambda k0: k0

        self._fex: Callable = Ex
        self._fey: Callable = Ey
        self._fez: Callable = Ez
        self._fkz: Callable = kz
        self.type = modetype

    def get_basis(self) -> np.ndarray:
        return self.cs._basis

    def get_inv_basis(self) -> np.ndarray:
        return self.cs._basis_inv

    def modetype(self, k0):
        """The mode type of the port.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            Literal["TEM", "TE", "TM"]: The mode type
        """
        return self.type

    def get_amplitude(self, k0: float) -> float:
        """The amplitude of the port mode field such that the mode carries the port power.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            float: The mode amplitude
        """
        return np.sqrt(self.power)

    def get_beta(self, k0: float) -> float:
        """Return the out of plane propagation constant. βz.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            float: The out of plane propagation constant βz (rad/m)
        """
        return self._fkz(k0)

    def get_gamma(self, k0: float) -> complex:
        """Computes the γ-constant for matrix assembly. This constant is required for the Robin boundary condition.

        Args:
            k0 (float): The free space propagation constant.

        Returns:
            complex: The γ-constant
        """
        return 1j * self.get_beta(k0)


    def port_mode_3d(
        self,
        x_local: np.ndarray,
        y_local: np.ndarray,
        k0: float,
        which: Literal["E", "H"] = "E",
        mode_nr: int = 1,
    ) -> np.ndarray:
        x_global, y_global, z_global = self.cs.in_global_cs(
            x_local, y_local, 0 * x_local
        )

        Egxyz = self.port_mode_3d_global(x_global, y_global, z_global, k0, which=which)

        Ex, Ey, Ez = self.cs.in_local_basis(Egxyz[0, :], Egxyz[1, :], Egxyz[2, :])

        Exyz = np.array([Ex, Ey, Ez])
        return Exyz

    def port_mode_3d_global(
        self,
        x_global: np.ndarray,
        y_global: np.ndarray,
        z_global: np.ndarray,
        k0: float,
        which: Literal["E", "H"] = "E",
        mode_nr: int = 1,
    ) -> np.ndarray:
        """Compute the port mode field for global xyz coordinates.

        Args:
            x_global (np.ndarray): The global X-coordinates
            y_global (np.ndarray): The global Y-coordinates
            z_global (np.ndarray): The global Z-coordinates
            k0 (float): The free space propagation constant
            which (Literal["E", "H"], optional): Which field to return. Defaults to "E".
            mode_nr (int, optional): The port mode number. Defaults to 1.

        Returns:
            np.ndarray: The (3, N) port mode field in global coordinates
        """
        xl, yl, zl = self.cs.in_local_cs(x_global, y_global, z_global)
        Ex = self._fex(k0, xl, yl, zl)
        Ey = self._fey(k0, xl, yl, zl)
        Ez = self._fez(k0, xl, yl, zl)
        Exg, Eyg, Ezg = self.cs.in_global_basis(Ex, Ey, Ez)
        return np.array([Exg, Eyg, Ezg])


class LumpedPort(PortBC, Saveable):
    _include_stiff: bool = True
    _include_mass: bool = False
    _include_force: bool = True
    _size_constraint_is_physical: bool = True  # derived from the physical width/height
    _color: str = "#e1851c"
    _name: str = "LumpedPort"
    _texture: str = "tex5.png"
    dim: int = 2

    def __init__(
        self,
        face: FaceSelection | GeoSurface,
        port_number: int,
        width: float | None = None,
        height: float | None = None,
        direction: Axis | tuple[float, float, float] | None = None,
        power: float = 1,
        Z0: complex | None = None,
    ):
        """Generates a lumped power boundary condition.

        The lumped port boundary condition assumes a uniform E-field along the "direction" axis.
        The port with and height must be provided manually in meters. The height is the size
        in the "direction" axis along which the potential is imposed. The width dimension
        is orthogonal to that. For a rectangular face its the width and for a cyllindrical face
        its the circumpherance.

        Args:
            face (FaceSelection | GeoSurface): The port surface
            port_number (int): The port number
            width (float): The port width (meters).
            height (float): The port height (meters).
            direction (Axis | tuple[float, float, float] | None): The port direction as an Axis object (em.Axis(..) or em.ZAX)
            power (float, optional): The port output power. Defaults to 1.
            Z0 (complex, optional): The port reference impedance; it may be complex (with a positive real part), the
                S-parameters are then power wave S-parameters. Defaults to the impedance of a PCB lumped port face,
                otherwise 50.
        """
        super().__init__(face)

        if width is None:
            if not isinstance(face, GeoObject):
                raise ValueError(
                    f"The width, height and direction must be defined. Information cannot be extracted from {face}"
                )
            if attr := face.properties.get(LumpedPortAttribute):
                width = attr.width
                height = attr.height
                direction = attr.direction
        # [Written by Claude] The impedance of a PCB lumped port face (pcb.lumped_port(..., impedance=...))
        if Z0 is None and isinstance(face, GeoObject) and (attr := face.properties.get(LumpedPortAttribute)):
            Z0 = attr.z0
        if Z0 is None:
            Z0 = 50

        if width is None or height is None or direction is None:
            raise ValueError(
                f"The width, height and direction could not be extracted from {face}"
            )
        # [Written by Claude] A source with Re(Z0) <= 0 has no defined available power
        if np.real(Z0) <= 0:
            raise ValueError(f"The port impedance must have a positive real part, got Z0={Z0}")

        logger.debug(
            f"Lumped port: width={1000 * width:.1f}mm, height={1000 * height:.1f}mm, direction={direction}"
        )  # type: ignore
        self.port_number: int = port_number
        self.active: bool = False
        self.power: float = power
        self.Z0: complex = Z0

        self.width: float = abs(width)
        self.height: float = abs(height)  # type: ignore
        self.Vdirection: Axis = _parse_axis(direction)  # type: ignore
        self.type = "TEM"

        # self.cs = Axis(self.selection.normal).construct_cs()  # type: ignore
        self.cs = GCS
        self.voltage_integration_line: list[Line] = []
        # [Written by Claude] The weight of every integration line in the port voltage (None: equal weights)
        self.voltage_integration_weights: list[float] | None = None
        self.v_integration = True

        # Sanity checks
        if self.width > 0.5 or self.height > 0.5:
            _GlobalHandler.active().debugcollector.add_report(
                f"{self}: A lumped port width/height larger than 0.5m has been detected: width={self.width:.3f}m. Height={self.height:.3f}.m. Perhaps you forgot a unit like mm, um, or mil"
            )

    @property
    def _size_constraint(self) -> float:
        return min(self.width, self.height) / 4

    @property
    def surfZ(self) -> float:
        """The surface sheet impedance for the lumped port

        Returns:
            float: The surface sheet impedance
        """
        return self.Z0 * self.width / self.height

    @property
    def voltage(self) -> float:
        """The incident voltage V⁺ = Vs/2 of the port (peak).

        The port is a source Vs = 2V⁺ in series with Z0. V⁺ = √(2 P Re Z0) makes the available power of the source
        |Vs|²/(8 Re Z0) equal to the port power P, also for a complex Z0. [Written by Claude]

        Returns:
            float: The incident voltage
        """
        return np.sqrt(2 * self.power * np.real(self.Z0))

    # [Written by Claude]
    def power_waves(self, V: complex, active: bool) -> tuple[complex, complex]:
        """The power waves a and b (Kurokawa) of the port for the port voltage V, with |a|² the incident power.

        a = (V + Z0 I) / (2√(2 Re Z0)), b = (V - Z0* I) / (2√(2 Re Z0)), with I the current into the structure:
        I = (Vs - V) / Z0 when the port is driven and -V / Z0 when it is not. For a real Z0, b/a is the voltage
        reflection coefficient; for a complex Z0 it is zero at conjugate match, and 1 - |b/a|² is the accepted power.

        Args:
            V (complex): The port voltage
            active (bool): Whether this port is driven

        Returns:
            tuple[complex, complex]: a and b in √W
        """
        Z = complex(self.Z0)
        Vs = 2 * self.voltage if active else 0.0
        current = (Vs - V) / Z
        norm = 2 * np.sqrt(2 * Z.real)
        return (V + Z * current) / norm, (V - np.conj(Z) * current) / norm

    def get_basis(self) -> np.ndarray:
        return self.cs._basis

    def get_inv_basis(self) -> np.ndarray:
        return self.cs._basis_inv

    def get_beta(self, k0: float) -> float:
        """Return the out of plane propagation constant. βz.

        Args:
            k0 (float): The free space propagation constant

        Returns:
            float: The out of plane propagation constant βz (rad/m)
        """

        return k0

    def get_gamma(self, k0: float) -> complex:
        """Computes the γ-constant for matrix assembly. This constant is required for the Robin boundary condition.

        Args:
            k0 (float): The free space propagation constant.

        Returns:
            complex: The γ-constant
        """
        return 1j * k0 * Z0 / self.surfZ

    def get_Uinc(
        self,
        x_global: np.ndarray,
        y_global: np.ndarray,
        z_global: np.ndarray,
        k0,
        mode_nr: int = 1,
    ) -> np.ndarray:
        Emag = -1j * 2 * k0 * self.voltage / self.height * (Z0 / self.surfZ)
        return Emag * self.port_mode_3d_global(x_global, y_global, z_global, k0)

    def port_mode_3d(
        self,
        x_local: np.ndarray,
        y_local: np.ndarray,
        k0: float,
        which: Literal["E", "H"] = "E",
        mode_nr: int = 1,
    ) -> np.ndarray:
        """Not available for lumped ports (they have no mode field); always raises a RuntimeError.

        Args:
            x_local (np.ndarray): The local X-coordinates
            y_local (np.ndarray): The local Y-coordinates
            k0 (float): The free space propagation constant
            which (Literal["E", "H"], optional): Which field to return. Defaults to "E".
            mode_nr (int, optional): The port mode number. Defaults to 1.
        """
        raise RuntimeError("This function should never be called in this context.")

    def port_mode_3d_global(
        self,
        x_global: np.ndarray,
        y_global: np.ndarray,
        z_global: np.ndarray,
        k0: float,
        which: Literal["E", "H"] = "E",
        mode_nr: int = 1,
    ) -> np.ndarray:
        """Computes the port-mode field in global coordinates.

        The mode field will be evaluated at x,y,z coordinates but projected onto the local 2D coordinate system.
        Additionally, the "which" parameter may be used to request the H-field. This parameter is not always supported.

        Args:
            x_global (np.ndarray): The X-coordinate
            y_global (np.ndarray): The Y-coordinate
            z_global (np.ndarray): The Z-coordinate
            k0 (float): The free space propagation constant
            which (Literal["E","H"], optional): Which field to return. Defaults to 'E'.
            mode_nr (int, optional): The port mode number. Defaults to 1.

        Returns:
            np.ndarray: The E-field in (3,N) indexing.
        """
        ON = np.ones_like(x_global)
        Ex, Ey, Ez = self.Vdirection.np
        return np.array([Ex * ON, Ey * ON, Ez * ON])
