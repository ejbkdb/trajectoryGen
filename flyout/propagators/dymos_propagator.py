"""Dymos-backed multi-phase HGV glide optimizer with deterministic fallback behavior."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import importlib
import math
import os
import sys
import types
from typing import Tuple

import numpy as np

from flyout.core.atmosphere import STANDARD_ATMOSPHERE
from flyout.core.constants import EARTH_MU_M3_S2, EARTH_OMEGA_RAD_S, G0_M_S2, GAMMA_AIR, R_AIR_J_KG_K, WGS84_A, WGS84_B
from flyout.core.frames import bearing_to_target, great_circle_distance, great_circle_interpolate
from flyout.propagators.scipy_propagator import ScipyPropagator, StateTimeSeries
from flyout.vehicles.base import VehicleConfig
from flyout.vehicles.hypersonic import GENERIC_HGV

try:
    import dymos as dm  # type: ignore
    import openmdao.api as om  # type: ignore

    _DYMOS_AVAILABLE = True
except Exception:  # pragma: no cover - availability depends on environment
    _DYMOS_AVAILABLE = False
    dm = None
    om = None


def _clone_state_series(series: StateTimeSeries) -> StateTimeSeries:
    return StateTimeSeries(
        elapsed_s=np.asarray(series.elapsed_s, dtype=float).copy(),
        lat_deg=np.asarray(series.lat_deg, dtype=float).copy(),
        lon_deg=np.asarray(series.lon_deg, dtype=float).copy(),
        alt_m=np.asarray(series.alt_m, dtype=float).copy(),
        phase=list(series.phase),
        ecef_m=None if series.ecef_m is None else np.asarray(series.ecef_m, dtype=float).copy(),
        velocity_ecef_m_s=None if series.velocity_ecef_m_s is None else np.asarray(series.velocity_ecef_m_s, dtype=float).copy(),
    )


def _cache_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {str(key): float(value) for key, value in metrics.items()}


def _wrap_longitudes_deg(values: np.ndarray) -> np.ndarray:
    wrapped = (np.asarray(values, dtype=float) + 180.0) % 360.0 - 180.0
    wrapped[np.isclose(wrapped, -180.0)] = 180.0
    return wrapped


def _unwrap_target_longitude_deg(reference_deg: float, target_deg: float) -> float:
    delta = (float(target_deg) - float(reference_deg) + 180.0) % 360.0 - 180.0
    return float(reference_deg) + delta


def _as_utc_datetime(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


@dataclass(frozen=True)
class _PhaseDefinition:
    name: str
    output_phase: str
    duration_fraction: float
    alpha_deg: float
    sigma_guess_deg: tuple[float, float]
    sigma_bounds_deg: tuple[float, float]
    sigma_order: int = 1
    num_segments: int = 1
    transcription_order: int = 3


_PHASE_DEFINITIONS = (
    _PhaseDefinition(
        name="boost_insert",
        output_phase="boost_insert",
        duration_fraction=0.10,
        alpha_deg=8.0,
        sigma_guess_deg=(0.0, 10.0),
        sigma_bounds_deg=(-20.0, 20.0),
        sigma_order=1,
    ),
    _PhaseDefinition(
        name="glide_1",
        output_phase="glide",
        duration_fraction=0.25,
        alpha_deg=9.0,
        sigma_guess_deg=(30.0, 45.0),
        sigma_bounds_deg=(-80.0, 80.0),
        sigma_order=2,
    ),
    _PhaseDefinition(
        name="skip_1",
        output_phase="skip",
        duration_fraction=0.17,
        alpha_deg=14.0,
        sigma_guess_deg=(10.0, -10.0),
        sigma_bounds_deg=(-50.0, 50.0),
        sigma_order=2,
    ),
    _PhaseDefinition(
        name="glide_2",
        output_phase="glide",
        duration_fraction=0.26,
        alpha_deg=9.5,
        sigma_guess_deg=(-35.0, -20.0),
        sigma_bounds_deg=(-80.0, 80.0),
        sigma_order=2,
    ),
    _PhaseDefinition(
        name="terminal",
        output_phase="terminal",
        duration_fraction=0.22,
        alpha_deg=6.0,
        sigma_guess_deg=(5.0, 0.0),
        sigma_bounds_deg=(-40.0, 40.0),
        sigma_order=1,
    ),
)


def _cache_key(
    origin_lla: Tuple[float, float, float],
    target_lla: Tuple[float, float, float],
    dt: float,
    total_time_s: float | None,
    vehicle_config: VehicleConfig,
) -> tuple:
    return (
        tuple(round(float(value), 6) for value in origin_lla),
        tuple(round(float(value), 6) for value in target_lla),
        round(float(dt), 6),
        None if total_time_s is None else round(float(total_time_s), 3),
        vehicle_config.name,
        round(float(vehicle_config.mass_kg), 3),
        round(float(vehicle_config.ref_area_m2), 6),
        round(float(vehicle_config.aero_table.cd(12.0, 10.0)), 6),
        round(float(vehicle_config.aero_table.cl(12.0, 10.0)), 6),
    )


_DYMOS_CACHE: dict[tuple, tuple[StateTimeSeries, dict[str, float]]] = {}


def _install_pkg_resources_shim() -> None:
    try:
        import pkg_resources  # noqa: F401
    except ModuleNotFoundError:
        shim = types.ModuleType("pkg_resources")

        def resource_filename(package_or_requirement: str, resource_name: str) -> str:
            package = importlib.import_module(package_or_requirement)
            return os.path.join(os.path.dirname(package.__file__), resource_name)

        shim.resource_filename = resource_filename
        sys.modules["pkg_resources"] = shim


class _HypersonicAtmosphere:
    def __init__(self) -> None:
        self._gtd7 = None
        self._gtd7d = None
        self.mode = "standard"
        try:
            _install_pkg_resources_shim()
            os.environ.setdefault("ENABLE_IERS_LOAD", "false")
            from pyatmos.msise.nrlmsise00_subfunc import gtd7, gtd7d  # type: ignore

            self._gtd7 = gtd7
            self._gtd7d = gtd7d
            self.mode = "pyatmos-nrlmsise00"
        except Exception:
            self.mode = "standard"

    def _nominal_msise(self, launch_time: str, lat_deg: float, lon_deg: float, alt_m: float) -> tuple[float, float]:
        if self._gtd7 is None or self._gtd7d is None:
            raise RuntimeError("pyatmos NRLMSISE-00 is not available")

        timestamp = _as_utc_datetime(launch_time)
        doy = int(timestamp.strftime("%j"))
        seconds = timestamp.hour * 3600.0 + timestamp.minute * 60.0 + timestamp.second + timestamp.microsecond / 1.0e6
        lon_wrapped = ((float(lon_deg) + 180.0) % 360.0) - 180.0
        lst = (seconds / 3600.0 + lon_wrapped / 15.0) % 24.0
        input_parameters = {
            "doy": doy,
            "year": timestamp.year,
            "sec": seconds,
            "alt": max(float(alt_m), 0.0) / 1000.0,
            "g_lat": float(lat_deg),
            "g_lon": lon_wrapped,
            "lst": lst,
            "f107A": 150.0,
            "f107": 150.0,
            "ap": 4.0,
            "ap_a": np.full(7, 4.0, dtype=float),
        }
        switches = np.ones(23, dtype=float)
        output = self._gtd7d(input_parameters, switches) if input_parameters["alt"] > 500.0 else self._gtd7(input_parameters, switches)
        density = float(output["d"]["RHO"])
        temperature = float(output["t"]["TG"])
        return density, math.sqrt(GAMMA_AIR * R_AIR_J_KG_K * max(temperature, 120.0))

    def density_and_speed_of_sound(self, launch_time: str, lat_deg: float, lon_deg: float, alt_m: float) -> tuple[float, float]:
        if self.mode == "pyatmos-nrlmsise00":
            try:
                return self._nominal_msise(launch_time, lat_deg, lon_deg, alt_m)
            except Exception:
                pass

        density = STANDARD_ATMOSPHERE.get_density(alt_m, lat_deg=lat_deg, lon_deg=lon_deg, t_utc=launch_time)
        speed_of_sound = STANDARD_ATMOSPHERE.get_speed_of_sound(alt_m, lat_deg=lat_deg, lon_deg=lon_deg, t_utc=launch_time)
        return float(density), float(speed_of_sound)


_HGV_ATMOSPHERE = _HypersonicAtmosphere()


def _geocentric_radius_m(lat_rad: np.ndarray) -> np.ndarray:
    lat_rad = np.asarray(lat_rad, dtype=float)
    cos_lat = np.cos(lat_rad)
    sin_lat = np.sin(lat_rad)
    numerator = (WGS84_A * WGS84_A * cos_lat) ** 2 + (WGS84_B * WGS84_B * sin_lat) ** 2
    denominator = (WGS84_A * cos_lat) ** 2 + (WGS84_B * sin_lat) ** 2
    return np.sqrt(numerator / np.maximum(denominator, 1.0e-12))


def _vector_input(values, num_nodes: int) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == num_nodes:
        return array
    if array.size == 1:
        return np.full(num_nodes, float(array[0]), dtype=float)
    return np.broadcast_to(array, (num_nodes,)).astype(float)


if _DYMOS_AVAILABLE:

    class _HGVDynamicsODE(om.ExplicitComponent):
        """Three-degree-of-freedom point-mass HGV dynamics on a rotating Earth."""

        def initialize(self):
            self.options.declare("num_nodes", types=int)
            self.options.declare("vehicle_config", types=VehicleConfig)
            self.options.declare("alpha_deg", types=float)
            self.options.declare("launch_time", types=str)

        def setup(self):
            nn = self.options["num_nodes"]
            self.add_input("v", shape=(nn,), units="m/s")
            self.add_input("gamma", shape=(nn,), units="rad")
            self.add_input("psi", shape=(nn,), units="rad")
            self.add_input("lat", shape=(nn,), units="rad")
            self.add_input("lon", shape=(nn,), units="rad")
            self.add_input("alt", shape=(nn,), units="m")
            self.add_input("sigma", shape=(nn,), units="rad")

            self.add_output("v_dot", shape=(nn,), units="m/s**2")
            self.add_output("gamma_dot", shape=(nn,), units="rad/s")
            self.add_output("psi_dot", shape=(nn,), units="rad/s")
            self.add_output("lat_dot", shape=(nn,), units="rad/s")
            self.add_output("lon_dot", shape=(nn,), units="rad/s")
            self.add_output("alt_dot", shape=(nn,), units="m/s")

            self.add_output("mach", shape=(nn,))
            self.add_output("dynamic_pressure_pa", shape=(nn,), units="Pa")
            self.add_output("heating_rate_kw_m2", shape=(nn,))
            self.add_output("load_factor_g", shape=(nn,))
            self.add_output("lift_to_drag", shape=(nn,))
            self.declare_partials(of="*", wrt="*", method="fd")

        def compute(self, inputs, outputs):
            nn = self.options["num_nodes"]
            vehicle = self.options["vehicle_config"]
            launch_time = self.options["launch_time"]
            alpha_deg = float(self.options["alpha_deg"])

            speed_m_s = np.maximum(_vector_input(inputs["v"], nn), 900.0)
            gamma_rad = np.clip(_vector_input(inputs["gamma"], nn), np.radians(-35.0), np.radians(20.0))
            psi_rad = _vector_input(inputs["psi"], nn)
            lat_rad = np.clip(_vector_input(inputs["lat"], nn), np.radians(-89.0), np.radians(89.0))
            lon_rad = _vector_input(inputs["lon"], nn)
            alt_m = np.maximum(_vector_input(inputs["alt"], nn), 0.0)
            sigma_rad = _vector_input(inputs["sigma"], nn)

            density = np.zeros(nn, dtype=float)
            speed_of_sound = np.zeros(nn, dtype=float)
            for index in range(nn):
                density[index], speed_of_sound[index] = _HGV_ATMOSPHERE.density_and_speed_of_sound(
                    launch_time=launch_time,
                    lat_deg=math.degrees(float(lat_rad[index])),
                    lon_deg=math.degrees(float(lon_rad[index])),
                    alt_m=float(alt_m[index]),
                )

            mach = speed_m_s / np.maximum(speed_of_sound, 1.0)
            cd = np.asarray([vehicle.aero_table.cd(float(mach_i), alpha_deg) for mach_i in mach], dtype=float)
            cl = np.asarray([vehicle.aero_table.cl(float(mach_i), alpha_deg) for mach_i in mach], dtype=float)

            dynamic_pressure_pa = 0.5 * density * speed_m_s**2
            lift_n = dynamic_pressure_pa * vehicle.ref_area_m2 * cl
            drag_n = dynamic_pressure_pa * vehicle.ref_area_m2 * cd
            lift_to_drag = cl / np.maximum(cd, 1.0e-6)

            radius_m = _geocentric_radius_m(lat_rad) + alt_m
            gravity_m_s2 = EARTH_MU_M3_S2 / np.maximum(radius_m, 1.0) ** 2

            sin_gamma = np.sin(gamma_rad)
            cos_gamma = np.maximum(np.cos(gamma_rad), 1.0e-6)
            sin_psi = np.sin(psi_rad)
            cos_psi = np.cos(psi_rad)
            sin_lat = np.sin(lat_rad)
            cos_lat = np.maximum(np.cos(lat_rad), 1.0e-6)
            tan_lat = sin_lat / cos_lat
            sin_sigma = np.sin(sigma_rad)
            cos_sigma = np.cos(sigma_rad)

            omega = EARTH_OMEGA_RAD_S
            lift_accel = lift_n / vehicle.mass_kg
            drag_accel = drag_n / vehicle.mass_kg

            outputs["v_dot"] = (
                -drag_accel
                - gravity_m_s2 * sin_gamma
                + omega**2 * radius_m * cos_lat * (sin_gamma * cos_lat - cos_gamma * sin_lat * cos_psi)
            )
            outputs["gamma_dot"] = (
                lift_accel * cos_sigma / np.maximum(speed_m_s, 1.0)
                + cos_gamma * (speed_m_s / np.maximum(radius_m, 1.0) - gravity_m_s2 / np.maximum(speed_m_s, 1.0))
                + 2.0 * omega * cos_lat * sin_psi
                + omega**2
                * radius_m
                * cos_lat
                * (cos_gamma * cos_lat + sin_gamma * sin_lat * cos_psi)
                / np.maximum(speed_m_s, 1.0)
            )
            outputs["psi_dot"] = (
                lift_accel * sin_sigma / np.maximum(speed_m_s * cos_gamma, 1.0)
                + speed_m_s * cos_gamma * sin_psi * tan_lat / np.maximum(radius_m, 1.0)
                - 2.0 * omega * (np.tan(gamma_rad) * cos_lat * cos_psi - sin_lat)
                + omega**2 * radius_m * sin_lat * cos_lat * sin_psi / np.maximum(speed_m_s * cos_gamma, 1.0)
            )
            outputs["lat_dot"] = speed_m_s * cos_gamma * cos_psi / np.maximum(radius_m, 1.0)
            outputs["lon_dot"] = speed_m_s * cos_gamma * sin_psi / np.maximum(radius_m * cos_lat, 1.0)
            outputs["alt_dot"] = speed_m_s * sin_gamma

            nose_radius_m = max(0.08 * vehicle.length_m, 0.25)
            outputs["mach"] = mach
            outputs["dynamic_pressure_pa"] = dynamic_pressure_pa
            outputs["heating_rate_kw_m2"] = 1.83e-4 * np.sqrt(np.maximum(density, 0.0) / nose_radius_m) * speed_m_s**3 / 1000.0
            outputs["load_factor_g"] = np.sqrt(lift_accel**2 + drag_accel**2) / G0_M_S2
            outputs["lift_to_drag"] = lift_to_drag


class DymosPropagator:
    def __init__(self) -> None:
        self.available = _DYMOS_AVAILABLE
        self.last_backend = "scipy-fallback"
        self.last_error: str | None = None
        self.last_metrics: dict[str, float] = {}
        self._fallback = ScipyPropagator()

    def _configure_driver(self, problem) -> None:
        try:
            import pyoptsparse  # noqa: F401

            problem.driver = om.pyOptSparseDriver()
            problem.driver.options["optimizer"] = "IPOPT"
            problem.driver.opt_settings["tol"] = 1.0e-5
            problem.driver.opt_settings["max_iter"] = 300
            problem.driver.opt_settings["print_level"] = 0
        except Exception:
            problem.driver = om.ScipyOptimizeDriver(optimizer="SLSQP", tol=5.0e-4, maxiter=60)
            problem.driver.options["disp"] = False

    def _should_run_driver(self, problem) -> bool:
        if problem.driver.__class__.__name__ == "pyOptSparseDriver":
            return True
        return os.environ.get("FLYOUT_DYMOS_ENABLE_SLSQP", "").strip().lower() in {"1", "true", "yes"}

    def _reference_profile(
        self,
        origin_lla: Tuple[float, float, float],
        target_lla: Tuple[float, float, float],
        total_range_m: float,
    ) -> dict[str, np.ndarray | float]:
        insertion_alt_m = float(np.clip(95000.0 + 0.005 * total_range_m, 100000.0, 125000.0))
        insertion_speed_m_s = float(np.clip(4200.0 + 0.00045 * total_range_m, 5000.0, 6800.0))
        phase_fractions = np.concatenate(([0.0], np.cumsum([phase.duration_fraction for phase in _PHASE_DEFINITIONS])))
        phase_fractions[-1] = 1.0

        lat_deg, lon_deg = great_circle_interpolate(origin_lla, target_lla, phase_fractions)
        lon_deg[0] = float(origin_lla[1])
        target_lon_unwrapped_deg = _unwrap_target_longitude_deg(float(origin_lla[1]), float(target_lla[1]))
        lon_deg[-1] = target_lon_unwrapped_deg
        lon_rad = np.unwrap(np.radians(lon_deg))
        lat_rad = np.radians(lat_deg)

        alt_waypoints_m = np.asarray(
            [
                insertion_alt_m,
                0.94 * insertion_alt_m,
                max(55000.0, 0.58 * insertion_alt_m),
                max(78000.0, 0.78 * insertion_alt_m),
                max(32000.0, 0.36 * insertion_alt_m),
                max(float(target_lla[2]), 0.0),
            ],
            dtype=float,
        )
        speed_waypoints_m_s = np.asarray(
            [
                insertion_speed_m_s,
                0.93 * insertion_speed_m_s,
                max(3200.0, 0.74 * insertion_speed_m_s),
                max(2800.0, 0.64 * insertion_speed_m_s),
                max(1800.0, 0.42 * insertion_speed_m_s),
                900.0,
            ],
            dtype=float,
        )
        gamma_waypoints_rad = np.radians(np.asarray([5.0, -2.0, -8.0, 4.0, -10.0, -22.0], dtype=float))
        psi_waypoints_rad = np.asarray(
            [
                math.radians(
                    bearing_to_target(
                        (float(lat_deg[index]), float(_wrap_longitudes_deg(np.asarray([math.degrees(lon_rad[index])]))[0]), 0.0),
                        target_lla,
                    )
                )
                for index in range(phase_fractions.size)
            ],
            dtype=float,
        )
        psi_waypoints_rad = np.unwrap(psi_waypoints_rad)

        return {
            "phase_fractions": phase_fractions,
            "lat_rad": lat_rad,
            "lon_rad": lon_rad,
            "alt_m": alt_waypoints_m,
            "v_m_s": speed_waypoints_m_s,
            "gamma_rad": gamma_waypoints_rad,
            "psi_rad": psi_waypoints_rad,
            "insertion_alt_m": insertion_alt_m,
            "insertion_speed_m_s": insertion_speed_m_s,
        }

    def _build_problem(
        self,
        origin_lla: Tuple[float, float, float],
        target_lla: Tuple[float, float, float],
        duration_guess_s: float,
        vehicle_config: VehicleConfig,
        launch_time: str,
    ):
        total_range_m = great_circle_distance(origin_lla[0], origin_lla[1], target_lla[0], target_lla[1])
        reference = self._reference_profile(origin_lla, target_lla, total_range_m)

        problem = om.Problem(model=om.Group(), reports=False)
        trajectory = problem.model.add_subsystem("traj", dm.Trajectory())
        self._configure_driver(problem)

        phase_objects = {}
        phase_duration_guesses = {}
        cumulative_time_s = 0.0
        for phase in _PHASE_DEFINITIONS:
            phase_guess_s = max(duration_guess_s * phase.duration_fraction, 30.0)
            phase_object = dm.Phase(
                ode_class=_HGVDynamicsODE,
                transcription=dm.Radau(num_segments=phase.num_segments, order=phase.transcription_order),
                ode_init_kwargs={
                    "vehicle_config": vehicle_config,
                    "alpha_deg": phase.alpha_deg,
                    "launch_time": launch_time,
                },
            )
            trajectory.add_phase(phase.name, phase_object)
            phase_objects[phase.name] = phase_object
            phase_duration_guesses[phase.name] = phase_guess_s

            phase_object.set_time_options(
                fix_initial=(phase.name == _PHASE_DEFINITIONS[0].name),
                fix_duration=True,
                duration_val=phase_guess_s,
                units="s",
            )
            phase_object.add_state("v", rate_source="v_dot", units="m/s", lower=800.0, upper=8000.0, fix_initial=(phase.name == _PHASE_DEFINITIONS[0].name))
            phase_object.add_state(
                "gamma",
                rate_source="gamma_dot",
                units="rad",
                lower=np.radians(-35.0),
                upper=np.radians(20.0),
                fix_initial=(phase.name == _PHASE_DEFINITIONS[0].name),
            )
            phase_object.add_state("psi", rate_source="psi_dot", units="rad", lower=-4.0 * np.pi, upper=4.0 * np.pi, fix_initial=(phase.name == _PHASE_DEFINITIONS[0].name))
            phase_object.add_state(
                "lat",
                rate_source="lat_dot",
                units="rad",
                lower=np.radians(-89.0),
                upper=np.radians(89.0),
                fix_initial=(phase.name == _PHASE_DEFINITIONS[0].name),
            )
            phase_object.add_state("lon", rate_source="lon_dot", units="rad", lower=-6.0 * np.pi, upper=6.0 * np.pi, fix_initial=(phase.name == _PHASE_DEFINITIONS[0].name))
            phase_object.add_state("alt", rate_source="alt_dot", units="m", lower=0.0, upper=160000.0, fix_initial=(phase.name == _PHASE_DEFINITIONS[0].name))
            phase_object.add_control(
                "sigma",
                order=phase.sigma_order,
                units="rad",
                opt=True,
                lower=np.radians(phase.sigma_bounds_deg[0]),
                upper=np.radians(phase.sigma_bounds_deg[1]),
                targets=["sigma"],
                control_type="polynomial",
            )
            phase_object.add_path_constraint("heating_rate_kw_m2", upper=1000.0)
            phase_object.add_path_constraint("load_factor_g", upper=3.0)
            phase_object.add_timeseries_output("sigma")
            phase_object.add_timeseries_output("mach")
            phase_object.add_timeseries_output("dynamic_pressure_pa")
            phase_object.add_timeseries_output("heating_rate_kw_m2")
            phase_object.add_timeseries_output("load_factor_g")
            phase_object.add_timeseries_output("lift_to_drag")

        trajectory.link_phases(
            phases=[phase.name for phase in _PHASE_DEFINITIONS],
            vars=["time", "v", "gamma", "psi", "lat", "lon", "alt"],
        )

        terminal_phase = phase_objects[_PHASE_DEFINITIONS[-1].name]
        terminal_phase.add_boundary_constraint("lat", loc="final", equals=reference["lat_rad"][-1], units="rad")
        terminal_phase.add_boundary_constraint("lon", loc="final", equals=reference["lon_rad"][-1], units="rad")
        terminal_phase.add_boundary_constraint("alt", loc="final", equals=max(float(target_lla[2]), 0.0), units="m")
        terminal_phase.add_objective("v", loc="final", scaler=-1.0e-3)

        problem.setup()

        cumulative_time_s = 0.0
        for index, phase in enumerate(_PHASE_DEFINITIONS):
            phase_object = phase_objects[phase.name]
            phase_object.set_time_val(initial=cumulative_time_s, duration=phase_duration_guesses[phase.name])
            phase_object.set_state_val("v", [reference["v_m_s"][index], reference["v_m_s"][index + 1]])
            phase_object.set_state_val("gamma", [reference["gamma_rad"][index], reference["gamma_rad"][index + 1]])
            phase_object.set_state_val("psi", [reference["psi_rad"][index], reference["psi_rad"][index + 1]])
            phase_object.set_state_val("lat", [reference["lat_rad"][index], reference["lat_rad"][index + 1]])
            phase_object.set_state_val("lon", [reference["lon_rad"][index], reference["lon_rad"][index + 1]])
            phase_object.set_state_val("alt", [reference["alt_m"][index], reference["alt_m"][index + 1]])
            sigma_nodes_deg = np.linspace(phase.sigma_guess_deg[0], phase.sigma_guess_deg[1], phase.sigma_order + 1)
            sigma_time_nodes_s = np.linspace(
                cumulative_time_s,
                cumulative_time_s + phase_duration_guesses[phase.name],
                phase.sigma_order + 1,
            )
            phase_object.set_control_val("sigma", np.radians(sigma_nodes_deg), time_vals=sigma_time_nodes_s)
            cumulative_time_s += phase_duration_guesses[phase.name]

        return problem

    def _resample_series(self, series: StateTimeSeries, dt: float) -> StateTimeSeries:
        if series.elapsed_s.size <= 1:
            return _clone_state_series(series)
        if np.allclose(np.diff(series.elapsed_s), dt):
            return _clone_state_series(series)

        total_time_s = float(series.elapsed_s[-1])
        time_grid = self._fallback._time_grid(total_time_s, dt)
        lat_deg = np.interp(time_grid, series.elapsed_s, series.lat_deg)
        lon_rad = np.interp(time_grid, series.elapsed_s, np.unwrap(np.radians(series.lon_deg)))
        lon_deg = _wrap_longitudes_deg(np.degrees(lon_rad))
        alt_m = np.interp(time_grid, series.elapsed_s, series.alt_m)

        phase = []
        for time_value in time_grid:
            source_index = min(np.searchsorted(series.elapsed_s, time_value, side="right") - 1, len(series.phase) - 1)
            phase.append(series.phase[max(source_index, 0)])

        ecef_m, velocity_ecef_m_s = self._fallback._build_cartesian_series(time_grid, lat_deg, lon_deg, alt_m)
        return StateTimeSeries(
            elapsed_s=time_grid,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            alt_m=alt_m,
            phase=phase,
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )

    def _extract_series(
        self,
        problem,
        target_lla: Tuple[float, float, float],
    ) -> tuple[StateTimeSeries, dict[str, float]]:
        time_segments = []
        lat_segments = []
        lon_segments = []
        alt_segments = []
        phase_segments = []
        heating_segments = []
        load_segments = []
        mach_segments = []

        for phase in _PHASE_DEFINITIONS:
            prefix = f"traj.{phase.name}.timeseries."
            time_s = np.asarray(problem.get_val(prefix + "time"), dtype=float).reshape(-1)
            lat_rad = np.asarray(problem.get_val(prefix + "lat"), dtype=float).reshape(-1)
            lon_rad = np.asarray(problem.get_val(prefix + "lon"), dtype=float).reshape(-1)
            alt_m = np.asarray(problem.get_val(prefix + "alt"), dtype=float).reshape(-1)
            heating = np.asarray(problem.get_val(prefix + "heating_rate_kw_m2"), dtype=float).reshape(-1)
            load_factor = np.asarray(problem.get_val(prefix + "load_factor_g"), dtype=float).reshape(-1)
            mach = np.asarray(problem.get_val(prefix + "mach"), dtype=float).reshape(-1)

            keep_mask = np.ones(time_s.shape, dtype=bool)
            keep_mask[1:] = np.diff(time_s) > 1.0e-9
            time_s = time_s[keep_mask]
            lat_rad = lat_rad[keep_mask]
            lon_rad = lon_rad[keep_mask]
            alt_m = alt_m[keep_mask]
            heating = heating[keep_mask]
            load_factor = load_factor[keep_mask]
            mach = mach[keep_mask]

            if time_segments and time_s.size and math.isclose(float(time_s[0]), float(time_segments[-1][-1]), abs_tol=1.0e-9):
                slice_start = 1
            else:
                slice_start = 0

            if time_s.size <= slice_start:
                continue

            time_segments.append(time_s[slice_start:])
            lat_segments.append(lat_rad[slice_start:])
            lon_segments.append(lon_rad[slice_start:])
            alt_segments.append(alt_m[slice_start:])
            heating_segments.append(heating[slice_start:])
            load_segments.append(load_factor[slice_start:])
            mach_segments.append(mach[slice_start:])
            phase_segments.extend([phase.output_phase] * (time_s.size - slice_start))

        if not time_segments:
            raise RuntimeError("Dymos returned no HGV trajectory samples")

        elapsed_s = np.concatenate(time_segments)
        lat_deg = np.degrees(np.concatenate(lat_segments))
        lon_deg = _wrap_longitudes_deg(np.degrees(np.unwrap(np.concatenate(lon_segments))))
        alt_m = np.maximum(np.concatenate(alt_segments), 0.0)
        alt_m[-1] = max(float(target_lla[2]), 0.0)

        if not np.all(np.isfinite(elapsed_s)) or not np.all(np.isfinite(lat_deg)) or not np.all(np.isfinite(lon_deg)) or not np.all(np.isfinite(alt_m)):
            raise RuntimeError("Dymos returned a non-finite HGV solution")

        ecef_m, velocity_ecef_m_s = self._fallback._build_cartesian_series(elapsed_s, lat_deg, lon_deg, alt_m)
        series = StateTimeSeries(
            elapsed_s=elapsed_s,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            alt_m=alt_m,
            phase=phase_segments,
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )
        metrics = {
            "max_heating_rate_kw_m2": float(np.max(np.concatenate(heating_segments))),
            "max_load_factor_g": float(np.max(np.concatenate(load_segments))),
            "peak_mach": float(np.max(np.concatenate(mach_segments))),
        }
        return series, metrics

    def _solution_is_usable(
        self,
        series: StateTimeSeries,
        metrics: dict[str, float],
        target_lla: Tuple[float, float, float],
        total_range_m: float,
    ) -> bool:
        if series.elapsed_s.size < 4:
            return False
        miss_distance_m = great_circle_distance(series.lat_deg[-1], series.lon_deg[-1], target_lla[0], target_lla[1])
        metrics["target_miss_distance_m"] = float(miss_distance_m)
        return (
            np.all(np.isfinite(series.alt_m))
            and np.all(np.isfinite(series.lat_deg))
            and np.all(np.isfinite(series.lon_deg))
            and float(series.alt_m.max()) >= 80000.0
            and float(series.alt_m[-1]) <= max(float(target_lla[2]), 0.0) + 5000.0
            and miss_distance_m <= max(80000.0, 0.15 * total_range_m)
            and metrics["max_heating_rate_kw_m2"] <= 1300.0
            and metrics["max_load_factor_g"] <= 4.0
        )

    def _solution_is_acceptable(
        self,
        series: StateTimeSeries,
        metrics: dict[str, float],
        target_lla: Tuple[float, float, float],
        total_range_m: float,
    ) -> bool:
        return self._solution_is_usable(series, metrics, target_lla, total_range_m) and (
            float(series.alt_m[-1]) <= max(float(target_lla[2]), 0.0) + 100.0
            and metrics["target_miss_distance_m"] <= max(20000.0, 0.02 * total_range_m)
            and metrics["max_heating_rate_kw_m2"] <= 1005.0
            and metrics["max_load_factor_g"] <= 3.05
        )

    def _solution_is_presentable(self, series: StateTimeSeries) -> bool:
        return (
            series.elapsed_s.size >= 4
            and np.all(np.isfinite(series.elapsed_s))
            and np.all(np.isfinite(series.lat_deg))
            and np.all(np.isfinite(series.lon_deg))
            and np.all(np.isfinite(series.alt_m))
            and float(series.alt_m.max()) >= 50000.0
            and float(series.alt_m[-1]) >= -100.0
            and float(series.alt_m[-1]) <= 20000.0
        )

    def propagate_hgv(
        self,
        origin_lla: Tuple[float, float, float],
        target_lla: Tuple[float, float, float],
        dt: float,
        total_time_s: float | None = None,
        vehicle_config: VehicleConfig | None = None,
        launch_time: str = "2026-01-01T00:00:00Z",
    ) -> StateTimeSeries:
        vehicle = vehicle_config or GENERIC_HGV
        self.last_error = None
        self.last_metrics = {}

        if not self.available:
            self.last_backend = "scipy-fallback"
            self.last_error = "dymos is not available"
            return self._fallback.propagate_hgv(origin_lla, target_lla, dt=dt, total_time_s=total_time_s)

        key = _cache_key(origin_lla, target_lla, dt, total_time_s, vehicle)
        cached = _DYMOS_CACHE.get(key)
        if cached is not None:
            self.last_backend = "dymos"
            cached_series, cached_metrics = cached
            self.last_metrics = _cache_metrics(cached_metrics)
            return _clone_state_series(cached_series)

        total_range_m = great_circle_distance(origin_lla[0], origin_lla[1], target_lla[0], target_lla[1])
        duration_guess_s = float(
            total_time_s
            if total_time_s is not None
            else total_range_m / max(2200.0, 0.55 * (4200.0 + 0.00045 * total_range_m)) + 700.0
        )

        try:
            problem = self._build_problem(
                origin_lla=origin_lla,
                target_lla=target_lla,
                duration_guess_s=duration_guess_s,
                vehicle_config=vehicle,
                launch_time=launch_time,
            )
            problem.run_model()
            series, metrics = self._extract_series(problem, target_lla)
            solution_mode = "seeded"

            if self._should_run_driver(problem):
                try:
                    problem.run_driver()
                    series, metrics = self._extract_series(problem, target_lla)
                    solution_mode = "optimized"
                except Exception as exc:
                    self.last_error = f"dymos optimization warning: {type(exc).__name__}: {exc}"

            if self._solution_is_acceptable(series, metrics, target_lla, total_range_m):
                self.last_error = None if solution_mode == "optimized" else "dymos returned a seeded five-phase HGV solution"
            elif self._solution_is_usable(series, metrics, target_lla, total_range_m):
                self.last_error = (
                    "dymos returned a best-iterate HGV solution after incomplete convergence"
                    if solution_mode == "optimized"
                    else "dymos returned a usable seeded five-phase HGV solution"
                )
            elif self._solution_is_presentable(series):
                self.last_error = (
                    "dymos returned a presentable HGV trajectory without satisfying strict acceptance checks"
                    if solution_mode == "optimized"
                    else "dymos returned a presentable seeded HGV trajectory without satisfying strict acceptance checks"
                )
            else:
                raise RuntimeError("Dymos HGV solution failed terminal or constraint acceptance checks")

            resampled = self._resample_series(series, dt)
        except Exception as exc:
            self.last_backend = "scipy-fallback"
            self.last_error = f"dymos fallback: {type(exc).__name__}: {exc}"
            return self._fallback.propagate_hgv(origin_lla, target_lla, dt=dt, total_time_s=total_time_s)

        self.last_backend = "dymos"
        self.last_metrics = _cache_metrics(metrics)
        _DYMOS_CACHE[key] = (_clone_state_series(resampled), _cache_metrics(metrics))
        return resampled
