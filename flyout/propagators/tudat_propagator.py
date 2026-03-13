"""Tudat-backed ballistic propagator with deterministic scipy fallback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
import os
from typing import Iterable, Tuple

import numpy as np

from flyout.core.frames import ecef_to_eci, ecef_to_geodetic, eci_to_ecef, geodetic_to_ecef
from flyout.phases import build_boost_segment, propagate_midcourse_segment
from flyout.propagators.scipy_propagator import ScipyPropagator, StateTimeSeries
from flyout.targeting.lambert import LambertSolution, minimum_energy_trajectory, solve_lambert_problem
from flyout.vehicles.ballistic import GENERIC_ICBM
from flyout.vehicles.base import VehicleConfig

try:
    import tudatpy  # type: ignore  # noqa: F401

    _TUDAT_AVAILABLE = True
except ImportError:  # pragma: no cover - availability depends on environment
    _TUDAT_AVAILABLE = False


_J2000_EPOCH = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
_STANDARD_GRAVITY_M_S2 = 9.80665


@dataclass(frozen=True)
class TudatEnvironmentConfig:
    gravity_degree: int = 70
    gravity_order: int = 70
    use_nrlmsise00: bool = True
    include_third_body_gravity: bool = True
    enable_solar_radiation_pressure: bool = False


@dataclass(frozen=True)
class BoostStage:
    index: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    initial_mass_kg: float
    burnout_mass_kg: float
    mass_after_separation_kg: float
    propellant_mass_kg: float
    structural_mass_kg: float
    payload_mass_kg: float
    isp_s: float
    thrust_n: float
    mass_flow_kg_s: float
    delta_v_m_s: float


@dataclass(frozen=True)
class _BoostState:
    series: StateTimeSeries
    final_state_eci: np.ndarray
    final_mass_kg: float
    delta_v_budget_m_s: float
    used_tudat: bool


def _as_utc_datetime(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _to_iso_z(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _seconds_since_j2000(value: str | datetime) -> float:
    return float((_as_utc_datetime(value) - _J2000_EPOCH).total_seconds())


def _normalize(vector: Iterable[float]) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(array))
    if norm <= 0.0:
        return np.zeros_like(array)
    return array / norm


def _clip_longitudes(lon_deg: np.ndarray) -> np.ndarray:
    wrapped = (np.asarray(lon_deg, dtype=float) + 180.0) % 360.0 - 180.0
    wrapped[np.isclose(wrapped, -180.0)] = 180.0
    return wrapped


def _clone_series(series: StateTimeSeries) -> StateTimeSeries:
    return StateTimeSeries(
        elapsed_s=np.asarray(series.elapsed_s, dtype=float).copy(),
        lat_deg=np.asarray(series.lat_deg, dtype=float).copy(),
        lon_deg=np.asarray(series.lon_deg, dtype=float).copy(),
        alt_m=np.asarray(series.alt_m, dtype=float).copy(),
        phase=list(series.phase),
        ecef_m=None if series.ecef_m is None else np.asarray(series.ecef_m, dtype=float).copy(),
        velocity_ecef_m_s=None if series.velocity_ecef_m_s is None else np.asarray(series.velocity_ecef_m_s, dtype=float).copy(),
    )


def _rocket_equation_delta_v(initial_mass_kg: float, burnout_mass_kg: float, isp_s: float) -> float:
    if initial_mass_kg <= burnout_mass_kg or burnout_mass_kg <= 0.0:
        return 0.0
    return float(isp_s) * _STANDARD_GRAVITY_M_S2 * math.log(float(initial_mass_kg) / float(burnout_mass_kg))


def _structural_masses(vehicle_config: VehicleConfig, payload_mass_kg: float) -> np.ndarray:
    propellant = np.asarray(vehicle_config.propellant_mass_kg, dtype=float)
    structural_total = max(vehicle_config.dry_mass_kg - payload_mass_kg, 0.0)
    if structural_total <= 0.0:
        return np.zeros_like(propellant)
    return structural_total * propellant / max(float(np.sum(propellant)), 1.0)


def _delta_v_for_payload(vehicle_config: VehicleConfig, payload_mass_kg: float) -> float:
    propellant = np.asarray(vehicle_config.propellant_mass_kg, dtype=float)
    structural = _structural_masses(vehicle_config, payload_mass_kg)
    current_mass = float(vehicle_config.mass_kg)
    total_delta_v = 0.0
    for index, (stage_propellant, stage_structural, stage_isp) in enumerate(zip(propellant, structural, vehicle_config.isp_s)):
        burnout_mass = current_mass - float(stage_propellant)
        total_delta_v += _rocket_equation_delta_v(current_mass, burnout_mass, stage_isp)
        if index < vehicle_config.n_stages - 1:
            current_mass = burnout_mass - float(stage_structural)
        else:
            current_mass = burnout_mass
    return total_delta_v


def _solve_payload_mass(vehicle_config: VehicleConfig, target_delta_v_m_s: float) -> float:
    dry_mass = float(vehicle_config.dry_mass_kg)
    if dry_mass <= 0.0:
        return 0.0
    lower = max(0.05 * dry_mass, 1.0)
    upper = max(0.95 * dry_mass, lower + 1.0)
    lower_delta_v = _delta_v_for_payload(vehicle_config, lower)
    upper_delta_v = _delta_v_for_payload(vehicle_config, upper)
    if target_delta_v_m_s >= lower_delta_v:
        return lower
    if target_delta_v_m_s <= upper_delta_v:
        return upper
    for _ in range(60):
        midpoint = 0.5 * (lower + upper)
        midpoint_delta_v = _delta_v_for_payload(vehicle_config, midpoint)
        if abs(midpoint_delta_v - target_delta_v_m_s) <= 1.0e-6:
            return midpoint
        if midpoint_delta_v > target_delta_v_m_s:
            lower = midpoint
        else:
            upper = midpoint
    return 0.5 * (lower + upper)


def _build_stage_schedule(vehicle_config: VehicleConfig, target_delta_v_m_s: float, boost_time_s: float) -> tuple[BoostStage, ...]:
    propellant = np.asarray(vehicle_config.propellant_mass_kg, dtype=float)
    if np.any(propellant <= 0.0):
        raise ValueError("propellant masses must be positive for staged boost propagation")

    payload_mass_kg = _solve_payload_mass(vehicle_config, max(float(target_delta_v_m_s), 1000.0))
    structural = _structural_masses(vehicle_config, payload_mass_kg)
    burn_durations = float(boost_time_s) * propellant / max(float(np.sum(propellant)), 1.0)

    current_mass = float(vehicle_config.mass_kg)
    elapsed_s = 0.0
    stages: list[BoostStage] = []
    for index, (stage_propellant, stage_structural, stage_isp, stage_duration) in enumerate(
        zip(propellant, structural, vehicle_config.isp_s, burn_durations),
        start=1,
    ):
        duration_s = max(float(stage_duration), 1.0)
        mass_flow_kg_s = float(stage_propellant) / duration_s
        burnout_mass_kg = current_mass - float(stage_propellant)
        mass_after_separation_kg = burnout_mass_kg - float(stage_structural) if index < vehicle_config.n_stages else burnout_mass_kg
        thrust_n = mass_flow_kg_s * float(stage_isp) * _STANDARD_GRAVITY_M_S2
        delta_v_m_s = _rocket_equation_delta_v(current_mass, burnout_mass_kg, stage_isp)
        stages.append(
            BoostStage(
                index=index,
                start_time_s=elapsed_s,
                end_time_s=elapsed_s + duration_s,
                duration_s=duration_s,
                initial_mass_kg=current_mass,
                burnout_mass_kg=burnout_mass_kg,
                mass_after_separation_kg=mass_after_separation_kg,
                propellant_mass_kg=float(stage_propellant),
                structural_mass_kg=float(stage_structural),
                payload_mass_kg=float(payload_mass_kg),
                isp_s=float(stage_isp),
                thrust_n=float(thrust_n),
                mass_flow_kg_s=float(mass_flow_kg_s),
                delta_v_m_s=float(delta_v_m_s),
            )
        )
        current_mass = mass_after_separation_kg
        elapsed_s += duration_s
    return tuple(stages)


class _GravityTurnGuidance:
    def __init__(
        self,
        target_velocity_eci: np.ndarray,
        initial_position_eci: np.ndarray,
        boost_start_epoch_s: float,
        total_boost_time_s: float,
    ) -> None:
        self._target_velocity_unit = _normalize(target_velocity_eci)
        self._launch_radial_unit = _normalize(initial_position_eci)
        self._boost_start_epoch_s = float(boost_start_epoch_s)
        self._total_boost_time_s = max(float(total_boost_time_s), 1.0)

    def __call__(self, current_time_s: float, body=None) -> np.ndarray:  # pragma: no cover - exercised only with tudatpy
        elapsed_s = float(current_time_s) - self._boost_start_epoch_s
        fraction = np.clip(elapsed_s / self._total_boost_time_s, 0.0, 1.0)
        blend = fraction * fraction * fraction
        radial_unit = self._launch_radial_unit
        if body is not None and hasattr(body, "state"):
            position = np.asarray(body.state[:3], dtype=float)
            body_radial_unit = _normalize(position)
            if np.any(body_radial_unit):
                radial_unit = body_radial_unit
        if not np.any(radial_unit):
            radial_unit = np.array([0.0, 0.0, 1.0], dtype=float)
        guidance = _normalize((1.0 - blend) * radial_unit + blend * self._target_velocity_unit)
        if not np.any(guidance):
            return self._target_velocity_unit
        return guidance


class TudatPropagator:
    def __init__(self, environment_config: TudatEnvironmentConfig | None = None) -> None:
        self.available = _TUDAT_AVAILABLE
        self.environment_config = environment_config or TudatEnvironmentConfig()
        self.last_backend = "scipy-fallback"
        self.last_error: str | None = None
        self._fallback = ScipyPropagator()

    def _import_tudat_modules(self):  # pragma: no cover - exercised only with tudatpy
        if not self.available:
            raise ImportError("tudatpy is not available")

        from tudatpy.interface import spice
        from tudatpy.util import result2array

        try:
            from tudatpy import constants
            from tudatpy.dynamics import environment_setup, propagation_setup, simulator
        except Exception:
            from tudatpy import constants, numerical_simulation as simulator
            from tudatpy.numerical_simulation import environment_setup, propagation_setup

        return spice, result2array, constants, environment_setup, propagation_setup, simulator

    def _mode_from_apogee_scale(self, apogee_scale: float) -> str:
        if apogee_scale < 0.92:
            return "depressed"
        if apogee_scale > 1.08:
            return "lofted"
        return "minimum_energy"

    def _default_boost_solution(
        self,
        origin_lla: Tuple[float, float, float],
        azimuth_deg: float,
        launch_time: str | datetime,
    ) -> LambertSolution:
        target_lla = (
            float(np.clip(origin_lla[0] + 0.5 * math.cos(math.radians(azimuth_deg)), -89.0, 89.0)),
            float(origin_lla[1] + 0.5 * math.sin(math.radians(azimuth_deg))),
            float(origin_lla[2]),
        )
        return minimum_energy_trajectory(origin_lla, target_lla, launch_time=_to_iso_z(_as_utc_datetime(launch_time)))

    def _resample_series(self, series: StateTimeSeries, dt: float) -> StateTimeSeries:
        if series.elapsed_s.size <= 1:
            return _clone_series(series)
        if np.allclose(np.diff(series.elapsed_s), dt):
            return _clone_series(series)

        time_grid = self._fallback._time_grid(float(series.elapsed_s[-1]), dt)
        if series.ecef_m is not None:
            ecef_m = np.column_stack(
                [np.interp(time_grid, series.elapsed_s, np.asarray(series.ecef_m, dtype=float)[:, column]) for column in range(3)]
            )
            lat_deg = np.zeros_like(time_grid)
            lon_deg = np.zeros_like(time_grid)
            alt_m = np.zeros_like(time_grid)
            for index, position_ecef in enumerate(ecef_m):
                lat_deg[index], lon_deg[index], alt_m[index] = ecef_to_geodetic(position_ecef)
            lon_deg = _clip_longitudes(lon_deg)
            velocity_ecef_m_s = np.gradient(ecef_m, time_grid, axis=0, edge_order=1)
        else:
            lat_deg = np.interp(time_grid, series.elapsed_s, series.lat_deg)
            lon_deg = np.interp(time_grid, series.elapsed_s, np.unwrap(np.radians(series.lon_deg)))
            lon_deg = _clip_longitudes(np.degrees(lon_deg))
            alt_m = np.interp(time_grid, series.elapsed_s, series.alt_m)
            ecef_m, velocity_ecef_m_s = self._fallback._build_cartesian_series(time_grid, lat_deg, lon_deg, alt_m)

        phase = []
        for time_value in time_grid:
            source_index = min(np.searchsorted(series.elapsed_s, time_value, side="right") - 1, len(series.phase) - 1)
            phase.append(series.phase[max(source_index, 0)])

        return StateTimeSeries(
            elapsed_s=time_grid,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            alt_m=alt_m,
            phase=phase,
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )

    def _merge_series(self, first: StateTimeSeries, second: StateTimeSeries) -> StateTimeSeries:
        if first.elapsed_s.size == 0:
            return _clone_series(second)
        if second.elapsed_s.size == 0:
            return _clone_series(first)

        second_offset = float(first.elapsed_s[-1])
        second_start = 1 if math.isclose(float(second.elapsed_s[0]), 0.0, abs_tol=1.0e-9) else 0
        elapsed_s = np.concatenate((first.elapsed_s, second.elapsed_s[second_start:] + second_offset))
        lat_deg = np.concatenate((first.lat_deg, second.lat_deg[second_start:]))
        lon_deg = _clip_longitudes(np.concatenate((first.lon_deg, second.lon_deg[second_start:])))
        alt_m = np.concatenate((first.alt_m, second.alt_m[second_start:]))
        phase = list(first.phase) + list(second.phase[second_start:])

        ecef_m = None
        velocity_ecef_m_s = None
        if first.ecef_m is not None and second.ecef_m is not None:
            ecef_m = np.concatenate((first.ecef_m, second.ecef_m[second_start:]), axis=0)
            if first.velocity_ecef_m_s is not None and second.velocity_ecef_m_s is not None:
                velocity_ecef_m_s = np.concatenate((first.velocity_ecef_m_s, second.velocity_ecef_m_s[second_start:]), axis=0)
            else:
                velocity_ecef_m_s = np.gradient(ecef_m, elapsed_s, axis=0, edge_order=1)

        return StateTimeSeries(
            elapsed_s=elapsed_s,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            alt_m=alt_m,
            phase=phase,
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )

    def _series_from_eci_history(
        self,
        epochs_s: np.ndarray,
        states_eci: np.ndarray,
        phases: list[str],
    ) -> StateTimeSeries:
        elapsed_s = epochs_s - float(epochs_s[0])
        lat_deg = np.zeros(epochs_s.size, dtype=float)
        lon_deg = np.zeros(epochs_s.size, dtype=float)
        alt_m = np.zeros(epochs_s.size, dtype=float)
        ecef_m = np.zeros((epochs_s.size, 3), dtype=float)
        velocity_ecef_m_s = np.zeros((epochs_s.size, 3), dtype=float)

        for index, (epoch_s, state_eci) in enumerate(zip(epochs_s, states_eci)):
            timestamp = _to_iso_z(_J2000_EPOCH + timedelta(seconds=float(epoch_s)))
            position_ecef, velocity_ecef = eci_to_ecef(state_eci[:3], state_eci[3:], timestamp)
            lat_deg[index], lon_deg[index], alt_m[index] = ecef_to_geodetic(position_ecef)
            ecef_m[index] = position_ecef
            velocity_ecef_m_s[index] = velocity_ecef

        return StateTimeSeries(
            elapsed_s=elapsed_s,
            lat_deg=lat_deg,
            lon_deg=_clip_longitudes(lon_deg),
            alt_m=alt_m,
            phase=phases,
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )

    def _fallback_boost(
        self,
        origin_lla: Tuple[float, float, float],
        azimuth_deg: float,
        vehicle_config: VehicleConfig,
        t_start: str | datetime,
        dt: float,
        lambert_solution: LambertSolution | None,
    ) -> _BoostState:
        solution = lambert_solution or self._default_boost_solution(origin_lla, azimuth_deg, t_start)
        times = self._fallback._time_grid(solution.boost_time_s, dt)
        lat_deg, lon_deg, alt_m, ecef_m, velocity_ecef_m_s = build_boost_segment(
            origin_lla,
            solution.burnout_lla,
            times,
            solution.boost_time_s,
        )
        burnout_time = _to_iso_z(_as_utc_datetime(t_start) + timedelta(seconds=float(solution.boost_time_s)))
        target_velocity_ecef = eci_to_ecef(solution.burnout_position_eci, solution.v_burnout_eci, burnout_time)[1]
        if velocity_ecef_m_s.size:
            velocity_ecef_m_s[-1] = target_velocity_ecef
        series = StateTimeSeries(
            elapsed_s=times,
            lat_deg=lat_deg,
            lon_deg=_clip_longitudes(lon_deg),
            alt_m=alt_m,
            phase=["boost"] * len(times),
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )
        return _BoostState(
            series=series,
            final_state_eci=np.concatenate((solution.burnout_position_eci, solution.v_burnout_eci)),
            final_mass_kg=vehicle_config.dry_mass_kg,
            delta_v_budget_m_s=sum(
                _rocket_equation_delta_v(stage.initial_mass_kg, stage.burnout_mass_kg, stage.isp_s)
                for stage in _build_stage_schedule(vehicle_config, solution.speed_m_s, solution.boost_time_s)
            ),
            used_tudat=False,
        )

    def _configure_body_settings(self, environment_setup, vehicle_name: str, initial_mass_kg: float, vehicle_config: VehicleConfig):
        body_settings = environment_setup.get_default_body_settings(["Earth", "Sun", "Moon"], "Earth", "J2000")
        earth_settings = body_settings.get("Earth")
        if self.environment_config.use_nrlmsise00 and hasattr(environment_setup, "atmosphere") and hasattr(environment_setup.atmosphere, "nrlmsise00"):
            earth_settings.atmosphere_settings = environment_setup.atmosphere.nrlmsise00()
        if hasattr(environment_setup, "gravity_field") and hasattr(environment_setup.gravity_field, "predefined_spherical_harmonic"):
            gravity_order = int(max(self.environment_config.gravity_order, 0))
            gravity_degree = int(max(self.environment_config.gravity_degree, 0))
            if gravity_order > 0 and gravity_degree > 0 and hasattr(environment_setup.gravity_field, "egm96"):
                try:
                    earth_settings.gravity_field_settings = environment_setup.gravity_field.predefined_spherical_harmonic(
                        environment_setup.gravity_field.egm96,
                        maximum_degree=gravity_degree,
                        maximum_order=gravity_order,
                    )
                except TypeError:
                    earth_settings.gravity_field_settings = environment_setup.gravity_field.predefined_spherical_harmonic(
                        environment_setup.gravity_field.egm96,
                        maximum_degree=max(gravity_degree, gravity_order),
                    )

        body_settings.add_empty_settings(vehicle_name)
        vehicle_settings = body_settings.get(vehicle_name)
        vehicle_settings.constant_mass = float(initial_mass_kg)

        cd0 = float(vehicle_config.aero_table.cd(0.0, 0.0))
        if hasattr(environment_setup, "aerodynamic_coefficients") and hasattr(environment_setup.aerodynamic_coefficients, "constant"):
            try:
                vehicle_settings.aerodynamic_coefficient_settings = environment_setup.aerodynamic_coefficients.constant(
                    reference_area=vehicle_config.ref_area_m2,
                    force_coefficients=[cd0, 0.0, 0.0],
                )
            except TypeError:
                vehicle_settings.aerodynamic_coefficient_settings = environment_setup.aerodynamic_coefficients.constant(
                    reference_area=vehicle_config.ref_area_m2,
                    constant_force_coefficient=np.array([[cd0], [0.0], [0.0]], dtype=float),
                )

        if self.environment_config.enable_solar_radiation_pressure and hasattr(environment_setup, "radiation_pressure"):
            if hasattr(environment_setup.radiation_pressure, "cannonball_radiation_target"):
                vehicle_settings.radiation_pressure_target_settings = environment_setup.radiation_pressure.cannonball_radiation_target(
                    reference_area=vehicle_config.ref_area_m2,
                    radiation_pressure_coefficient=1.2,
                    occulting_bodies={"Sun": ["Earth"]},
                )

        return body_settings

    def _create_boost_accelerations(self, propagation_setup, vehicle_name: str):
        settings = {
            "Earth": [
                propagation_setup.acceleration.spherical_harmonic_gravity(
                    max(int(self.environment_config.gravity_degree), 2),
                    max(int(self.environment_config.gravity_order), 2),
                ),
                propagation_setup.acceleration.aerodynamic(),
            ],
            vehicle_name: [propagation_setup.acceleration.thrust_from_all_engines()],
        }
        if self.environment_config.include_third_body_gravity:
            settings["Sun"] = [propagation_setup.acceleration.point_mass_gravity()]
            settings["Moon"] = [propagation_setup.acceleration.point_mass_gravity()]
        if self.environment_config.enable_solar_radiation_pressure and hasattr(propagation_setup.acceleration, "radiation_pressure"):
            settings.setdefault("Sun", []).append(propagation_setup.acceleration.radiation_pressure())
        return settings

    def _create_midcourse_accelerations(self, propagation_setup):
        settings = {
            "Earth": [
                propagation_setup.acceleration.spherical_harmonic_gravity(
                    max(int(self.environment_config.gravity_degree), 2),
                    max(int(self.environment_config.gravity_order), 2),
                ),
                propagation_setup.acceleration.aerodynamic(),
            ]
        }
        if self.environment_config.include_third_body_gravity:
            settings["Sun"] = [propagation_setup.acceleration.point_mass_gravity()]
            settings["Moon"] = [propagation_setup.acceleration.point_mass_gravity()]
        if self.environment_config.enable_solar_radiation_pressure and hasattr(propagation_setup.acceleration, "radiation_pressure"):
            settings.setdefault("Sun", []).append(propagation_setup.acceleration.radiation_pressure())
        return settings

    def _dependent_variables(self, propagation_setup, vehicle_name: str):
        dependent_variables = [
            propagation_setup.dependent_variable.altitude(vehicle_name, "Earth"),
            propagation_setup.dependent_variable.latitude(vehicle_name, "Earth"),
            propagation_setup.dependent_variable.longitude(vehicle_name, "Earth"),
        ]
        if hasattr(propagation_setup.dependent_variable, "airspeed"):
            dependent_variables.append(propagation_setup.dependent_variable.airspeed(vehicle_name, "Earth"))
        if hasattr(propagation_setup.dependent_variable, "mach_number"):
            dependent_variables.append(propagation_setup.dependent_variable.mach_number(vehicle_name, "Earth"))
        if hasattr(propagation_setup.dependent_variable, "body_mass"):
            dependent_variables.append(propagation_setup.dependent_variable.body_mass(vehicle_name))
        return dependent_variables

    def _load_standard_kernels(self, spice) -> None:  # pragma: no cover - exercised only with tudatpy
        candidate_dirs = [
            os.path.join(os.path.expanduser("~"), ".tudat", "resource", "spice_kernels"),
            os.path.join(
                os.path.dirname(tudatpy.__file__),
                "temp",
                "db",
                "cache",
                "tudat_legacy",
                "spice_kernels",
            ),
        ]
        preferred_ephemerides = (
            "tudat_merged_spk_kernel.bsp",
            "inpop19a_TDB_m100_p100_spice.bsp",
            "de430_mar097_small.bsp",
        )

        for kernel_dir in candidate_dirs:
            if not os.path.isdir(kernel_dir):
                continue
            alternative = [os.path.join(kernel_dir, name) for name in preferred_ephemerides if os.path.exists(os.path.join(kernel_dir, name))]
            if alternative:
                spice.load_standard_kernels(alternative)
                return

        spice.load_standard_kernels()

    def _fixed_step_integrator(self, propagation_setup, step_size: float):  # pragma: no cover - exercised only with tudatpy
        kwargs = {
            "coefficient_set": propagation_setup.integrator.CoefficientSets.rkdp_87,
        }
        try:
            return propagation_setup.integrator.runge_kutta_fixed_step(
                step_size=step_size,
                **kwargs,
            )
        except TypeError:
            try:
                return propagation_setup.integrator.runge_kutta_fixed_step(
                    time_step=step_size,
                    **kwargs,
                )
            except TypeError:
                return propagation_setup.integrator.runge_kutta_fixed_step(
                    step_size,
                    kwargs["coefficient_set"],
                )

    def _mass_propagator_settings(
        self,
        propagation_setup,
        vehicle_name: str,
        mass_rate_models,
        initial_mass_kg: float,
        termination_settings,
        initial_time: float | None = None,
        integrator_settings=None,
    ):  # pragma: no cover - exercised only with tudatpy
        initial_masses = np.asarray([initial_mass_kg], dtype=float)
        try:
            return propagation_setup.propagator.mass(
                bodies_to_integrate=[vehicle_name],
                mass_rate_models=mass_rate_models,
                initial_states=initial_masses,
            )
        except TypeError:
            try:
                return propagation_setup.propagator.mass(
                    [vehicle_name],
                    mass_rate_models,
                    initial_masses,
                    termination_settings,
                )
            except TypeError:
                if initial_time is None or integrator_settings is None:
                    raise
                return propagation_setup.propagator.mass(
                    [vehicle_name],
                    mass_rate_models,
                    initial_masses,
                    initial_time,
                    integrator_settings,
                    termination_settings,
                )

    def _entry_termination_settings(
        self,
        propagation_setup,
        vehicle_name: str,
        final_time_s: float,
    ):
        time_termination = propagation_setup.propagator.time_termination(final_time_s)
        if not hasattr(propagation_setup.propagator, "dependent_variable_termination"):
            return time_termination
        altitude_variable = propagation_setup.dependent_variable.altitude(vehicle_name, "Earth")
        altitude_termination = propagation_setup.propagator.dependent_variable_termination(
            dependent_variable_settings=altitude_variable,
            limit_value=100000.0,
            use_as_lower_limit=True,
        )
        if hasattr(propagation_setup.propagator, "hybrid_termination"):
            return propagation_setup.propagator.hybrid_termination(
                [time_termination, altitude_termination],
                fulfill_single_condition=True,
            )
        return time_termination

    def _fixed_thrust_settings(self, environment_setup, propagation_setup, thrust_n: float, isp_s: float):
        thrust_function = lambda _current_time: float(thrust_n)
        if hasattr(propagation_setup, "thrust") and hasattr(propagation_setup.thrust, "custom_thrust_magnitude_fixed_isp"):
            return propagation_setup.thrust.custom_thrust_magnitude_fixed_isp(
                thrust_function,
                float(isp_s),
            )
        if hasattr(environment_setup, "thrust") and hasattr(environment_setup.thrust, "custom_thrust_magnitude_fixed_isp"):
            try:
                return environment_setup.thrust.custom_thrust_magnitude_fixed_isp(
                    thrust_magnitude=thrust_n,
                    specific_impulse=isp_s,
                )
            except TypeError:
                return environment_setup.thrust.custom_thrust_magnitude_fixed_isp(
                    thrust_function,
                    float(isp_s),
                )
        raise AttributeError("No compatible Tudat thrust settings factory is available")

    def _run_tudat_stage(  # pragma: no cover - exercised only with tudatpy
        self,
        stage: BoostStage,
        initial_state_eci: np.ndarray,
        launch_epoch_s: float,
        total_boost_time_s: float,
        vehicle_config: VehicleConfig,
        target_velocity_eci: np.ndarray,
    ) -> tuple[StateTimeSeries, np.ndarray, float]:
        spice, result2array, constants, environment_setup, propagation_setup, simulator = self._import_tudat_modules()
        self._load_standard_kernels(spice)

        vehicle_name = "BallisticVehicle"
        stage_start_epoch_s = launch_epoch_s + float(stage.start_time_s)
        stage_end_epoch_s = launch_epoch_s + float(stage.end_time_s)

        body_settings = self._configure_body_settings(environment_setup, vehicle_name, stage.initial_mass_kg, vehicle_config)
        bodies = environment_setup.create_system_of_bodies(body_settings)

        if hasattr(environment_setup, "add_flight_conditions"):
            environment_setup.add_flight_conditions(bodies, vehicle_name, "Earth")

        guidance = _GravityTurnGuidance(
            target_velocity_eci=target_velocity_eci,
            initial_position_eci=np.asarray(initial_state_eci[:3], dtype=float),
            boost_start_epoch_s=launch_epoch_s,
            total_boost_time_s=total_boost_time_s,
        )
        if hasattr(environment_setup, "rotation_model"):
            environment_setup.add_rotation_model(
                bodies,
                vehicle_name,
                environment_setup.rotation_model.custom_inertial_direction_based(guidance, "J2000", vehicle_name + "_Fixed"),
            )

        if hasattr(environment_setup, "add_engine_model"):
            thrust_settings = self._fixed_thrust_settings(environment_setup, propagation_setup, stage.thrust_n, stage.isp_s)
            environment_setup.add_engine_model(vehicle_name, "main_engine", thrust_settings, bodies)

        acceleration_models = propagation_setup.create_acceleration_models(
            bodies,
            {vehicle_name: self._create_boost_accelerations(propagation_setup, vehicle_name)},
            [vehicle_name],
            ["Earth"],
        )

        mass_rate_models = None
        if hasattr(propagation_setup, "create_mass_rate_models"):
            mass_rate_settings = {vehicle_name: [propagation_setup.mass_rate.from_thrust()]}
            mass_rate_models = propagation_setup.create_mass_rate_models(
                bodies,
                mass_rate_settings,
                acceleration_models,
            )

        dependent_variables = self._dependent_variables(propagation_setup, vehicle_name)
        step_size = float(np.clip(stage.duration_s / 80.0, 0.25, 2.0))
        integrator_settings = self._fixed_step_integrator(propagation_setup, step_size)
        termination_settings = propagation_setup.propagator.time_termination(stage_end_epoch_s)

        translational_settings = propagation_setup.propagator.translational(
            central_bodies=["Earth"],
            acceleration_models=acceleration_models,
            bodies_to_integrate=[vehicle_name],
            initial_states=np.asarray(initial_state_eci, dtype=float),
            initial_time=stage_start_epoch_s,
            integrator_settings=integrator_settings,
            termination_settings=termination_settings,
            output_variables=dependent_variables,
        )

        if mass_rate_models is not None:
            mass_settings = self._mass_propagator_settings(
                propagation_setup=propagation_setup,
                vehicle_name=vehicle_name,
                mass_rate_models=mass_rate_models,
                initial_mass_kg=stage.initial_mass_kg,
                termination_settings=termination_settings,
                initial_time=stage_start_epoch_s,
                integrator_settings=integrator_settings,
            )
            propagator_settings = propagation_setup.propagator.multitype(
                [translational_settings, mass_settings],
                integrator_settings=integrator_settings,
                initial_time=stage_start_epoch_s,
                termination_settings=termination_settings,
                output_variables=dependent_variables,
            )
        else:
            propagator_settings = translational_settings

        dynamics_simulator = simulator.create_dynamics_simulator(bodies, propagator_settings)
        state_history = result2array(dynamics_simulator.propagation_results.state_history)
        dependent_history = result2array(dynamics_simulator.propagation_results.dependent_variable_history)
        epochs_s = np.asarray(state_history[:, 0], dtype=float)
        states_eci = np.asarray(state_history[:, 1:7], dtype=float)

        phase = ["boost"] * len(epochs_s)
        series = self._series_from_eci_history(epochs_s, states_eci, phase)
        body_mass_column = dependent_history[:, -1] if dependent_history.shape[1] > 1 else np.full(len(epochs_s), stage.burnout_mass_kg, dtype=float)
        final_mass_kg = float(body_mass_column[-1])
        return series, np.asarray(states_eci[-1], dtype=float), final_mass_kg

    def propagate_boost(
        self,
        origin_lla: Tuple[float, float, float],
        azimuth_deg: float,
        vehicle_config: VehicleConfig,
        t_start: str | datetime,
        dt: float = 1.0,
        lambert_solution: LambertSolution | None = None,
    ) -> StateTimeSeries:
        boost_result = self._propagate_boost_state(
            origin_lla=origin_lla,
            azimuth_deg=azimuth_deg,
            vehicle_config=vehicle_config,
            t_start=t_start,
            dt=dt,
            lambert_solution=lambert_solution,
        )
        return boost_result.series

    def _propagate_boost_state(
        self,
        origin_lla: Tuple[float, float, float],
        azimuth_deg: float,
        vehicle_config: VehicleConfig,
        t_start: str | datetime,
        dt: float,
        lambert_solution: LambertSolution | None,
    ) -> _BoostState:
        solution = lambert_solution or self._default_boost_solution(origin_lla, azimuth_deg, t_start)
        if not self.available:
            return self._fallback_boost(origin_lla, azimuth_deg, vehicle_config, t_start, dt, solution)

        try:
            stage_schedule = _build_stage_schedule(vehicle_config, solution.speed_m_s, solution.boost_time_s)
            launch_epoch_s = _seconds_since_j2000(t_start)
            launch_time_iso = _to_iso_z(_as_utc_datetime(t_start))
            origin_ecef = geodetic_to_ecef(*origin_lla)
            initial_state_eci = np.concatenate(ecef_to_eci(origin_ecef, np.zeros(3, dtype=float), launch_time_iso))

            target_velocity_eci = np.asarray(solution.v_burnout_eci, dtype=float)
            stage_series: list[StateTimeSeries] = []
            current_state = initial_state_eci
            current_mass_kg = float(vehicle_config.mass_kg)

            for stage in stage_schedule:
                series, current_state, final_mass_kg = self._run_tudat_stage(
                    stage=stage,
                    initial_state_eci=current_state,
                    launch_epoch_s=launch_epoch_s,
                    total_boost_time_s=float(solution.boost_time_s),
                    vehicle_config=vehicle_config,
                    target_velocity_eci=target_velocity_eci,
                )
                stage_series.append(series)
                if stage.index < vehicle_config.n_stages:
                    current_mass_kg = max(final_mass_kg - stage.structural_mass_kg, vehicle_config.dry_mass_kg)
                else:
                    current_mass_kg = final_mass_kg

            combined = stage_series[0]
            for stage_series_item in stage_series[1:]:
                combined = self._merge_series(combined, stage_series_item)
            combined = self._resample_series(combined, dt)

            return _BoostState(
                series=combined,
                final_state_eci=np.asarray(current_state, dtype=float),
                final_mass_kg=current_mass_kg,
                delta_v_budget_m_s=sum(stage.delta_v_m_s for stage in stage_schedule),
                used_tudat=True,
            )
        except Exception as exc:
            self.last_error = f"boost phase fallback: {type(exc).__name__}: {exc}"
            return self._fallback_boost(origin_lla, azimuth_deg, vehicle_config, t_start, dt, solution)

    def detect_atmosphere_entry(self, state_history: StateTimeSeries) -> int | None:
        altitudes = np.asarray(state_history.alt_m, dtype=float)
        below_entry = np.nonzero(altitudes < 100000.0)[0]
        if below_entry.size == 0:
            return None
        return int(below_entry[0])

    def _clip_to_entry(self, series: StateTimeSeries) -> StateTimeSeries:
        entry_index = self.detect_atmosphere_entry(series)
        if entry_index is None:
            return _clone_series(series)
        end_index = entry_index + 1
        return StateTimeSeries(
            elapsed_s=np.asarray(series.elapsed_s[:end_index], dtype=float).copy(),
            lat_deg=np.asarray(series.lat_deg[:end_index], dtype=float).copy(),
            lon_deg=np.asarray(series.lon_deg[:end_index], dtype=float).copy(),
            alt_m=np.asarray(series.alt_m[:end_index], dtype=float).copy(),
            phase=list(series.phase[:end_index]),
            ecef_m=None if series.ecef_m is None else np.asarray(series.ecef_m[:end_index], dtype=float).copy(),
            velocity_ecef_m_s=None if series.velocity_ecef_m_s is None else np.asarray(series.velocity_ecef_m_s[:end_index], dtype=float).copy(),
        )

    def _clip_to_ground(self, series: StateTimeSeries) -> StateTimeSeries:
        altitudes = np.asarray(series.alt_m, dtype=float)
        impact_indices = np.nonzero(altitudes <= 0.0)[0]
        if impact_indices.size == 0:
            return _clone_series(series)

        impact_index = int(impact_indices[0])
        if impact_index == 0:
            return StateTimeSeries(
                elapsed_s=np.asarray([float(series.elapsed_s[0])], dtype=float),
                lat_deg=np.asarray([float(series.lat_deg[0])], dtype=float),
                lon_deg=np.asarray([float(series.lon_deg[0])], dtype=float),
                alt_m=np.asarray([0.0], dtype=float),
                phase=[series.phase[0]],
                ecef_m=None if series.ecef_m is None else np.asarray(series.ecef_m[:1], dtype=float).copy(),
                velocity_ecef_m_s=None if series.velocity_ecef_m_s is None else np.asarray(series.velocity_ecef_m_s[:1], dtype=float).copy(),
            )

        previous_index = impact_index - 1
        previous_altitude = float(altitudes[previous_index])
        impact_altitude = float(altitudes[impact_index])
        if math.isclose(previous_altitude, impact_altitude):
            fraction = 1.0
        else:
            fraction = float(np.clip((0.0 - previous_altitude) / (impact_altitude - previous_altitude), 0.0, 1.0))

        elapsed_s = np.concatenate(
            (
                np.asarray(series.elapsed_s[:impact_index], dtype=float),
                np.asarray(
                    [
                        float(series.elapsed_s[previous_index])
                        + fraction * float(series.elapsed_s[impact_index] - series.elapsed_s[previous_index])
                    ],
                    dtype=float,
                ),
            )
        )
        lat_deg = np.concatenate(
            (
                np.asarray(series.lat_deg[:impact_index], dtype=float),
                np.asarray(
                    [
                        float(series.lat_deg[previous_index])
                        + fraction * float(series.lat_deg[impact_index] - series.lat_deg[previous_index])
                    ],
                    dtype=float,
                ),
            )
        )
        lon_pair_rad = np.unwrap(np.radians([series.lon_deg[previous_index], series.lon_deg[impact_index]]))
        lon_deg = np.concatenate(
            (
                np.asarray(series.lon_deg[:impact_index], dtype=float),
                _clip_longitudes(
                    np.asarray(
                        [
                            math.degrees(float(lon_pair_rad[0] + fraction * (lon_pair_rad[1] - lon_pair_rad[0])))
                        ],
                        dtype=float,
                    )
                ),
            )
        )
        alt_m = np.concatenate((np.asarray(series.alt_m[:impact_index], dtype=float), np.asarray([0.0], dtype=float)))
        phase = list(series.phase[:impact_index]) + [series.phase[impact_index]]

        ecef_m = None
        velocity_ecef_m_s = None
        if series.ecef_m is not None:
            ecef_m = np.concatenate(
                (
                    np.asarray(series.ecef_m[:impact_index], dtype=float),
                    np.asarray(
                        [
                            np.asarray(series.ecef_m[previous_index], dtype=float)
                            + fraction
                            * (np.asarray(series.ecef_m[impact_index], dtype=float) - np.asarray(series.ecef_m[previous_index], dtype=float))
                        ],
                        dtype=float,
                    ),
                ),
                axis=0,
            )
        if series.velocity_ecef_m_s is not None:
            velocity_ecef_m_s = np.concatenate(
                (
                    np.asarray(series.velocity_ecef_m_s[:impact_index], dtype=float),
                    np.asarray(
                        [
                            np.asarray(series.velocity_ecef_m_s[previous_index], dtype=float)
                            + fraction
                            * (
                                np.asarray(series.velocity_ecef_m_s[impact_index], dtype=float)
                                - np.asarray(series.velocity_ecef_m_s[previous_index], dtype=float)
                            )
                        ],
                        dtype=float,
                    ),
                ),
                axis=0,
            )

        return StateTimeSeries(
            elapsed_s=elapsed_s,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            alt_m=alt_m,
            phase=phase,
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )

    def _fallback_midcourse(
        self,
        burnout_state_eci: np.ndarray,
        t_burnout: str | datetime,
        t_entry: float,
        dt: float,
        vehicle_config: VehicleConfig,
    ) -> StateTimeSeries:
        coast_times_s = self._fallback._time_grid(max(float(t_entry), dt), dt)
        lat_deg, lon_deg, alt_m, ecef_m, velocity_ecef_m_s = propagate_midcourse_segment(
            np.asarray(burnout_state_eci[:3], dtype=float),
            np.asarray(burnout_state_eci[3:], dtype=float),
            coast_times_s,
            coast_start_time=t_burnout,
            vehicle_config=vehicle_config,
        )
        phases = ["coast"] * len(coast_times_s)
        entry_index = np.nonzero(alt_m < 100000.0)[0]
        if entry_index.size:
            phases[entry_index[0] :] = ["reentry"] * (len(phases) - entry_index[0])
        series = StateTimeSeries(
            elapsed_s=coast_times_s,
            lat_deg=lat_deg,
            lon_deg=_clip_longitudes(lon_deg),
            alt_m=alt_m,
            phase=phases,
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )
        return self._clip_to_entry(series)

    def _fallback_terminal(
        self,
        entry_state_eci: np.ndarray,
        entry_time: str | datetime,
        duration_s: float,
        dt: float,
        vehicle_config: VehicleConfig,
    ) -> StateTimeSeries:
        terminal_duration_s = max(float(duration_s), 600.0)
        terminal_times_s = self._fallback._time_grid(max(terminal_duration_s, dt), dt)
        lat_deg, lon_deg, alt_m, ecef_m, velocity_ecef_m_s = propagate_midcourse_segment(
            np.asarray(entry_state_eci[:3], dtype=float),
            np.asarray(entry_state_eci[3:], dtype=float),
            terminal_times_s,
            coast_start_time=entry_time,
            vehicle_config=vehicle_config,
        )
        series = StateTimeSeries(
            elapsed_s=terminal_times_s,
            lat_deg=lat_deg,
            lon_deg=_clip_longitudes(lon_deg),
            alt_m=alt_m,
            phase=["reentry"] * len(terminal_times_s),
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )
        return self._clip_to_ground(series)

    def _propagate_midcourse_tudat(  # pragma: no cover - exercised only with tudatpy
        self,
        burnout_state_eci: np.ndarray,
        t_burnout: str | datetime,
        max_coast_time_s: float,
        dt: float,
        vehicle_config: VehicleConfig,
        mass_kg: float,
    ) -> StateTimeSeries:
        spice, result2array, _, environment_setup, propagation_setup, simulator = self._import_tudat_modules()
        self._load_standard_kernels(spice)

        vehicle_name = "BallisticVehicle"
        start_epoch_s = _seconds_since_j2000(t_burnout)
        body_settings = self._configure_body_settings(environment_setup, vehicle_name, mass_kg, vehicle_config)
        bodies = environment_setup.create_system_of_bodies(body_settings)
        if hasattr(environment_setup, "add_flight_conditions"):
            environment_setup.add_flight_conditions(bodies, vehicle_name, "Earth")

        acceleration_models = propagation_setup.create_acceleration_models(
            bodies,
            {vehicle_name: self._create_midcourse_accelerations(propagation_setup)},
            [vehicle_name],
            ["Earth"],
        )
        dependent_variables = self._dependent_variables(propagation_setup, vehicle_name)
        step_size = float(np.clip(dt / 2.0, 0.5, 10.0))
        integrator_settings = self._fixed_step_integrator(propagation_setup, step_size)
        termination_settings = self._entry_termination_settings(
            propagation_setup=propagation_setup,
            vehicle_name=vehicle_name,
            final_time_s=start_epoch_s + max(float(max_coast_time_s), dt),
        )
        propagator_settings = propagation_setup.propagator.translational(
            central_bodies=["Earth"],
            acceleration_models=acceleration_models,
            bodies_to_integrate=[vehicle_name],
            initial_states=np.asarray(burnout_state_eci, dtype=float),
            initial_time=start_epoch_s,
            integrator_settings=integrator_settings,
            termination_settings=termination_settings,
            output_variables=dependent_variables,
        )
        dynamics_simulator = simulator.create_dynamics_simulator(bodies, propagator_settings)
        state_history = result2array(dynamics_simulator.propagation_results.state_history)
        epochs_s = np.asarray(state_history[:, 0], dtype=float)
        states_eci = np.asarray(state_history[:, 1:7], dtype=float)
        series = self._series_from_eci_history(epochs_s, states_eci, ["coast"] * len(epochs_s))
        entry_index = self.detect_atmosphere_entry(series)
        if entry_index is not None:
            phases = ["coast"] * entry_index + ["reentry"] * (len(series.phase) - entry_index)
            series = StateTimeSeries(
                elapsed_s=series.elapsed_s,
                lat_deg=series.lat_deg,
                lon_deg=series.lon_deg,
                alt_m=series.alt_m,
                phase=phases,
                ecef_m=series.ecef_m,
                velocity_ecef_m_s=series.velocity_ecef_m_s,
            )
        return self._clip_to_entry(self._resample_series(series, dt))

    def _propagate_midcourse_with_backend(
        self,
        burnout_state_eci: np.ndarray,
        t_burnout: str | datetime,
        t_entry: float,
        dt: float = 1.0,
        vehicle_config: VehicleConfig | None = None,
        mass_kg: float | None = None,
    ) -> tuple[StateTimeSeries, bool]:
        vehicle = vehicle_config or GENERIC_ICBM
        if not self.available:
            return self._fallback_midcourse(burnout_state_eci, t_burnout, t_entry, dt, vehicle), False

        try:
            return (
                self._propagate_midcourse_tudat(
                    burnout_state_eci=np.asarray(burnout_state_eci, dtype=float),
                    t_burnout=t_burnout,
                    max_coast_time_s=max(float(t_entry), dt),
                    dt=dt,
                    vehicle_config=vehicle,
                    mass_kg=float(mass_kg if mass_kg is not None else vehicle.dry_mass_kg),
                ),
                True,
            )
        except Exception as exc:
            self.last_error = f"midcourse phase fallback: {type(exc).__name__}: {exc}"
            return self._fallback_midcourse(burnout_state_eci, t_burnout, t_entry, dt, vehicle), False

    def propagate_midcourse(
        self,
        burnout_state_eci: np.ndarray,
        t_burnout: str | datetime,
        t_entry: float,
        dt: float = 1.0,
        vehicle_config: VehicleConfig | None = None,
        mass_kg: float | None = None,
    ) -> StateTimeSeries:
        vehicle = vehicle_config or GENERIC_ICBM
        series, _ = self._propagate_midcourse_with_backend(
            burnout_state_eci=np.asarray(burnout_state_eci, dtype=float),
            t_burnout=t_burnout,
            t_entry=t_entry,
            dt=dt,
            vehicle_config=vehicle,
            mass_kg=mass_kg,
        )
        return series

    def propagate_ballistic(
        self,
        origin_lla: Tuple[float, float, float],
        target_lla: Tuple[float, float, float],
        dt: float,
        launch_time: str = "2000-01-01T12:00:00Z",
        total_time_s: float | None = None,
        apogee_scale: float = 1.0,
        lambert_solution: LambertSolution | None = None,
        vehicle_config: VehicleConfig | None = None,
    ) -> StateTimeSeries:
        vehicle = vehicle_config or GENERIC_ICBM
        if lambert_solution is None:
            lambert_solution = minimum_energy_trajectory(
                origin_lla,
                target_lla,
                launch_time=launch_time,
                t_flight=total_time_s,
                mode=self._mode_from_apogee_scale(apogee_scale),
            )

        if not self.available:
            self.last_backend = "scipy-fallback"
            self.last_error = "tudatpy is not available"
            return self._fallback.propagate_ballistic(
                origin_lla,
                target_lla,
                dt=dt,
                launch_time=launch_time,
                total_time_s=lambert_solution.t_flight_s,
                apogee_scale=apogee_scale,
                lambert_solution=lambert_solution,
                vehicle_config=vehicle,
            )

        try:
            self.last_error = None
            boost = self._propagate_boost_state(
                origin_lla=origin_lla,
                azimuth_deg=lambert_solution.azimuth_deg,
                vehicle_config=vehicle,
                t_start=launch_time,
                dt=dt,
                lambert_solution=lambert_solution,
            )

            burnout_elapsed_s = float(boost.series.elapsed_s[-1])
            burnout_time = _to_iso_z(_as_utc_datetime(launch_time) + timedelta(seconds=burnout_elapsed_s))
            burnout_position_eci = np.asarray(boost.final_state_eci[:3], dtype=float)
            remaining_time_s = max(float(lambert_solution.t_flight_s) - burnout_elapsed_s, dt)
            corrected_velocity_eci, _ = solve_lambert_problem(
                burnout_position_eci,
                lambert_solution.impact_position_eci,
                remaining_time_s,
            )

            if boost.series.velocity_ecef_m_s is not None and boost.series.ecef_m is not None:
                boost.series.velocity_ecef_m_s[-1] = eci_to_ecef(burnout_position_eci, corrected_velocity_eci, burnout_time)[1]

            midcourse, midcourse_used_tudat = self._propagate_midcourse_with_backend(
                burnout_state_eci=np.concatenate((burnout_position_eci, corrected_velocity_eci)),
                t_burnout=burnout_time,
                t_entry=remaining_time_s,
                dt=dt,
                vehicle_config=vehicle,
                mass_kg=boost.final_mass_kg,
            )

            combined = self._merge_series(boost.series, midcourse)
            if midcourse.elapsed_s.size and midcourse.ecef_m is not None and midcourse.velocity_ecef_m_s is not None:
                entry_elapsed_s = float(midcourse.elapsed_s[-1])
                terminal_remaining_s = max(remaining_time_s - entry_elapsed_s, 0.0)
                if terminal_remaining_s > 0.0:
                    entry_time = _to_iso_z(_as_utc_datetime(burnout_time) + timedelta(seconds=entry_elapsed_s))
                    entry_state_eci = np.concatenate(
                        ecef_to_eci(
                            midcourse.ecef_m[-1],
                            midcourse.velocity_ecef_m_s[-1],
                            entry_time,
                        )
                    )
                    terminal = self._fallback_terminal(
                        entry_state_eci=entry_state_eci,
                        entry_time=entry_time,
                        duration_s=terminal_remaining_s,
                        dt=dt,
                        vehicle_config=vehicle,
                    )
                    combined = self._merge_series(combined, terminal)
            combined = self._resample_series(combined, dt)
            self.last_backend = "tudat" if boost.used_tudat and midcourse_used_tudat else "scipy-fallback"
            return combined
        except Exception as exc:
            self.last_backend = "scipy-fallback"
            self.last_error = f"ballistic fallback: {type(exc).__name__}: {exc}"
            return self._fallback.propagate_ballistic(
                origin_lla,
                target_lla,
                dt=dt,
                launch_time=launch_time,
                total_time_s=lambert_solution.t_flight_s,
                apogee_scale=apogee_scale,
                lambert_solution=lambert_solution,
                vehicle_config=vehicle,
            )
