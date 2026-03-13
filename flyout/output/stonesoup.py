"""Stone Soup export helpers and reference tracking pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np


@dataclass
class RadarSimulationResult:
    ground_truth_path: Any
    radar: Any
    detections: list[tuple[datetime, set[Any]]]


@dataclass
class RadarTrackingResult:
    ground_truth_path: Any
    radar: Any
    detections: list[tuple[datetime, set[Any]]]
    estimated_track: Any
    ospa_distances_m: np.ndarray
    mean_ospa_m: float
    max_ospa_m: float


@dataclass
class IMMTrackingResult:
    ground_truth_path: Any
    radar: Any
    detections: list[tuple[datetime, set[Any]]]
    estimated_track: Any
    model_names: tuple[str, ...]
    model_probabilities: np.ndarray
    phase_labels: tuple[str, ...]


def _require_stonesoup():
    try:
        from stonesoup.metricgenerator.manager import SimpleManager
        from stonesoup.metricgenerator.ospametric import OSPAMetric
        from stonesoup.measures.state import Euclidean
        from stonesoup.models.measurement.linear import LinearGaussian
        from stonesoup.models.measurement.nonlinear import CartesianToElevationBearingRange
        from stonesoup.models.transition.linear import CombinedLinearGaussianTransitionModel, ConstantAcceleration
        from stonesoup.predictor.kalman import ExtendedKalmanPredictor, KalmanPredictor
        from stonesoup.reader.generic import DictionaryGroundTruthReader
        from stonesoup.sensor.radar import RadarElevationBearingRange
        from stonesoup.simulator.simple import SimpleDetectionSimulator
        from stonesoup.types.array import CovarianceMatrix, StateVector
        from stonesoup.types.detection import Detection
        from stonesoup.types.groundtruth import GroundTruthPath, GroundTruthState
        from stonesoup.types.hypothesis import SingleHypothesis
        from stonesoup.types.state import GaussianState
        from stonesoup.types.track import Track
        from stonesoup.updater.kalman import ExtendedKalmanUpdater, KalmanUpdater
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("stonesoup is not installed. Install flyout[integration] to enable this export.") from exc

    return {
        "SimpleManager": SimpleManager,
        "OSPAMetric": OSPAMetric,
        "Euclidean": Euclidean,
        "LinearGaussian": LinearGaussian,
        "CartesianToElevationBearingRange": CartesianToElevationBearingRange,
        "CombinedLinearGaussianTransitionModel": CombinedLinearGaussianTransitionModel,
        "ConstantAcceleration": ConstantAcceleration,
        "ExtendedKalmanPredictor": ExtendedKalmanPredictor,
        "KalmanPredictor": KalmanPredictor,
        "DictionaryGroundTruthReader": DictionaryGroundTruthReader,
        "RadarElevationBearingRange": RadarElevationBearingRange,
        "SimpleDetectionSimulator": SimpleDetectionSimulator,
        "CovarianceMatrix": CovarianceMatrix,
        "StateVector": StateVector,
        "Detection": Detection,
        "GroundTruthPath": GroundTruthPath,
        "GroundTruthState": GroundTruthState,
        "SingleHypothesis": SingleHypothesis,
        "GaussianState": GaussianState,
        "Track": Track,
        "ExtendedKalmanUpdater": ExtendedKalmanUpdater,
        "KalmanUpdater": KalmanUpdater,
    }


def _seconds_between(current: datetime, previous: datetime) -> float:
    return max((current - previous).total_seconds(), 1.0e-6)


def _track_rows(path) -> list[dict[str, float | datetime | int]]:
    rows = []
    for state in path:
        rows.append(
            {
                "time": state.timestamp,
                "path_id": 1,
                "x": float(state.state_vector[0, 0]),
                "vx": float(state.state_vector[1, 0]),
                "y": float(state.state_vector[2, 0]),
                "vy": float(state.state_vector[3, 0]),
                "z": float(state.state_vector[4, 0]),
                "vz": float(state.state_vector[5, 0]),
            }
        )
    return rows


def _groundtruth_reader(path, deps):
    return deps["DictionaryGroundTruthReader"](
        dictionaries=_track_rows(path),
        state_vector_fields=["x", "vx", "y", "vy", "z", "vz"],
        time_field="time",
        path_id_field="path_id",
    )


def _radar_noise_covariance(angle_noise_deg: float, range_noise_m: float) -> np.ndarray:
    return np.diag([np.radians(angle_noise_deg) ** 2, np.radians(angle_noise_deg) ** 2, range_noise_m**2])


def _build_fixed_radar(truth_track, deps, radar_position_ecef_m: np.ndarray | None, angle_noise_deg: float, range_noise_m: float, max_range_m: float):
    radar_position = truth_track.ecef[0] if radar_position_ecef_m is None else np.asarray(radar_position_ecef_m, dtype=float)
    return deps["RadarElevationBearingRange"](
        position_mapping=(0, 2, 4),
        noise_covar=deps["CovarianceMatrix"](_radar_noise_covariance(angle_noise_deg, range_noise_m)),
        position=deps["StateVector"](radar_position.reshape(3, 1)),
        ndim_state=6,
        max_range=float(max_range_m),
    )


def _simulate_radar(truth_track, deps, radar_position_ecef_m: np.ndarray | None, angle_noise_deg: float, range_noise_m: float, max_range_m: float, detection_probability: float, clutter_rate: float, seed: int) -> RadarSimulationResult:
    ground_truth_path = to_stonesoup_path(truth_track)
    radar = _build_fixed_radar(
        truth_track=truth_track,
        deps=deps,
        radar_position_ecef_m=radar_position_ecef_m,
        angle_noise_deg=angle_noise_deg,
        range_noise_m=range_noise_m,
        max_range_m=max_range_m,
    )
    simulator = deps["SimpleDetectionSimulator"](
        groundtruth=_groundtruth_reader(ground_truth_path, deps),
        measurement_model=radar.measurement_model,
        meas_range=np.asarray([[-np.pi / 2.0, np.pi / 2.0], [-np.pi, np.pi], [0.0, max_range_m]], dtype=float),
        detection_probability=float(detection_probability),
        clutter_rate=float(clutter_rate),
        seed=int(seed),
    )
    detections = [(timestamp, set(batch)) for timestamp, batch in simulator]
    return RadarSimulationResult(ground_truth_path=ground_truth_path, radar=radar, detections=detections)


def _initial_acceleration(path, dt_s: float) -> np.ndarray:
    if len(path) < 2:
        return np.zeros(3, dtype=float)
    return np.asarray(
        [
            float(path[1].state_vector[1, 0] - path[0].state_vector[1, 0]),
            float(path[1].state_vector[3, 0] - path[0].state_vector[3, 0]),
            float(path[1].state_vector[5, 0] - path[0].state_vector[5, 0]),
        ],
        dtype=float,
    ) / max(float(dt_s), 1.0e-6)


def _initial_ca_state(path, deps, dt_s: float):
    first = path[0].state_vector
    accel = _initial_acceleration(path, dt_s)
    return deps["GaussianState"](
        deps["StateVector"](
            [
                [float(first[0, 0])],
                [float(first[1, 0])],
                [float(accel[0])],
                [float(first[2, 0])],
                [float(first[3, 0])],
                [float(accel[1])],
                [float(first[4, 0])],
                [float(first[5, 0])],
                [float(accel[2])],
            ]
        ),
        deps["CovarianceMatrix"](
            np.diag([100.0**2, 50.0**2, 15.0**2, 100.0**2, 50.0**2, 15.0**2, 100.0**2, 50.0**2, 15.0**2])
        ),
        timestamp=path[0].timestamp,
    )


def _extract_ospa_distances(metric) -> np.ndarray:
    values = []
    metric_items = metric.value if isinstance(metric.value, list) else [metric]
    for metric_item in metric_items:
        distance_value = metric_item.value
        if isinstance(distance_value, dict):
            distance_value = distance_value["distance"]
        values.append(float(distance_value))
    return np.asarray(values, dtype=float)


def _mix_gaussian_states(states, weights, deps, timestamp: datetime):
    vectors = [np.asarray(state.state_vector, dtype=float).reshape(-1, 1) for state in states]
    covariances = [np.asarray(state.covar, dtype=float) for state in states]
    mixed_vector = sum(weight * vector for weight, vector in zip(weights, vectors))
    mixed_covariance = np.zeros_like(covariances[0])
    for weight, vector, covariance in zip(weights, vectors, covariances):
        delta = vector - mixed_vector
        mixed_covariance += weight * (covariance + delta @ delta.T)
    return deps["GaussianState"](
        deps["StateVector"](mixed_vector),
        deps["CovarianceMatrix"](mixed_covariance),
        timestamp=timestamp,
    )


def _acceleration_probability(history: list[tuple[np.ndarray, datetime]], threshold_m_s2: float, slope_m_s2: float) -> np.ndarray:
    if len(history) < 3:
        return np.asarray([1.0, 1.0], dtype=float)

    p0, t0 = history[-3]
    p1, t1 = history[-2]
    p2, t2 = history[-1]
    dt1 = _seconds_between(t1, t0)
    dt2 = _seconds_between(t2, t1)
    v1 = (p1 - p0) / dt1
    v2 = (p2 - p1) / dt2
    accel_mag = float(np.linalg.norm((v2 - v1) / max((dt1 + dt2) / 2.0, 1.0e-6)))
    maneuver_probability = 1.0 / (1.0 + np.exp(-(accel_mag - threshold_m_s2) / max(slope_m_s2, 1.0)))
    ballistic_probability = 1.0 - maneuver_probability
    return np.asarray([max(ballistic_probability, 1.0e-3), max(maneuver_probability, 1.0e-3)], dtype=float)


def to_stonesoup_path(track):
    try:
        from stonesoup.types.array import StateVector
        from stonesoup.types.groundtruth import GroundTruthPath, GroundTruthState
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("stonesoup is not installed. Install flyout[integration] to enable this export.") from exc

    path = GroundTruthPath()
    for index, timestamp_s in enumerate(track.time):
        x, y, z = track.ecef[index]
        vx, vy, vz = track.velocity_ecef[index]
        state_vector = StateVector([[x], [vx], [y], [vy], [z], [vz]])
        state_metadata = dict(track.metadata)
        state_metadata["phase"] = track.phase[index]
        path.append(
            GroundTruthState(
                state_vector=state_vector,
                timestamp=datetime.fromtimestamp(float(timestamp_s), tz=timezone.utc),
                metadata=state_metadata,
            )
        )
    return path


def simulate_radar_detections(
    truth_track,
    radar_position_ecef_m: np.ndarray | None = None,
    angle_noise_deg: float = 0.001,
    range_noise_m: float = 10.0,
    max_range_m: float = 1.0e7,
    detection_probability: float = 1.0,
    clutter_rate: float = 0.0,
    seed: int = 7,
) -> RadarSimulationResult:
    deps = _require_stonesoup()
    return _simulate_radar(
        truth_track=truth_track,
        deps=deps,
        radar_position_ecef_m=radar_position_ecef_m,
        angle_noise_deg=angle_noise_deg,
        range_noise_m=range_noise_m,
        max_range_m=max_range_m,
        detection_probability=detection_probability,
        clutter_rate=clutter_rate,
        seed=seed,
    )


def run_ballistic_ekf_pipeline(
    truth_track,
    radar_position_ecef_m: np.ndarray | None = None,
    angle_noise_deg: float = 0.001,
    range_noise_m: float = 10.0,
    max_range_m: float = 1.0e7,
    detection_probability: float = 1.0,
    clutter_rate: float = 0.0,
    process_noise_diff_coeff: float = 50.0,
    ospa_cutoff_m: float = 500.0,
    seed: int = 7,
) -> RadarTrackingResult:
    deps = _require_stonesoup()
    simulation = _simulate_radar(
        truth_track=truth_track,
        deps=deps,
        radar_position_ecef_m=radar_position_ecef_m,
        angle_noise_deg=angle_noise_deg,
        range_noise_m=range_noise_m,
        max_range_m=max_range_m,
        detection_probability=detection_probability,
        clutter_rate=clutter_rate,
        seed=seed,
    )

    dt_s = float(np.median(np.diff(truth_track.time))) if len(truth_track.time) > 1 else 1.0
    measurement_covariance = _radar_noise_covariance(angle_noise_deg, range_noise_m)
    updater_measurement_model = deps["CartesianToElevationBearingRange"](
        ndim_state=9,
        mapping=[0, 3, 6],
        noise_covar=deps["CovarianceMatrix"](measurement_covariance),
        translation_offset=simulation.radar.position,
        rotation_offset=simulation.radar.orientation,
    )
    transition_model = deps["CombinedLinearGaussianTransitionModel"](
        [deps["ConstantAcceleration"](process_noise_diff_coeff)] * 3
    )
    predictor = deps["ExtendedKalmanPredictor"](transition_model)
    updater = deps["ExtendedKalmanUpdater"](updater_measurement_model)
    estimate_track = deps["Track"]([_initial_ca_state(simulation.ground_truth_path, deps, dt_s)])

    for timestamp, detections in simulation.detections:
        if timestamp == simulation.ground_truth_path[0].timestamp or not detections:
            continue
        detection = next(iter(detections))
        detection.measurement_model = updater_measurement_model
        prediction = predictor.predict(estimate_track[-1], timestamp=timestamp)
        update = updater.update(deps["SingleHypothesis"](prediction, detection))
        estimate_track.append(update)

    metric_manager = deps["SimpleManager"](
        generators=[
            deps["OSPAMetric"](
                p=1,
                c=float(ospa_cutoff_m),
                measure=deps["Euclidean"](mapping=[0, 3, 6], mapping2=[0, 2, 4]),
            )
        ]
    )
    metric_manager.add_data(groundtruth_paths={simulation.ground_truth_path}, tracks={estimate_track})
    ospa_distances_m = _extract_ospa_distances(metric_manager.generate_metrics()["OSPA distances"])
    return RadarTrackingResult(
        ground_truth_path=simulation.ground_truth_path,
        radar=simulation.radar,
        detections=simulation.detections,
        estimated_track=estimate_track,
        ospa_distances_m=ospa_distances_m,
        mean_ospa_m=float(np.mean(ospa_distances_m)),
        max_ospa_m=float(np.max(ospa_distances_m)),
    )


def run_marv_imm_pipeline(
    truth_track,
    radar_position_ecef_m: np.ndarray | None = None,
    angle_noise_deg: float = 0.002,
    range_noise_m: float = 20.0,
    max_range_m: float = 1.0e7,
    detection_probability: float = 1.0,
    clutter_rate: float = 0.0,
    low_process_noise_diff_coeff: float = 5.0,
    high_process_noise_diff_coeff: float = 400.0,
    maneuver_threshold_m_s2: float = 170.0,
    maneuver_slope_m_s2: float = 50.0,
    seed: int = 11,
) -> IMMTrackingResult:
    deps = _require_stonesoup()
    simulation = _simulate_radar(
        truth_track=truth_track,
        deps=deps,
        radar_position_ecef_m=radar_position_ecef_m,
        angle_noise_deg=angle_noise_deg,
        range_noise_m=range_noise_m,
        max_range_m=max_range_m,
        detection_probability=detection_probability,
        clutter_rate=clutter_rate,
        seed=seed,
    )

    dt_s = float(np.median(np.diff(truth_track.time))) if len(truth_track.time) > 1 else 1.0
    position_measurement_model = deps["LinearGaussian"](
        ndim_state=9,
        mapping=[0, 3, 6],
        noise_covar=deps["CovarianceMatrix"](np.diag([75.0**2, 75.0**2, 75.0**2])),
    )
    model_transition_matrix = np.asarray([[0.997, 0.003], [0.03, 0.97]], dtype=float)
    initial_probabilities = np.asarray([0.99, 0.01], dtype=float)

    models = (
        deps["CombinedLinearGaussianTransitionModel"]([deps["ConstantAcceleration"](low_process_noise_diff_coeff)] * 3),
        deps["CombinedLinearGaussianTransitionModel"]([deps["ConstantAcceleration"](high_process_noise_diff_coeff)] * 3),
    )
    predictors = [deps["KalmanPredictor"](model) for model in models]
    updaters = [deps["KalmanUpdater"](position_measurement_model) for _ in models]

    model_states = [_initial_ca_state(simulation.ground_truth_path, deps, dt_s)] * 2
    combined_track = deps["Track"]([model_states[0]])
    model_probabilities = [initial_probabilities.copy()]
    phase_labels = [truth_track.phase[0]]
    pseudo_history: list[tuple[np.ndarray, datetime]] = []

    for index, (timestamp, detections) in enumerate(simulation.detections[1:], start=1):
        if not detections:
            continue

        radar_detection = next(iter(detections))
        pseudo_state = simulation.radar.measurement_model.inverse_function(radar_detection)
        pseudo_position = np.asarray([pseudo_state[0, 0], pseudo_state[2, 0], pseudo_state[4, 0]], dtype=float)
        pseudo_history.append((pseudo_position, timestamp))
        pseudo_detection = deps["Detection"](
            deps["StateVector"]([[pseudo_position[0]], [pseudo_position[1]], [pseudo_position[2]]]),
            timestamp=timestamp,
            measurement_model=position_measurement_model,
        )

        mixed_priors = model_transition_matrix.T @ model_probabilities[-1]
        mixed_states = []
        for model_index in range(2):
            weights = (model_transition_matrix[:, model_index] * model_probabilities[-1]) / max(mixed_priors[model_index], 1.0e-9)
            mixed_states.append(_mix_gaussian_states(model_states, weights, deps, timestamp))

        predicted_states = [predictor.predict(state, timestamp=timestamp) for predictor, state in zip(predictors, mixed_states)]
        updated_states = []
        for updater, predicted_state in zip(updaters, predicted_states):
            measurement_prediction = updater.predict_measurement(predicted_state)
            updated_states.append(
                updater.update(
                    deps["SingleHypothesis"](
                        predicted_state,
                        pseudo_detection,
                        measurement_prediction=measurement_prediction,
                    )
                )
            )

        cue = _acceleration_probability(
            history=pseudo_history,
            threshold_m_s2=maneuver_threshold_m_s2,
            slope_m_s2=maneuver_slope_m_s2,
        )
        posterior = mixed_priors * cue
        posterior /= np.sum(posterior)
        model_states = updated_states
        model_probabilities.append(posterior.copy())
        phase_labels.append(truth_track.phase[min(index, len(truth_track.phase) - 1)])
        combined_track.append(_mix_gaussian_states(updated_states, posterior, deps, timestamp))

    return IMMTrackingResult(
        ground_truth_path=simulation.ground_truth_path,
        radar=simulation.radar,
        detections=simulation.detections,
        estimated_track=combined_track,
        model_names=("ballistic", "maneuver"),
        model_probabilities=np.asarray(model_probabilities, dtype=float),
        phase_labels=tuple(phase_labels),
    )
