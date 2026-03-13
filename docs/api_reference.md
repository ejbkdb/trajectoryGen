# API Reference

## `VehicleType`

- `VehicleType.BALLISTIC`
- `VehicleType.MARV`
- `VehicleType.HGV`
- `VehicleType.HCM`

## `TrajectoryConfig`

- `vehicle_type`: target vehicle model enum
- `origin`: `(lat_deg, lon_deg, alt_m)`
- `target`: `(lat_deg, lon_deg, alt_m)`
- `launch_time`: UTC ISO-8601 string
- `dt`: output time step in seconds
- `total_time_s`: optional override for total flight time
- `apogee_scale`: ballistic/MaRV shape factor
- `cruise_alt_m`: HCM cruise altitude
- `cruise_mach`: HCM cruise Mach number
- `maneuver_schedule`: optional `MaRVManeuverSchedule`
- `vehicle_params`: free-form numeric overrides
- `progress_callback`: optional callback for long-running generation

## `generate_trajectory(config)`

Returns a `TruthTrack` with geodetic, ECEF, velocity, speed, Mach, heading, and phase arrays.

## `generate_ensemble(config, n=100, seed=42)`

Returns a list of deterministic perturbed `TruthTrack` objects.
