# flyout

`flyout` is a Python library for generating deterministic truth-track trajectories for ballistic, maneuvering reentry, and hypersonic threat vehicle classes.

This repository now contains a working MVP scaffold:

- A stable public API via `generate_trajectory()` and `generate_ensemble()`
- Core WGS84 frame transforms and geodesic helpers
- Atmosphere utilities and speed/Mach helpers
- Generic vehicle parameter models
- A fallback trajectory pipeline that produces plausible truth tracks without Tudat, Dymos, or JSBSim
- Optional exporters for Stone Soup and Plotly when those libraries are installed

## Local Setup

```bash
cd /home/ejbkdb/projects/trajectoryGen
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Quickstart

```python
from flyout import TrajectoryConfig, VehicleType, generate_trajectory

config = TrajectoryConfig(
    vehicle_type=VehicleType.BALLISTIC,
    origin=(37.5665, 126.9780, 0.0),
    target=(13.4443, 144.7937, 0.0),
    launch_time="2026-03-12T00:00:00Z",
    dt=2.0,
)

track = generate_trajectory(config)
print(track.phase[0], track.phase[-1], track.alt.max())
```

## Notes

- The current implementation emphasizes deterministic fallback behavior and modular interfaces.
- High-fidelity backends are exposed as wrappers and degrade gracefully when optional dependencies are not installed.
