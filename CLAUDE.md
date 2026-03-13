# CLAUDE.md — Missile Trajectory Truth-Track Library

## Project Overview

Build a Python library (`flyout`) that generates physically realistic 3D truth-track trajectories for three classes of threat vehicles — **ballistic missiles (ICBM-class)**, **Maneuvering Reentry Vehicles (MaRVs)**, and **Hypersonic Glide/Cruise Vehicles (HGV/HCM)** — given a geographic start and end position (lat/lon/alt). The output is time-series state vectors (position, velocity, attitude) in geodetic and ECEF frames, suitable for ingestion into tracking algorithm test harnesses (e.g., Stone Soup).

This library is for **truth-track generation only**: it produces the "ground truth" trajectory that a sensor or tracker is trying to estimate. It does not implement guidance laws, seekers, or terminal targeting logic.

---

## Repository Layout

```
flyout/
├── .venv/                      ← local virtual environment for this repo
├── CLAUDE.md                  ← this file
├── tasks.json                 ← task breakdown
├── pyproject.toml
├── README.md
├── flyout/
│   ├── __init__.py
│   ├── core/
│   │   ├── frames.py          ← ECEF/ECI/geodetic coordinate transforms
│   │   ├── atmosphere.py      ← NRLMSISE-00 + US Standard 1976 wrappers
│   │   ├── gravity.py         ← EGM96 harmonics interface
│   │   └── constants.py       ← WGS84, physical constants
│   ├── vehicles/
│   │   ├── base.py            ← VehicleConfig dataclass (mass, Isp, aero tables)
│   │   ├── ballistic.py       ← ICBM-class vehicle templates
│   │   ├── marv.py            ← MaRV vehicle + maneuver schedule
│   │   └── hypersonic.py      ← HGV/HCM vehicle templates
│   ├── propagators/
│   │   ├── tudat_propagator.py  ← boost + midcourse via tudatpy
│   │   ├── jsbsim_propagator.py ← 6-DOF reentry/cruise via JSBSim
│   │   └── dymos_propagator.py  ← HGV optimization via Dymos
│   ├── phases/
│   │   ├── boost.py           ← gravity-turn boost phase
│   │   ├── midcourse.py       ← exo-atmospheric coast
│   │   ├── reentry.py         ← atmospheric entry + terminal
│   │   └── glide.py           ← skip-glide HGV phase
│   ├── targeting/
│   │   └── lambert.py         ← Lambert solver for boost burnout conditions
│   ├── output/
│   │   ├── track.py           ← TruthTrack dataclass, numpy time series
│   │   ├── stonesoup.py       ← Stone Soup GroundTruthPath exporter
│   │   └── visualize.py       ← Plotly 3D globe visualization
│   └── api.py                 ← Top-level generate_trajectory() entry point
├── vehicles/
│   └── jsbsim/
│       ├── marv_generic/      ← JSBSim XML airframe for MaRV
│       └── hcm_generic/       ← JSBSim XML airframe for HCM
├── tests/
│   ├── test_frames.py
│   ├── test_atmosphere.py
│   ├── test_ballistic.py
│   ├── test_marv.py
│   └── test_hypersonic.py
└── examples/
    ├── ballistic_example.py
    ├── marv_example.py
    └── hgv_example.py
```

---

## Primary API Contract

The top-level interface must remain stable throughout development. All tasks build toward this:

```python
from flyout import generate_trajectory, VehicleType, TrajectoryConfig

config = TrajectoryConfig(
    vehicle_type=VehicleType.BALLISTIC,      # or MARV, HGV, HCM
    origin=(28.5, 51.4, 0.0),               # (lat_deg, lon_deg, alt_m)
    target=(35.7, 139.7, 0.0),              # (lat_deg, lon_deg, alt_m)
    launch_time="2024-01-01T00:00:00Z",     # UTC ISO-8601
    dt=1.0,                                  # output time step (seconds)
)

track = generate_trajectory(config)

# Output: TruthTrack object
track.time          # np.ndarray shape (N,)         seconds since epoch
track.lat           # np.ndarray shape (N,)         degrees
track.lon           # np.ndarray shape (N,)         degrees
track.alt           # np.ndarray shape (N,)         meters
track.ecef          # np.ndarray shape (N, 3)       meters ECEF XYZ
track.velocity_ecef # np.ndarray shape (N, 3)       m/s
track.speed         # np.ndarray shape (N,)         m/s total
track.mach          # np.ndarray shape (N,)
track.heading       # np.ndarray shape (N,)         degrees
track.phase         # list[str] length N            "boost","coast","reentry"
```

---

## Backend Selection by Vehicle Type

### BALLISTIC (`VehicleType.BALLISTIC`)
Multi-stage ICBM-class missile. Three flight phases:

| Phase | Tool | Physics |
|-------|------|---------|
| Boost | Tudat (custom thrust acceleration) | Gravity-turn, propellant burnoff, J2+ gravity, NRLMSISE-00 |
| Midcourse | Tudat (Runge-Kutta 4/5 or Cowell) | EGM96 harmonics, vacuum drag negligible, rotating Earth |
| Terminal | Tudat (or JSBSim handoff at 100 km) | Ballistic drag, Coriolis, ISA atmosphere |

**Key algorithm**: Use PyKEP's Lambert solver (or a custom Lambert implementation) to compute the required burnout velocity vector from launch site to target given total ΔV budget. Feed that as initial condition to the Tudat propagator.

### MARV (`VehicleType.MARV`)
Maneuvering Reentry Vehicle. Boost + midcourse handled identically to BALLISTIC. At ~100 km altitude, hand off state to JSBSim for 6-DOF atmospheric reentry:

| Phase | Tool | Physics |
|-------|------|---------|
| Boost + coast | Tudat | As above |
| Atmospheric entry → terminal | JSBSim (6-DOF) | Full aero coefficients (Mach/AoA tables), bank maneuvers, WGS84 rotating Earth |

JSBSim vehicle config lives in `vehicles/jsbsim/marv_generic/`. Maneuver schedule (bank turns, pull-ups, S-turns) is programmable via the `MaRVManeuverSchedule` dataclass.

### HGV (`VehicleType.HGV`)
Hypersonic Glide Vehicle. Boost to insertion altitude, then Dymos-optimized skip-glide with heating/load constraints:

| Phase | Tool | Physics |
|-------|------|---------|
| Boost | Tudat | As above |
| Glide optimization | Dymos + OpenMDAO | Radau pseudospectral, bank angle control, pyatmos NRLMSISE-00, WGS84, stagnation heating |
| Forward simulation | SimuPy Flight (fallback: Dymos propagation) | 6-DOF verification of optimized control schedule |

### HCM (`VehicleType.HCM`)
Hypersonic Cruise Missile. Constant-altitude cruise ~20–30 km, continuous thrust, optimized for constant Mach profile. Uses Dymos with thrust as a state and altitude as a constraint band.

---

## Key Design Principles

1. **Modular phases**: Each flight phase is independently testable. The propagator for each phase can be swapped without affecting others.
2. **No guidance logic**: The library computes trajectories, not guidance. Lambert-derived burnout conditions and Dymos-optimized glide controls are *kinematic inputs*, not real-time seeker outputs.
3. **Geodetic I/O everywhere**: All user-facing inputs and outputs use (lat, lon, alt). Internal propagation may use ECEF/ECI but must be transparently converted at phase boundaries.
4. **Reproducibility**: Every trajectory is fully determined by its `TrajectoryConfig`. Same config → same track. Random seeds for noise/perturbation are explicit parameters.
5. **Stone Soup compatibility**: `track.to_stonesoup()` must return a valid `GroundTruthPath` with the correct state vector ordering for Stone Soup's `CartesianState`.
6. **Graceful degradation**: If Tudat is not installed (conda-only), fall back to scipy `solve_ivp` with J2 gravity. If Dymos is not installed, fall back to energy-optimal constant bank angle approximation.

---

## Environment and Dependencies

```toml
[project]
name = "flyout"
python = ">=3.10"

[project.dependencies]
numpy = ">=1.24"
scipy = ">=1.11"
astropy = ">=5.3"
pyatmos = ">=0.2"
jsbsim = ">=1.2.4"       # pip-installable, always required
stonesoup = ">=1.4"
plotly = ">=5.0"
pykep = ">=2.6"           # Lambert solver

[project.optional-dependencies]
highfidelity = [
    # tudatpy: conda install -c tudat-team tudatpy
    # openmdao: pip install openmdao
    # dymos: pip install dymos
    # nrlmsise00: pip install nrlmsise00
]
```

Install notes:
- `tudatpy` requires conda: `conda install -c tudat-team tudatpy`
- `jsbsim` pip wheels include all JSBSim data files — no separate data download needed
- `dymos` requires `openmdao`: `pip install openmdao dymos`
- IPOPT for Dymos: `conda install -c conda-forge cyipopt` (or use SLSQP fallback)

### Local Development Environment

Use a repository-local virtual environment and keep all development work inside this folder:

```bash
cd /home/ejbkdb/projects/trajectoryGen
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -e .[dev]
```

The current local interpreter available in this workspace is Python 3.9, so the initial scaffold should remain compatible with Python 3.9+ unless the interpreter is upgraded.

---

## Testing Standards

- All propagators must be validated against published reference trajectories
- Ballistic: reproduce David Wright (1992) Scud-B range tables within ±5% for matched inputs
- Reentry: Tudat shuttle example must match published NESC reentry test case 4.1
- JSBSim MaRV: terminal position error < 10 km for 5,000 km range (truth-track accuracy, not CEP)
- HGV: Dymos glide must reproduce range within ±3% of CAV-H reference from published AIAA papers
- All tests use `pytest` with fixtures that mock expensive propagations for CI speed

---

## Stone Soup Integration Notes

Stone Soup expects truth tracks as `GroundTruthPath` objects with `GroundTruthState` at each time step. The state vector for a 3D Cartesian tracker is `[x, vx, y, vy, z, vz]` in ECI or ECEF meters/m·s⁻¹. The `stonesoup.py` exporter handles this conversion and sets the correct `StateVector` and `timestamp`.

For IMM (Interacting Multiple Model) tracker testing, expose `track.phase` so test harnesses can label the true model at each timestep.

---

## Out of Scope

- Real-time guidance or seeker logic
- Terminal homing or CEP prediction
- Warhead or payload modeling
- Classified aerodynamic databases (user supplies their own)
- Debris / fragmentation tracks
- Anti-ballistic missile intercept modeling
