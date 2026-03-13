# Architecture

The current MVP architecture is:

- `flyout.api` is the stable user-facing entry point.
- `flyout.core` owns WGS84 transforms, atmosphere helpers, and gravity utilities.
- `flyout.targeting.lambert` provides deterministic burnout estimates.
- `flyout.propagators` contains backend wrappers. Today they all degrade to the local deterministic fallback.
- `flyout.output.track` builds the canonical `TruthTrack`.
- `flyout.output.stonesoup` and `flyout.output.visualize` stay optional.

This structure preserves the phase and backend seams needed for later Tudat, JSBSim, and Dymos integration.
