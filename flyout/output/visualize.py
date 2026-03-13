"""Plotly visualization helpers."""

from __future__ import annotations

import numpy as np


PHASE_COLORS = {
    "boost": "#d62828",
    "coast": "#f77f00",
    "reentry": "#fcbf49",
    "glide": "#2a9d8f",
    "terminal": "#264653",
    "cruise": "#1d3557",
    "terminal_dive": "#457b9d",
}


def _phase_runs(phases):
    if not phases:
        return []
    runs = []
    start = 0
    current = phases[0]
    for index, phase in enumerate(phases[1:], start=1):
        if phase != current:
            runs.append((current, start, index))
            current = phase
            start = index - 1
    runs.append((current, start, len(phases)))
    return runs


def _exaggerated_positions(track, altitude_exaggeration):
    radii = np.linalg.norm(track.ecef, axis=1)
    scale = np.ones_like(radii)
    valid = radii > 0.0
    scale[valid] = 1.0 + altitude_exaggeration * np.maximum(track.alt[valid], 0.0) / radii[valid]
    return track.ecef * scale[:, None]


def plot_track(track, altitude_exaggeration: float = 0.0, color_by: str = "phase"):
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise ImportError("plotly is not installed. Install flyout[visualization] to enable plotting.") from exc

    positions = _exaggerated_positions(track, altitude_exaggeration)
    figure = go.Figure()

    if color_by == "phase":
        for phase, start, end in _phase_runs(track.phase):
            segment = slice(start, end)
            figure.add_trace(
                go.Scatter3d(
                    x=positions[segment, 0],
                    y=positions[segment, 1],
                    z=positions[segment, 2],
                    mode="lines",
                    line={"color": PHASE_COLORS.get(phase, "#6c757d"), "width": 6},
                    name=phase,
                    text=track.phase[start:end],
                    hovertemplate="phase=%{text}<extra></extra>",
                    showlegend=True,
                )
            )
    else:
        figure.add_trace(
            go.Scatter3d(
                x=positions[:, 0],
                y=positions[:, 1],
                z=positions[:, 2],
                mode="lines",
                line={"color": track.speed, "colorscale": "Turbo", "width": 6, "colorbar": {"title": "Speed (m/s)"}},
                name="truth-track",
                text=track.phase,
            )
        )

    figure.add_trace(
        go.Scatter3d(
            x=[positions[0, 0], positions[-1, 0]],
            y=[positions[0, 1], positions[-1, 1]],
            z=[positions[0, 2], positions[-1, 2]],
            mode="markers+text",
            marker={"size": 6, "color": ["#2b9348", "#6a040f"]},
            text=["origin", "target"],
            textposition="top center",
            name="markers",
        )
    )

    figure.update_layout(
        scene={
            "xaxis_title": "X (m)",
            "yaxis_title": "Y (m)",
            "zaxis_title": "Z (m)",
            "aspectmode": "data",
        },
        title="flyout truth-track",
        legend={"orientation": "h"},
    )
    return figure


def plot_ensemble(tracks, altitude_exaggeration: float = 0.0):
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise ImportError("plotly is not installed. Install flyout[visualization] to enable plotting.") from exc

    figure = go.Figure()
    for index, track in enumerate(tracks):
        positions = _exaggerated_positions(track, altitude_exaggeration)
        figure.add_trace(
            go.Scatter3d(
                x=positions[:, 0],
                y=positions[:, 1],
                z=positions[:, 2],
                mode="lines",
                line={"width": 3},
                opacity=0.45,
                name=f"track-{index}",
            )
        )
    figure.update_layout(
        scene={
            "xaxis_title": "X (m)",
            "yaxis_title": "Y (m)",
            "zaxis_title": "Z (m)",
            "aspectmode": "data",
        },
        title="flyout ensemble",
    )
    return figure
