"""Tests for PNG retention chart rendering (src/server/chart.py)."""

import io

from PIL import Image

from src.server import chart


def _sample_result(*, drops=None, peak_y=100.0, with_band=True) -> dict:
    grid = list(range(100))
    draft = [round(peak_y * (1.0 - 0.55 * (g / 100.0)), 1) for g in grid]
    typical = [round(100.0 * (1.0 - 0.45 * (g / 100.0)), 1) for g in grid]
    curve = {"pct_of_runtime": grid, "viewers_per_100": draft}
    if with_band:
        curve["lower"] = [max(v - 8.0, 0.0) for v in draft]
        curve["upper"] = [v + 8.0 for v in draft]
    return {
        "duration_s": 18.0,
        "curve": curve,
        "reference": {"viewers_per_100": typical},
        "segments": {
            "early": {"verdict": "above"},
            "mid": {"verdict": "typical"},
            "late": {"verdict": "below"},
        },
        "drop_moments": drops if drops is not None else [
            {"t_s": 2.0, "rank": 2, "reason": "Slow opening"},
            {"t_s": 13.5, "rank": 1, "reason": "Payoff ends early"},
        ],
    }


def test_format_ts():
    assert chart.format_ts(0) == "0:00"
    assert chart.format_ts(9.0) == "0:09"
    assert chart.format_ts(13.5) == "0:13.5"
    assert chart.format_ts(59.99) == "1:00"
    assert chart.format_ts(65.4) == "1:05.4"
    assert chart.format_ts(-3.0) == "0:00"


def test_render_retention_png_produces_valid_image():
    raw = chart.render_retention_png(_sample_result())
    assert isinstance(raw, bytes) and raw.startswith(b"\x89PNG")
    img = Image.open(io.BytesIO(raw))
    assert img.size == (chart.WIDTH, chart.HEIGHT) and img.mode == "RGB"


def test_render_retention_png_handles_rewatches_staggered_drops_and_no_band():
    # Peaks > 100 (rewatches), two close drop moments, no lower/upper band
    raw = chart.render_retention_png(
        _sample_result(
            drops=[{"t_s": 8.0, "rank": 1}, {"t_s": 8.4, "rank": 2}],
            peak_y=124.0,
            with_band=False,
        )
    )
    assert isinstance(raw, bytes) and raw.startswith(b"\x89PNG")
    assert Image.open(io.BytesIO(raw)).size == (chart.WIDTH, chart.HEIGHT)


def test_render_retention_png_returns_none_for_invalid_inputs():
    for bad in (
        None,
        {},
        {"duration_s": 0, "curve": {"pct_of_runtime": [0, 50], "viewers_per_100": [100, 60]},
         "reference": {"viewers_per_100": [100, 60]}},
        {"duration_s": 10.0, "curve": {"pct_of_runtime": [0], "viewers_per_100": [100]},
         "reference": {"viewers_per_100": [100]}},
        {"duration_s": 10.0, "curve": {"pct_of_runtime": [0, 50], "viewers_per_100": [100, float("nan")]},
         "reference": {"viewers_per_100": [100, 60]}},
        {"duration_s": 10.0, "curve": {"pct_of_runtime": [0, 50], "viewers_per_100": [100, 60]},
         "reference": {"viewers_per_100": [100]}},
    ):
        assert chart.render_retention_png(bad) is None
