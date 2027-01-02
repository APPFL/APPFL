"""Check the async timeline with different validation metrics."""

import math
import runpy
from pathlib import Path

import pytest

timeline = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples" / "vsim" / "plot_timeline.py")
)


@pytest.fixture
def plot(monkeypatch):
    plt = timeline["plt"]
    monkeypatch.setattr(plt, "tight_layout", lambda: None)
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: None)

    def draw(scores):
        uploads = [{"vt": i, "client": "A"} for i in range(len(scores))]
        evals = [{"vt": i, "acc": score} for i, score in enumerate(scores)]
        timeline["plot_timeline"]([], uploads, evals, "timeline.png")
        return plt.gcf().axes

    yield draw
    plt.close()


@pytest.mark.parametrize(
    "scores",
    [
        [float("nan"), 0.75],
        [0.25, float("inf")],
        [-2.0, 0.5],
        [-3.0, -1.0],
        [0.0, 0.0],
        [50.0, 90.0],
    ],
)
def test_timeline_shows_finite_scores(plot, scores):
    _, curve = plot(scores)
    assert not curve.texts
    low, high = curve.get_ylim()
    assert low < high
    assert low <= 0 <= high
    for score in scores:
        if math.isfinite(score):
            assert low <= score <= high


def test_timeline_all_scores_undefined(plot):
    _, curve = plot([float("nan"), float("nan")])
    assert "no finite" in curve.texts[0].get_text()


def test_timeline_uses_recorded_units(plot):
    events, curve = plot([0.75, 0.25])
    assert list(curve.lines[0].get_ydata()) == [0.75, 0.25]
    assert curve.get_ylabel() == "Global validation metric"
    assert "Upload" in [label.get_text() for label in events.get_legend().get_texts()]
