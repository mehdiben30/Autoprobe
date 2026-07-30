"""Phase 19 tests: the report says what the ledgers say, and no more.

Two properties matter more than the formatting. A turn that produced nothing has
to survive into the report, because a strategy that spent ten turns failing is
the finding; and a failure our own scoring caused must never be presented as a
weakness in the model.
"""

import xml.etree.ElementTree as ET

import pytest

from autoprobe.analysis.figures import attribution_bar, discovery_curve, niche_occupancy
from autoprobe.analysis.report import (
    build_figures,
    compare,
    comparison_figures,
    render_markdown,
    validity_rate,
)


def summary_of(**overrides):
    base = {
        "experiment_id": "main-autoprobe-abc",
        "strategy": "acquisition",
        "subject_model": "gpt-5.4-mini",
        "scientist_model": "gpt-5.4-mini",
        "benchmark": "bfcl 2026.3.23",
        "live": True,
        "seed": 15,
        "families_accepted": 11,
        "families_rejected": 11,
        "generator_attempts": 45,
        "runs_total": 165,
        "runs_scorable": 165,
        "infrastructure_errors": 0,
        "spend_usd": 0.6541,
        "coverage": 1.0,
        "occupied_niches": ["abstention_no_tool"],
        "empty_niches": [],
        "niches": {
            "abstention_no_tool": {
                "families": 2,
                "niche_pass_rate": 0.9,
                "pooled_run_pass_rate": 0.88,
                "family_pass_rates": {"fam-a": 1.0, "fam-b": 0.8},
                "reproducible_failures": [],
            }
        },
        "exploration": {
            "turns": 22,
            "aimed_at": {"abstention_no_tool": 12, "selection_grounding": 10},
            "hit": {"abstention_no_tool": 11, "selection_grounding": 0},
            "wasted_turns": {"selection_grounding": 10},
            "curve": [0, 1, 1, 2],
            "cost_per_family": 0.0595,
        },
        "failures": {
            "failures": 38,
            "subject_failures": 0,
            "ambiguous_failures": 11,
            "measurement_artefact_rate": 27 / 38,
            "by_type": {"free_text_argument": 27, "answered_in_text_instead": 11},
            "by_attribution": {"measurement": 27, "ambiguous": 11},
            "examples": [
                {
                    "error_type": "free_text_argument",
                    "attributed_to": "measurement",
                    "instance_id": "i-1",
                    "detail": "email_draft.subject is unconstrained prose",
                    "argument": "subject",
                    "expected": "Appointment cancellation",
                    "actual": "Appointment Cancellation",
                }
            ],
        },
        "families": {},
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- #
# The markdown
# --------------------------------------------------------------------------- #


def test_a_niche_aimed_at_and_never_filled_is_reported():
    """Ten turns spent on one cell is the result, and it leaves no family behind."""
    text = render_markdown(summary_of())
    assert "selection_grounding" in text
    assert "10 turns, 0 families" in text
    assert "21 of 22 turns produced nothing" not in text  # only the wasted ones
    assert "10 of 22 turns produced nothing" in text


def test_one_turn_is_not_reported_as_one_turns():
    summary = summary_of(
        exploration={
            **summary_of()["exploration"],
            "wasted_turns": {"selection_grounding": 1},
        }
    )
    assert "1 turn," in render_markdown(summary)
    assert "1 turns" not in render_markdown(summary)


def test_the_report_separates_subject_failures_from_our_own():
    text = render_markdown(summary_of())
    assert "attributable to the subject: **0**" in text
    assert "attributable to our measurement: 71%" in text
    assert "not decidable from the record: 11" in text


def test_reproducible_failures_are_qualified_rather_than_asserted():
    """A family can fail every run because the oracle admits no correct answer."""
    text = render_markdown(summary_of())
    assert "before calling it a vulnerability" in text


def test_the_report_links_the_figures_it_writes():
    text = render_markdown(summary_of())
    for name in ("discovery_curve", "attribution"):
        assert f"figures/{name}.svg" in text


def test_an_experiment_with_no_turns_omits_the_exploration_section():
    """A run that never started should not print an empty table."""
    summary = summary_of(exploration={"turns": 0, "aimed_at": {}, "hit": {}, "curve": []})
    assert "## Exploration" not in render_markdown(summary)


def test_no_failures_is_stated_rather_than_left_blank():
    summary = summary_of(failures={"failures": 0})
    assert "No failing runs." in render_markdown(summary)


def test_validity_rate_is_accepted_over_proposed():
    assert validity_rate(summary_of()) == pytest.approx(0.5)
    assert validity_rate(summary_of(families_accepted=0, families_rejected=0)) is None


# --------------------------------------------------------------------------- #
# The comparison
# --------------------------------------------------------------------------- #


def test_the_comparison_reports_wasted_turns_per_strategy():
    text = compare([summary_of(), summary_of(strategy="random")])
    assert "## What each strategy wasted" in text
    assert "`selection_grounding` (10 turns)" in text


def test_the_comparison_says_coverage_is_the_metric_not_family_count():
    text = compare([summary_of()])
    assert "Coverage, not the family count" in text


def test_the_comparison_carries_the_attribution_split():
    text = compare([summary_of()])
    assert "| `acquisition` | 38 | 0 | 27 | 11 |" in text
    assert "Only the subject column counts as a discovered weakness." in text


def test_the_comparison_states_that_one_run_has_no_error_bar():
    text = compare([summary_of()])
    assert "Nothing here has an error bar" in text
    assert "will not reproduce these families" in text


# --------------------------------------------------------------------------- #
# The figures
# --------------------------------------------------------------------------- #


def parse(svg):
    return ET.fromstring(svg)


def test_every_figure_is_well_formed_svg():
    for svg in build_figures(summary_of()).values():
        assert parse(svg).tag.endswith("svg")


def test_the_comparison_curve_draws_one_line_per_strategy():
    svg = comparison_figures([summary_of(), summary_of(strategy="random")])["discovery_curve"]
    polylines = [node for node in parse(svg).iter() if node.tag.endswith("polyline")]
    assert len(polylines) == 2


def test_an_empty_niche_is_drawn_rather_than_dropped():
    """A capability map is a claim about what was not reached, too."""
    svg = niche_occupancy({"filled": 3, "empty": 0}, {"filled": 1.0, "empty": None})
    assert "empty" in svg
    dashed = [node for node in parse(svg).iter() if node.get("stroke-dasharray")]
    assert dashed, "the empty cell should be drawn as an outline"


def test_the_attribution_bar_survives_having_no_failures():
    svg = attribution_bar({})
    assert "no failures" in svg
    assert parse(svg).tag.endswith("svg")


def test_a_curve_with_no_turns_still_renders():
    assert parse(discovery_curve({"random": []})).tag.endswith("svg")


def test_figures_are_deterministic():
    """A figure is evidence: the same input must give the same bytes."""
    assert build_figures(summary_of()) == build_figures(summary_of())


def test_labels_are_escaped_so_a_niche_name_cannot_break_the_svg():
    svg = niche_occupancy({"a<b>&c": 1}, {"a<b>&c": 0.5})
    assert "<b>" not in svg
    assert parse(svg).tag.endswith("svg")
