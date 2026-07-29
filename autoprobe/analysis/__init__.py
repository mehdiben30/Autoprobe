"""Metrics and analysis over recorded runs. Reads results; never produces them."""

from autoprobe.analysis.metrics import (
    agreement,
    instance_pass_rate,
    niche_pass_rate,
    niche_report,
    pooled_run_pass_rate,
    summarise_family,
)

__all__ = [
    "agreement",
    "instance_pass_rate",
    "niche_pass_rate",
    "niche_report",
    "pooled_run_pass_rate",
    "summarise_family",
]
