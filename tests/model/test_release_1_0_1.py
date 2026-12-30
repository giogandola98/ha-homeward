"""1.0.1 fixes: the ETA of an approach without speed, the kinematic floor, GPS jitter.

All values are synthetic: a trained "office" person (back ~17:45 on weekdays).
"""

from __future__ import annotations

import math
from datetime import timedelta
from functools import cache

import pytest
from model_helpers import CONFIG, approach_fixes, local, next_weekday

from hrp_core import ModelInput, PersonModel, PositionFix, PresenceTransition
from hrp_core.evidence import (
    ASSUMED_SPEED_SPREAD_FRACTION,
    KINEMATIC_HABIT_WEIGHT,
    assumed_speed_kmh,
    compute_evidence,
    kinematic_floor,
)
from hrp_core.synthetic import DEFAULT_START, SCENARIOS

THRESHOLD = 0.6  # the default "returning" threshold
HISTORY_DAYS = 28
DAY = next_weekday(DEFAULT_START + timedelta(days=HISTORY_DAYS + 1), 2)
LEFT = 7 * 60 + 45


@cache
def _history():  # type: ignore[no-untyped-def]
    tl = SCENARIOS["office"](1)
    until = local(DEFAULT_START + timedelta(days=HISTORY_DAYS), 0)
    return [t for t in tl.transitions if t.ts < until]


def _model() -> PersonModel:
    model = PersonModel(CONFIG)
    model.load_history(_history(), replace=True)
    model.observe_transition(PresenceTransition(local(DAY, LEFT), False))
    return model


def _input(minute: float, fixes: list[PositionFix]) -> ModelInput:
    return ModelInput(now=local(DAY, minute), is_home=False, left_at=local(DAY, LEFT), fixes=fixes)


# ------------------------------------------------------- A: approach, no speed
def _first_fix_after_leaving(minute: float, distance_m: float) -> list[PositionFix]:
    """A phone silent at the workplace for hours, then one fix on the way home."""
    now = local(DAY, minute)
    return [
        PositionFix(now - timedelta(minutes=200), 9_000.0, 15.0),
        PositionFix(now - timedelta(minutes=1), distance_m, 15.0),
    ]


def test_assumed_speed_is_the_middle_of_the_class_band() -> None:
    assert assumed_speed_kmh("approach") == pytest.approx(27.5)
    assert assumed_speed_kmh("approach_slow") == pytest.approx(9.0)
    assert assumed_speed_kmh("approach_fast") == pytest.approx(40.0)
    assert assumed_speed_kmh("still") is None and assumed_speed_kmh(None) is None


def test_an_approach_without_speed_gets_a_kinematic_eta() -> None:
    model = _model()
    minute = 16 * 60 + 5
    now = local(DAY, minute)
    pred = model.predict(_input(minute, _first_fix_after_leaving(minute, 2_000.0)))
    assert pred.approach_class == "approach" and pred.approach_speed_kmh is None
    assert pred.reason["assumed_speed_kmh"] == pytest.approx(27.5)
    # 2 km at 27.5 km/h: ~4.4 min
    assert pred.eta_position is not None
    assert (pred.eta_position - now).total_seconds() / 60 == pytest.approx(2 / 27.5 * 60, abs=0.1)
    assert pred.reason["eta_source"] == "gps"
    assert pred.eta is not None and pred.eta_habit is not None
    eta_min = (pred.eta - now).total_seconds() / 60
    habit_min = (pred.eta_habit - now).total_seconds() / 60
    assert habit_min > 60  # the habits expect ~17:45
    assert eta_min < 15 and eta_min < habit_min / 4


def test_an_assumed_speed_widens_the_eta_spread_only() -> None:
    model = _model()
    minute = 16 * 60 + 5
    pred = model.predict(_input(minute, _first_fix_after_leaving(minute, 10_000.0)))
    eta = 10 / 27.5 * 60
    dist = pred.distribution
    # the kinematic normal around ~22 min has a ~45 % spread, not the measured 25 %
    spread = ASSUMED_SPEED_SPREAD_FRACTION * eta
    inside = dist.cdf(eta + spread) - dist.cdf(eta - spread)
    assert inside == pytest.approx(0.68 * dist.kinematic_mass, abs=0.08)
    # a measured speed is unchanged: no assumed speed in the reason
    measured = model.predict(_input(minute, approach_fixes(local(DAY, minute), 10_000.0, 30.0)))
    assert measured.reason["assumed_speed_kmh"] is None


# --------------------------------------------- B: low habit, steady approach
def test_a_steady_road_speed_approach_crosses_the_threshold_with_a_low_habit() -> None:
    model = _model()
    minute = 15 * 60 + 50
    pred = model.predict(_input(minute, approach_fixes(local(DAY, minute), 6_000.0, 30.0)))
    assert pred.evidence_key == "approach_near"
    assert pred.prior_probability is not None and pred.prior_probability < 0.2
    # the offset-logistic posterior alone stays below; the kinematic floor lifts it
    assert pred.reason["probability_bayes"] < THRESHOLD
    assert pred.reason["kinematic_floor"] is not None
    assert pred.probability >= THRESHOLD
    assert pred.reason["eta_source"] == "gps"


def test_the_floor_needs_road_speed_and_an_eta_within_the_horizon() -> None:
    b = math.log(8.0)
    h = CONFIG.horizon_minutes
    assert kinematic_floor(30.0, 12.0, h, 0.15, b) == pytest.approx(
        1 / (1 + math.exp(-(KINEMATIC_HABIT_WEIGHT * math.log(0.15 / 0.85) + b)))
    )
    assert kinematic_floor(10.0, 12.0, h, 0.15, b) is None  # walking pace / jitter
    assert kinematic_floor(30.0, h + 1, h, 0.15, b) is None  # not home within the horizon
    assert kinematic_floor(None, 12.0, h, 0.15, b) is None  # speed only assumed
    assert kinematic_floor(30.0, None, h, 0.15, b) is None
    # a low habit (0.15) with the default approach LR 8 reaches a demanding threshold, 0.68
    assert kinematic_floor(30.0, 12.0, h, 0.15, math.log(8.0)) >= 0.68
    # a habit that rules the hour out (0.05, LR ~12: a drive-by) stays under 0.6
    assert kinematic_floor(50.0, 1.0, h, 0.05, math.log(12.0)) < 0.6
    # a habit for the return is never discounted: the floor is the cell at even odds
    assert kinematic_floor(30.0, 12.0, h, 0.9, b) == pytest.approx(8.0 / 9.0)
    # a cell that learnt its approaches end in drive-bys gives a low floor
    assert kinematic_floor(30.0, 12.0, h, 0.15, math.log(0.5)) < 0.3


def _jitter(minute: float) -> list[PositionFix]:
    """A phone indoors ~3 km away: Wi-Fi fixes wandering, a slight drift toward home."""
    now = local(DAY, minute)
    wander = [250, 50, -200, 100, -250]  # a few km/h "toward home", from scatter alone
    return [
        PositionFix(now - timedelta(minutes=len(wander) - 1 - i), 3_100.0 + w, 60.0)
        for i, w in enumerate(wander)
    ]


def test_slow_gps_jitter_is_still_and_does_not_fire() -> None:
    fixes = _jitter(15 * 60 + 50)
    now = fixes[-1].ts
    ev = compute_evidence(fixes, now, CONFIG.regression_window_minutes, CONFIG.max_fix_accuracy_m)
    assert ev.speed_kmh is not None and 3 < ev.speed_kmh < 15  # would be approach_slow
    assert ev.approach_class == "still"
    pred = _model().predict(_input(15 * 60 + 50, fixes))
    assert pred.evidence_key == "still_near"
    assert pred.reason["kinematic_floor"] is None
    assert pred.probability < THRESHOLD


def test_a_clean_walk_home_is_still_an_approach() -> None:
    now = local(DAY, 15 * 60 + 50)
    ev = compute_evidence(approach_fixes(now, 1_500.0, 5.0), now, 10, 250)
    assert ev.approach_class == "approach_slow"
    pred = _model().predict(_input(15 * 60 + 50, approach_fixes(now, 1_500.0, 5.0)))
    assert pred.evidence_key == "approach_near"
    assert pred.reason["kinematic_floor"] is None  # walking pace: no floor


# ------------------------------------------------ C: the Undefined sentinel
def test_legacy_uses_the_device_registry_sentinel() -> None:
    pytest.importorskip("homeassistant")
    import inspect

    from homeassistant.helpers import device_registry as dr

    from custom_components.homeward import legacy

    default = (
        inspect.signature(dr.DeviceRegistry.async_update_device)
        .parameters["new_identifiers"]
        .default
    )
    assert legacy.UNDEFINED is default
