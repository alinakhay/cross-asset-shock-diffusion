import numpy as np
import pandas as pd

from shockdiff.portfolio.simple import construct_weight_panel, simple_long_short


def test_portfolio_is_neutral_and_capped():
    scores = pd.Series(np.arange(20), index=[f"A{i}" for i in range(20)])
    w = simple_long_short(scores, max_position=0.15)
    assert abs(w.sum()) < 1e-10
    assert np.isclose(w.abs().sum(), 1)
    assert w.abs().max() <= 0.15 + 1e-10


def test_constant_scores_do_not_create_one_sided_book():
    scores = pd.Series(0.0, index=[f"A{i}" for i in range(8)])
    assert simple_long_short(scores, sizing="equal").eq(0).all()


def test_cap_redistributes_without_breaking_neutrality():
    scores = pd.Series([-100, -2, -1, 0, 1, 2, 3, 100], index=list("ABCDEFGH"))
    weights = simple_long_short(
        scores, long_quantile=0.5, short_quantile=0.5, max_position=0.2
    )
    assert abs(weights.sum()) < 1e-10
    assert weights.abs().max() <= 0.2 + 1e-10
    assert np.isclose(weights.abs().sum(), 1.0)


def test_periodic_rebalancing_holds_targets_between_updates():
    dates = pd.bdate_range("2024-01-01", periods=4)
    scores = pd.DataFrame(
        [np.arange(8), -np.arange(8), np.arange(8), -np.arange(8)],
        index=dates,
        columns=list("ABCDEFGH"),
    )
    daily = construct_weight_panel(scores, long_quantile=0.75, short_quantile=0.25)
    held = construct_weight_panel(
        scores, long_quantile=0.75, short_quantile=0.25, rebalance_every=2
    )
    pd.testing.assert_series_equal(held.iloc[1], daily.iloc[0], check_names=False)
    pd.testing.assert_series_equal(held.iloc[3], daily.iloc[2], check_names=False)
