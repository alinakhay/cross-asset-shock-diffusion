import pandas as pd

from shockdiff.signals.absorption_gap import absorption_gap, signed_propagation_gap


def test_absorption_gap_and_negative_shock_sign():
    idx = pd.date_range("2020-01-01", periods=2)
    expected = pd.DataFrame({"A": [0.03, -0.03]}, index=idx)
    observed = pd.DataFrame({"A": [0.01, -0.01]}, index=idx)
    gap = absorption_gap(expected, observed)
    assert gap.iloc[0, 0] > 0 and gap.iloc[1, 0] < 0
    signed = signed_propagation_gap(gap, expected)
    assert (signed.A > 0).all()
