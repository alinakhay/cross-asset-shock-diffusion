import numpy as np

from shockdiff.features.returns import forward_open_returns


def test_decomposition_identity(panel):
    valid = panel.dropna(subset=["return_cc", "return_on", "return_id"])
    reconstructed = (1 + valid.return_on) * (1 + valid.return_id) - 1
    np.testing.assert_allclose(reconstructed, valid.return_cc)


def test_forward_open_alignment(panel):
    result = forward_open_returns(panel, 1)
    ticker = panel.xs("AAA", level="ticker")
    dates = ticker.index
    expected = ticker.open.iloc[2] / ticker.open.iloc[1] - 1
    assert np.isclose(result.loc[(dates[0], "AAA")], expected)
