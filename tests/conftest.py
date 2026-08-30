import pandas as pd
import pytest

from shockdiff.data.synthetic import make_synthetic_market
from shockdiff.data.validation import align_panel
from shockdiff.features.returns import decompose_returns


@pytest.fixture
def market_data():
    return make_synthetic_market(["SPY", "AAA", "BBB", "CCC", "DDD"], periods=180, seed=7)


@pytest.fixture
def panel(market_data):
    return decompose_returns(align_panel(market_data))


@pytest.fixture
def date_index():
    return pd.bdate_range("2020-01-01", periods=120)
