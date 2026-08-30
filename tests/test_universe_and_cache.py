import json

import pandas as pd

from shockdiff.data.base import DownloadMetadata
from shockdiff.data.cache import ParquetCache
from shockdiff.data.universe import configured_universe


def test_cache_request_metadata_must_match(tmp_path):
    cache = ParquetCache(tmp_path)
    dates = pd.bdate_range("2024-01-01", periods=3)
    frame = pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
        index=dates,
    )
    metadata = DownloadMetadata.from_frame("AAA", frame, "2024-01-01", None, True)
    cache.put("AAA", frame, metadata)
    assert cache.matches_request("AAA", "2024-01-01", None, True)
    assert not cache.matches_request("AAA", "2020-01-01", None, True)
    assert not cache.matches_request("AAA", "2024-01-01", None, False)
    assert json.loads((tmp_path / "AAA.metadata.json").read_text())["adjustment_mode"] == "auto_adjust=True"


def test_equity_config_reads_enabled_csv(tmp_path):
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker,enabled\nAAA,true\nBBB,true\nCCC,true\nDDD,true\nZZZ,false\n")
    values = {
        "universe": {
            "mode": "equities",
            "csv": str(universe),
            "factor_tickers": ["SPY"],
        }
    }
    assets, factors = configured_universe(values)
    assert assets == ["AAA", "BBB", "CCC", "DDD"]
    assert factors == ["SPY"]
