from shockdiff.data.validation import validate_ohlcv


def test_validation_catches_malformed_ohlcv(market_data):
    frame = market_data["AAA"].copy()
    frame.iloc[3, frame.columns.get_loc("high")] = frame.iloc[3].low - 1
    frame.iloc[4, frame.columns.get_loc("volume")] = -1
    codes = {x.code for x in validate_ohlcv("AAA", frame)}
    assert {"high_below_low", "negative_volume"}.issubset(codes)


def test_validation_flags_corporate_action(market_data):
    frame = market_data["AAA"].copy()
    frame.loc[frame.index[50] :, ["open", "high", "low", "close"]] *= 0.1
    assert "corporate_action_jump" in {x.code for x in validate_ohlcv("AAA", frame)}
