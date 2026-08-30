import pandas as pd

from shockdiff.signals.loader import load_alpha_model


def test_public_model_contract():
    model = load_alpha_model("shockdiff.signals.baseline:BaselineAlphaModel")
    frame = pd.DataFrame(
        {"signed_absorption_gap": [1, -2, 3], "shock_coherence": [2, -1, 0]}
    )
    assert model.fit(frame).predict(frame).tolist() == [1, 0, 0]
