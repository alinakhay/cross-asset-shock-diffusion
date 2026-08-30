from shockdiff.data.synthetic import make_synthetic_market


def test_synthetic_fixture_is_reproducible():
    a = make_synthetic_market(["A"], 50, 3)["A"]
    b = make_synthetic_market(["A"], 50, 3)["A"]
    assert a.equals(b)
