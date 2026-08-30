from shockdiff.validation.purging import assert_disjoint, purge_overlapping_labels
from shockdiff.validation.splits import chronological_split, expanding_walk_forward


def test_chronological_split_and_purge(date_index):
    split = chronological_split(date_index, 0.6, 0.2, embargo=2)
    assert max(split.train) < min(split.validation) < min(split.test)
    assert_disjoint(split.train, split.validation)
    purged = purge_overlapping_labels(split.train, split.validation, 5)
    assert len(purged) < len(split.train)
    assert max(purged) < min(split.validation)


def test_walk_forward_keeps_full_validation_windows(date_index):
    folds = expanding_walk_forward(date_index, min_train=50, validation_size=20, step=20, embargo=3)
    assert folds
    assert all(len(validation) == 20 for _, validation in folds)
    assert all(max(train) < min(validation) for train, validation in folds)
