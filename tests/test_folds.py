from collections import Counter

import numpy as np

from tfmshift.folds import load_folds, make_folds, save_folds


def test_counts(f):
    assert Counter(x.scheme for x in f) == {"S1": 25, "S2": 6, "S3": 5}


def test_ids_unique_and_formatted(f):
    ids = [x.id for x in f]
    assert len(set(ids)) == len(ids)
    assert "S1-r0-k0" in ids and "S1-r4-k4" in ids and "S2-p1" in ids and "S3-p6" in ids


def test_s1_each_rep_partitions_rows(f, df):
    for rep in range(5):
        tests = np.concatenate([x.test for x in f if x.scheme == "S1" and x.rep == rep])
        assert len(tests) == len(df)
        assert sorted(tests.tolist()) == list(range(len(df)))


def test_s1_stratified_by_period(f, df):
    for x in f:
        if x.scheme == "S1":
            assert set(df.Sample.iloc[x.test]) == set(df.Sample.unique())


def test_s2_test_is_one_period(f, df):
    for x in f:
        if x.scheme == "S2":
            assert set(df.Sample.iloc[x.test]) == {x.test_period}
            assert x.test_period not in set(df.Sample.iloc[x.train])
            assert len(x.train) + len(x.test) == len(df)


def test_s3_trains_only_period1(f, df):
    s3 = [x for x in f if x.scheme == "S3"]
    assert sorted(x.test_period for x in s3) == [2, 3, 4, 5, 6]
    assert all(set(df.Sample.iloc[x.train]) == {1} for x in s3)
    assert all(set(df.Sample.iloc[x.test]) == {x.test_period} for x in s3)


def test_no_overlap(f):
    assert all(not set(x.train) & set(x.test) for x in f)


def test_deterministic(f, df):
    g = make_folds(df)
    assert all(
        a.id == b.id and np.array_equal(a.train, b.train) and np.array_equal(a.test, b.test)
        for a, b in zip(f, g)
    )


def test_roundtrip_hash_stable(f, tmp_path):
    p = tmp_path / "folds.json"
    h = save_folds(f, p)
    g, h2 = load_folds(p)
    assert h == h2
    assert save_folds(g, tmp_path / "again.json") == h
    assert all(np.array_equal(a.test, b.test) and a.rep == b.rep for a, b in zip(f, g))


def test_committed_folds_match_make_folds(f):
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "results" / "folds.json"
    g, _ = load_folds(p)
    assert [x.id for x in g] == [x.id for x in f]
    for a, b in zip(g, f):
        assert (a.scheme, a.rep, a.test_period) == (b.scheme, b.rep, b.test_period)
        assert np.array_equal(a.train, b.train) and np.array_equal(a.test, b.test)
