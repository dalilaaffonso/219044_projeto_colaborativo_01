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


# --- MEDIUM-1 (revisão 2026-12-03): folds.json precisa casar com o DataFrame limpo ---

def _tiny_df():
    import pandas as pd
    return pd.DataFrame({"Sample": [1, 1, 2, 2, 3, 3]})


def test_check_folds_match_accepts_consistent_folds():
    from tfmshift.folds import _fold, check_folds_match
    df = _tiny_df()
    folds = [_fold("S2-p2", "S2", [0, 1, 4, 5], [2, 3], None, 2)]
    check_folds_match(folds, df)  # não levanta


def test_check_folds_match_rejects_index_out_of_range():
    import pytest
    from tfmshift.folds import _fold, check_folds_match
    folds = [_fold("S1-r0-k0", "S1", [0, 1, 2], [3, 6], 0, None)]
    with pytest.raises(ValueError, match="out of range"):
        check_folds_match(folds, _tiny_df())


def test_check_folds_match_rejects_s2_period_mismatch():
    import pytest
    from tfmshift.folds import _fold, check_folds_match
    # índices deslocados (ex.: clean() mudou): o teste do S2-p2 cai em linhas do período 1
    folds = [_fold("S2-p2", "S2", [2, 3, 4, 5], [0, 1], None, 2)]
    with pytest.raises(ValueError, match="S2-p2"):
        check_folds_match(folds, _tiny_df())


def test_check_folds_match_on_saved_folds(df):
    """O folds.json versionado casa com o clean() atual."""
    from pathlib import Path
    from tfmshift.folds import check_folds_match, load_folds
    folds, _ = load_folds(Path(__file__).resolve().parents[1] / "results" / "folds.json")
    check_folds_match(folds, df)


# --- S4: janela crescente ---

def test_forward_counts_and_ids(df):
    from tfmshift.folds import make_forward_folds

    g = make_forward_folds(df)
    assert [x.id for x in g] == [f"S4-p{p}" for p in range(2, 7)]
    assert all(x.scheme == "S4" and x.rep is None for x in g)


def test_forward_train_is_past(df):
    from tfmshift.folds import make_forward_folds

    for x in make_forward_folds(df):
        p = x.test_period
        assert set(df.Sample.iloc[x.train]) == set(range(1, p))
        assert set(df.Sample.iloc[x.test]) == {p}


def test_forward_does_not_change_main_folds(f):
    assert len(f) == 36 and not any(x.scheme == "S4" for x in f)


def test_check_folds_match_accepts_forward_and_rejects_future_in_train(df):
    import pytest

    from tfmshift.folds import Fold, check_folds_match, make_forward_folds

    g = make_forward_folds(df)
    check_folds_match(g, df)
    per = df.Sample.to_numpy()
    idx = np.arange(len(df))
    bad = Fold("S4-p3", "S4", idx[per != 3], idx[per == 3], None, 3)  # period 4..6 in train
    with pytest.raises(ValueError):
        check_folds_match([bad], df)


# --- C4 (revisão 2026-12-07): check_folds_match valida também S1 e S3 ---

def _s1_s3_df():
    import pandas as pd
    return pd.DataFrame({"Sample": [1, 1, 2, 2, 3, 3]})


def test_check_folds_match_accepts_consistent_s1_s3():
    from tfmshift.folds import _fold, check_folds_match
    df = _s1_s3_df()
    folds = [
        _fold("S1-r0-k0", "S1", [2, 3, 4, 5], [0, 1], 0, None),
        _fold("S1-r0-k1", "S1", [0, 1, 4, 5], [2, 3], 0, None),
        _fold("S1-r0-k2", "S1", [0, 1, 2, 3], [4, 5], 0, None),
        _fold("S3-p2", "S3", [0, 1], [2, 3], None, 2),
        _fold("S3-p3", "S3", [0, 1], [4, 5], None, 3),
    ]
    check_folds_match(folds, df)


def test_check_folds_match_rejects_s1_overlap_train_test():
    import pytest
    from tfmshift.folds import _fold, check_folds_match
    folds = [_fold("S1-r0-k0", "S1", [0, 1, 2], [2, 3, 4, 5], 0, None)]
    with pytest.raises(ValueError, match="S1-r0-k0"):
        check_folds_match(folds, _s1_s3_df())


def test_check_folds_match_rejects_s1_repetition_not_covering_all_rows():
    import pytest
    from tfmshift.folds import _fold, check_folds_match
    folds = [
        _fold("S1-r0-k0", "S1", [2, 3, 4, 5], [0, 1], 0, None),
        _fold("S1-r0-k1", "S1", [0, 1, 4, 5], [2, 3], 0, None),  # linhas 4-5 nunca testadas
    ]
    with pytest.raises(ValueError, match="rep 0"):
        check_folds_match(folds, _s1_s3_df())


def test_check_folds_match_rejects_s1_row_tested_twice():
    import pytest
    from tfmshift.folds import _fold, check_folds_match
    folds = [
        _fold("S1-r0-k0", "S1", [2, 3, 4, 5], [0, 1], 0, None),
        _fold("S1-r0-k1", "S1", [0, 1, 4, 5], [2, 3], 0, None),
        _fold("S1-r0-k2", "S1", [1, 2, 3], [4, 5, 0], 0, None),
    ]
    with pytest.raises(ValueError, match="rep 0"):
        check_folds_match(folds, _s1_s3_df())


def test_check_folds_match_rejects_s3_train_not_period_one():
    import pytest
    from tfmshift.folds import _fold, check_folds_match
    folds = [_fold("S3-p3", "S3", [0, 1, 2, 3], [4, 5], None, 3)]
    with pytest.raises(ValueError, match="S3-p3"):
        check_folds_match(folds, _s1_s3_df())


def test_check_folds_match_rejects_s3_test_wrong_period():
    import pytest
    from tfmshift.folds import _fold, check_folds_match
    folds = [_fold("S3-p3", "S3", [0, 1], [2, 3], None, 3)]
    with pytest.raises(ValueError, match="S3-p3"):
        check_folds_match(folds, _s1_s3_df())
