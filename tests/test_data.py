import pytest

from tfmshift.data import (
    BINARY,
    CONTINUOUS,
    PREDICTORS,
    clean,
    load_raw,
)


def test_clean_row_count(raw):
    assert len(clean(raw)) == 4278


def test_clean_columns(raw):
    assert list(clean(raw).columns) == PREDICTORS + ["PHQTotal", "Sample", "row_id"]


def test_gad_recomputed_nan_when_item_missing(raw):
    c = clean(raw)
    r = raw.loc[c.row_id]
    items = [f"GAD7_{i}" for i in range(1, 8)]
    assert c.GADTotal.isna().sum() == r[items].isna().any(axis=1).sum()
    ok = r[items].notna().all(axis=1).to_numpy()
    assert (c.GADTotal[ok].to_numpy() == r.loc[ok, items].sum(axis=1).to_numpy()).all()


def test_studentyear_other_is_nan(raw):
    c = clean(raw)
    r = raw.loc[c.row_id]
    assert 5 not in set(c.Studentyear.dropna())
    assert set(c.Studentyear.dropna()) <= {1, 2, 3, 4}
    assert {1, 2, 3, 4} <= set(c.Studentyear.dropna())
    is5 = (r.Studentyear == 5).to_numpy()
    assert is5.any()
    assert c.Studentyear[is5].isna().all()
    keep = ~is5
    same = c.Studentyear[keep].to_numpy() == r.Studentyear[keep].to_numpy()
    both_nan = c.Studentyear[keep].isna().to_numpy() & r.Studentyear[keep].isna().to_numpy()
    assert (same | both_nan).all()


def test_bad_hash_raises(tmp_path):
    f = tmp_path / "x.sav"
    f.write_bytes(b"not an sav")
    with pytest.raises(ValueError, match="SHA-256"):
        load_raw(f, "0" * 64)


def test_no_item_columns_in_output(raw):
    cols = clean(raw).columns
    assert not any(c.startswith(("PHQ8_", "GAD7_", "PSS10_")) for c in cols)


def test_predictor_partition():
    assert len(PREDICTORS) == 17
    assert set(CONTINUOUS) | set(BINARY) == set(PREDICTORS)
    assert not set(CONTINUOUS) & set(BINARY)
    assert len(BINARY) == 12


def test_target_complete_and_phq_formula(raw):
    c = clean(raw)
    r = raw.loc[c.row_id]
    items = [f"PHQ8_{i}" for i in range(1, 9)]
    assert c.PHQTotal.notna().all()
    assert (c.PHQTotal.to_numpy() == r[items].sum(axis=1).to_numpy()).all()


def test_pss_reverse_items_match_sav(raw):
    # clean() uses 4 - x; prove it equals the .sav's own reverse-scored columns
    for i in (4, 5, 7, 8):
        mine = 4 - raw[f"PSS10_{i}"]
        theirs = raw[f"PSS10_{i}R"]
        assert (mine.fillna(-1) == theirs.fillna(-1)).all()


def test_pss_total_independent_recompute(raw):
    c = clean(raw)
    r = raw.loc[c.row_id]
    items = [
        "PSS10_1", "PSS10_2", "PSS10_3", "PSS10_4R", "PSS10_5R",
        "PSS10_6", "PSS10_7R", "PSS10_8R", "PSS10_9", "PSS10_10",
    ]
    miss = r[items].isna().any(axis=1).to_numpy()
    assert miss.any()
    assert c.PSSTotal.isna().to_numpy().tolist() == miss.tolist()
    expected = r.loc[~miss, items].sum(axis=1).to_numpy()
    assert (c.PSSTotal[~miss].to_numpy() == expected).all()
    # and against the .sav's own PSSTotal where no item is missing
    assert (c.PSSTotal[~miss].to_numpy() == r.loc[~miss, "PSSTotal"].to_numpy()).all()
