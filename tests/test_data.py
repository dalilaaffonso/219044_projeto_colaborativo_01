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


def test_studentyear_other_is_nan(raw):
    assert 5 not in set(clean(raw).Studentyear.dropna())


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
