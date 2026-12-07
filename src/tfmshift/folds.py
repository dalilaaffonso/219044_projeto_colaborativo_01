"""Deterministic outer folds: S1 (stratified random), S2 (leave-one-period-out), S3 (forward from period 1),
S4 (expanding window, exploratory)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from tfmshift.data import GROUP

S1_SEEDS = (0, 1, 2, 3, 4)
N_SPLITS = 5


@dataclass(frozen=True)
class Fold:
    id: str
    scheme: Literal["S1", "S2", "S3", "S4"]
    train: np.ndarray
    test: np.ndarray
    rep: int | None
    test_period: int | None


def _fold(id_, scheme, train, test, rep=None, test_period=None) -> Fold:
    return Fold(
        id_,
        scheme,
        np.sort(np.asarray(train, dtype=np.int64)),
        np.sort(np.asarray(test, dtype=np.int64)),
        rep,
        test_period,
    )


def make_folds(df: pd.DataFrame) -> list[Fold]:
    """Positional (0..n-1) folds over the cleaned DataFrame."""
    period = df[GROUP].to_numpy().astype(int)
    idx = np.arange(len(df))
    periods = sorted(set(period.tolist()))
    folds: list[Fold] = []
    for s in S1_SEEDS:
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=s)
        for k, (tr, te) in enumerate(skf.split(idx, period)):
            folds.append(_fold(f"S1-r{s}-k{k}", "S1", tr, te, rep=s))
    for p in periods:
        folds.append(
            _fold(f"S2-p{p}", "S2", idx[period != p], idx[period == p], test_period=p)
        )
    for p in periods[1:]:
        folds.append(
            _fold(f"S3-p{p}", "S3", idx[period == periods[0]], idx[period == p], test_period=p)
        )
    return folds


def make_forward_folds(df: pd.DataFrame) -> list[Fold]:
    """S4 expanding window (past -> future): train on periods < p, test on period p, p = 2..last.

    Exploratory, saved apart from results/folds.json so the main folds hash is unchanged.
    """
    period = df[GROUP].to_numpy().astype(int)
    idx = np.arange(len(df))
    periods = sorted(set(period.tolist()))
    return [_fold(f"S4-p{p}", "S4", idx[period < p], idx[period == p], test_period=p)
            for p in periods[1:]]


def _to_obj(x: Fold) -> dict:
    return {
        "id": x.id,
        "scheme": x.scheme,
        "rep": x.rep,
        "test_period": x.test_period,
        "train": x.train.tolist(),
        "test": x.test.tolist(),
    }


def save_folds(folds: list[Fold], path: str | Path) -> str:
    """Write folds as canonical JSON; return the SHA-256 hex of the bytes written."""
    data = json.dumps([_to_obj(x) for x in folds], sort_keys=True, separators=(",", ":"))
    payload = (data + "\n").encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def load_folds(path: str | Path) -> tuple[list[Fold], str]:
    payload = Path(path).read_bytes()
    folds = [
        _fold(o["id"], o["scheme"], o["train"], o["test"], o["rep"], o["test_period"])
        for o in json.loads(payload.decode("utf-8"))
    ]
    return folds, hashlib.sha256(payload).hexdigest()


def check_folds_match(folds: list[Fold], df: pd.DataFrame) -> None:
    """Raise ValueError if positional folds do not fit the cleaned frame.

    Guards against a stale folds.json after a change in clean(): every index must be
    in range, each S2 fold must test exactly its period and train on the others, and
    each S4 fold must test its period and train only on earlier periods. Each S1 fold
    must have disjoint train/test and, per repetition, the test parts must cover every
    row exactly once. Each S3 fold must train on all of the first period and test on
    exactly its own period.
    """
    n = len(df)
    periods = df[GROUP].to_numpy()
    for f in folds:
        for part in (f.train, f.test):
            if part.size and (part.min() < 0 or part.max() >= n):
                raise ValueError(f"fold {f.id}: index out of range for {n} rows")
        if f.scheme == "S2":
            if not (periods[f.test] == f.test_period).all() or (periods[f.train] == f.test_period).any():
                raise ValueError(f"fold {f.id}: rows do not match test_period={f.test_period}")
        if f.scheme == "S4":
            if not (periods[f.test] == f.test_period).all() or (periods[f.train] >= f.test_period).any():
                raise ValueError(f"fold {f.id}: S4 must train on periods < {f.test_period} and test on it")
        if f.scheme == "S1" and np.intersect1d(f.train, f.test).size:
            raise ValueError(f"fold {f.id}: S1 train and test overlap")
        if f.scheme == "S3":
            first = periods.min()
            if (not (periods[f.test] == f.test_period).all() or (periods[f.train] != first).any()
                    or f.train.size != (periods == first).sum() or f.test.size != (periods == f.test_period).sum()
                    or f.test_period == first):
                raise ValueError(f"fold {f.id}: S3 must train on period {first} and test on period {f.test_period}")
    for rep in sorted({f.rep for f in folds if f.scheme == "S1"}):
        tested = np.concatenate([f.test for f in folds if f.scheme == "S1" and f.rep == rep])
        if tested.size != n or np.unique(tested).size != n:
            raise ValueError(f"S1 rep {rep}: test parts must cover every one of the {n} rows exactly once")
