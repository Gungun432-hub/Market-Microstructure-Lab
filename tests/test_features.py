"""
Unit tests for the feature builder -- with an emphasis on *no lookahead*.

The headline test (`test_no_lookahead_*`) mutates a book row and asserts that no
feature at an earlier event changes: a feature at event t must depend only on
data at or before t. That property is what makes the downstream AUC trustworthy.
"""
import numpy as np
import pandas as pd
import pytest

from features.build import (
    FEATURE_COLUMNS,
    _book_features,
    _event_ofi,
    _trade_features,
    build_features,
)

UTC0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")


def make_book(n, seed=0):
    """A random but well-formed L1 book (ask strictly above bid)."""
    rng = np.random.default_rng(seed)
    bid = 100 + np.cumsum(rng.normal(0, 0.02, n))
    spread = rng.choice([0.1, 0.2, 0.3], n)
    return pd.DataFrame({
        "ts": UTC0 + pd.to_timedelta(np.arange(n) * 10, unit="ms"),
        "update_id": np.arange(n, dtype="int64"),
        "bid_px": np.round(bid, 2),
        "bid_qty": rng.uniform(0.1, 5.0, n),
        "ask_px": np.round(bid + spread, 2),
        "ask_qty": rng.uniform(0.1, 5.0, n),
    })


def make_trades(n, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "ts": UTC0 + pd.to_timedelta(np.sort(rng.integers(0, n * 10, n)), unit="ms"),
        "price": 100 + rng.normal(0, 0.05, n),
        "qty": rng.uniform(0.01, 2.0, n),
        "aggressor": rng.choice([-1, 1], n).astype("int8"),
    })


# --------------------------------------------------------------------------- #
# OFI correctness
# --------------------------------------------------------------------------- #
def test_event_ofi_signs():
    # rows: base, bid steps up (bullish +), bid pulled down (bearish -),
    #       ask added lower (bearish -), ask lifted up (bullish +)
    bp = np.array([100.0, 100.1, 100.0, 100.0, 100.0])
    bq = np.array([1.0, 2.0, 1.0, 1.0, 1.0])
    ap = np.array([100.2, 100.2, 100.2, 100.1, 100.3])
    aq = np.array([1.0, 1.0, 1.0, 3.0, 1.0])
    ofi = _event_ofi(bp, bq, ap, aq)
    assert ofi[0] == 0.0            # no predecessor
    assert ofi[1] == 2.0           # bid stepped up by its new size (+bq=2)
    assert ofi[2] == -2.0          # bid pulled down (-prev bq=2)
    assert ofi[3] == -3.0          # ask stepped down, adds supply (-new aq=3)
    assert ofi[4] == 3.0           # ask lifted up (+prev ask size aq0=3)


def test_microprice_between_quotes_and_imbalance_range():
    book = make_book(300)
    f = _book_features(book)
    mid = f["mid"].to_numpy()
    bid = book["bid_px"].to_numpy(); ask = book["ask_px"].to_numpy()
    assert np.all(mid >= bid) and np.all(mid <= ask)
    assert f["imbalance"].abs().max() <= 1.0 + 1e-12


# --------------------------------------------------------------------------- #
# no lookahead -- the important one
# --------------------------------------------------------------------------- #
def test_no_lookahead_book_features():
    book = make_book(400, seed=3)
    f1 = _book_features(book)
    k = 380  # mutate a late row
    book2 = book.copy()
    book2.loc[k, "bid_qty"] *= 5.0
    book2.loc[k, "ask_px"] += 0.5
    book2.loc[k, "ask_qty"] *= 0.2
    f2 = _book_features(book2)
    cols = [c for c in f1.columns if c != "ts"]
    # every feature strictly BEFORE the mutated row must be identical
    before1 = f1.loc[: k - 1, cols].to_numpy()
    before2 = f2.loc[: k - 1, cols].to_numpy()
    assert np.allclose(before1, before2, equal_nan=True), "future row leaked into past features"


def test_no_lookahead_trade_features():
    book = make_book(400, seed=4)
    trades = make_trades(500, seed=5)
    t1 = _trade_features(trades, book["ts"])
    # add a huge trade near the end; earlier book events must be unaffected
    late = trades.copy()
    late.loc[len(late)] = {"ts": book["ts"].iloc[390], "price": 100.0,
                           "qty": 1000.0, "aggressor": 1}
    late = late.sort_values("ts").reset_index(drop=True)
    t2 = _trade_features(late, book["ts"])
    cols = ["tflow_1s", "tflow_5s", "tflow_imb_1s", "tintensity_1s"]
    assert np.allclose(t1.loc[:380, cols].to_numpy(),
                       t2.loc[:380, cols].to_numpy(), equal_nan=True)


def test_trade_merge_excludes_simultaneous_trade():
    # a trade at exactly the book-event timestamp must NOT be included
    book = pd.DataFrame({"ts": [UTC0 + pd.Timedelta("1s")]})
    trades = pd.DataFrame({
        "ts": [UTC0 + pd.Timedelta("500ms"), UTC0 + pd.Timedelta("1s")],
        "price": [100.0, 100.0],
        "qty": [1.0, 10.0],
        "aggressor": np.array([1, 1], dtype="int8"),
    })
    tf = _trade_features(trades, book["ts"])
    # only the strictly-earlier 500ms trade (+1) counts, not the simultaneous +10
    assert tf["tflow_1s"].iloc[0] == 1.0


# --------------------------------------------------------------------------- #
# label + assembly
# --------------------------------------------------------------------------- #
def test_label_matches_forward_mid_move():
    book = make_book(1000, seed=6)
    trades = make_trades(800, seed=7)
    H = 20
    feats = build_features(book, trades, horizon=H)
    mid = (book["bid_px"] + book["ask_px"]) / 2.0
    # book ts are unique here, so verify labels via a 1:1 merge on ts
    expected = pd.DataFrame({
        "ts": book["ts"],
        "exp": (mid.shift(-H).to_numpy() > mid.to_numpy()).astype("int8"),
    })
    m = feats[["ts", "label"]].merge(expected, on="ts", how="left")
    assert (m["label"] == m["exp"]).all()


def test_no_flat_labels_and_no_nans():
    book = make_book(1000, seed=8)
    trades = make_trades(800, seed=9)
    feats = build_features(book, trades, horizon=30, drop_flat=True)
    assert feats[FEATURE_COLUMNS].isna().sum().sum() == 0
    assert feats["fwd_ret_bps"].ne(0).all()  # flats dropped
    assert set(feats["label"].unique()) <= {0, 1}
