"""
features/build.py
Leakage-free order-flow features from L1 book updates + trades.

Every feature at event *t* uses ONLY information available at or before *t*
(shifts, trailing rolling windows, and backward ``merge_asof`` with
``allow_exact_matches=False`` for the trade->book join). The **label** is the
only thing that looks into the future -- it is the target, never an input.

Feature groups
--------------
book pressure      spread_bps, imbalance, imbalance_50, micro_minus_mid_bps
order-flow imbal.  ofi_10, ofi_50, ofi_200, ofi_50_norm   (Cont-Kukanov-Stoikov)
vol / momentum     rv_100, mom_50
trade flow         tflow_1s, tflow_5s, tflow_imb_1s, tintensity_1s

Label
-----
``label = 1`` if the mid price is higher ``H`` book-updates ahead, else ``0``;
events where the mid is unchanged over the horizon are dropped (no direction).

Why OFI predicts short-horizon moves: OFI measures net executable pressure at
the top of book (bid additions/ask depletions push up; the reverse pushes down).
Persistent imbalance signals that one side's queue is being consumed faster than
it is replenished -> the mid drifts toward the thinner side before mean-reverting.
The effect is real but small at tick horizon; anything with |corr| > ~0.5 to the
forward return is a leakage bug, not alpha.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

# Columns the models train on (order matters for reporting).
FEATURE_COLUMNS: List[str] = [
    "spread_bps",
    "imbalance",
    "imbalance_50",
    "micro_minus_mid_bps",
    "ofi_10",
    "ofi_50",
    "ofi_200",
    "ofi_50_norm",
    "rv_100",
    "mom_50",
    "tflow_1s",
    "tflow_5s",
    "tflow_imb_1s",
    "tintensity_1s",
]


def _event_ofi(bid_px, bid_qty, ask_px, ask_qty) -> np.ndarray:
    """Per-event order-flow imbalance e_n (Cont, Kukanov & Stoikov, 2014).

    e_n = q^b 1(P^b>=P^b_-1) - q^b_-1 1(P^b<=P^b_-1)
        - q^a 1(P^a<=P^a_-1) + q^a_-1 1(P^a>=P^a_-1)

    Positive => net buying pressure. First event is 0 (no predecessor).
    """
    bp, bq = bid_px, bid_qty
    ap, aq = ask_px, ask_qty
    bp0, bq0 = np.roll(bp, 1), np.roll(bq, 1)
    ap0, aq0 = np.roll(ap, 1), np.roll(aq, 1)

    d_bid = np.where(bp > bp0, bq, np.where(bp < bp0, -bq0, bq - bq0))
    d_ask = np.where(ap > ap0, aq0, np.where(ap < ap0, -aq, aq0 - aq))
    ofi = d_bid + d_ask
    ofi[0] = 0.0  # first row has no predecessor
    return ofi


def _book_features(book: pd.DataFrame) -> pd.DataFrame:
    """Causal features derived from the L1 book alone."""
    bid_px = book["bid_px"].to_numpy()
    bid_qty = book["bid_qty"].to_numpy()
    ask_px = book["ask_px"].to_numpy()
    ask_qty = book["ask_qty"].to_numpy()

    mid = (bid_px + ask_px) / 2.0
    depth = bid_qty + ask_qty
    micro = (bid_px * ask_qty + ask_px * bid_qty) / depth  # size-weighted mid

    f = pd.DataFrame({"ts": book["ts"].reset_index(drop=True)})
    f["mid"] = mid
    f["spread_bps"] = (ask_px - bid_px) / mid * 1e4
    f["imbalance"] = (bid_qty - ask_qty) / depth
    f["imbalance_50"] = f["imbalance"].rolling(50).mean()
    f["micro_minus_mid_bps"] = (micro - mid) / mid * 1e4

    ofi = _event_ofi(bid_px, bid_qty, ask_px, ask_qty)
    ofi_s = pd.Series(ofi)
    f["ofi_10"] = ofi_s.rolling(10).sum().to_numpy()
    f["ofi_50"] = ofi_s.rolling(50).sum().to_numpy()
    f["ofi_200"] = ofi_s.rolling(200).sum().to_numpy()
    # normalise 50-event OFI by typical top-of-book depth over the same window
    depth_ma50 = pd.Series(depth).rolling(50).mean().to_numpy()
    f["ofi_50_norm"] = f["ofi_50"] / depth_ma50

    # mid log-returns -> realized vol and short-horizon momentum (in bps)
    log_ret = pd.Series(np.log(mid)).diff()
    f["rv_100"] = log_ret.rolling(100).std().to_numpy() * 1e4
    f["mom_50"] = log_ret.rolling(50).sum().to_numpy() * 1e4
    return f


def _trade_features(trades: pd.DataFrame, book_ts: pd.Series) -> pd.DataFrame:
    """Rolling trade-flow features, joined onto book events causally.

    Rolling windows are computed on the trade timeline, then attached to each
    book event with a backward ``merge_asof`` (strictly earlier trades only),
    so a book event never sees a trade that happened at or after its timestamp.
    """
    out = pd.DataFrame({"ts": book_ts.reset_index(drop=True)})
    if len(trades) == 0:
        out["tflow_1s"] = 0.0
        out["tflow_5s"] = 0.0
        out["tflow_imb_1s"] = 0.0
        out["tintensity_1s"] = 0.0
        return out

    tr = trades.sort_values("ts", kind="mergesort").set_index("ts")
    signed = tr["aggressor"].to_numpy() * tr["qty"].to_numpy()
    signed = pd.Series(signed, index=tr.index)
    roll = pd.DataFrame(index=tr.index)
    roll["tflow_1s"] = signed.rolling("1s").sum()
    roll["tvol_1s"] = tr["qty"].rolling("1s").sum()
    roll["tflow_5s"] = signed.rolling("5s").sum()
    roll["tintensity_1s"] = tr["qty"].rolling("1s").count()
    roll = roll.reset_index()
    # Collapse each millisecond to its final cumulative snapshot. Timestamps are
    # ms-quantised so many trades share one ts; keeping the last makes the join
    # deterministic (independent of intra-ms order) while staying causal.
    roll = roll.drop_duplicates(subset="ts", keep="last")

    merged = pd.merge_asof(
        out,  # already in book (time) order
        roll,
        on="ts",
        direction="backward",
        allow_exact_matches=False,  # strictly-earlier trades -> no lookahead
    )
    merged["tflow_imb_1s"] = np.where(
        merged["tvol_1s"] > 0, merged["tflow_1s"] / merged["tvol_1s"], 0.0
    )
    for c in ["tflow_1s", "tflow_5s", "tflow_imb_1s", "tintensity_1s"]:
        merged[c] = merged[c].fillna(0.0)
    return merged[["ts", "tflow_1s", "tflow_5s", "tflow_imb_1s", "tintensity_1s"]]


def build_features(
    book: pd.DataFrame,
    trades: pd.DataFrame,
    horizon: int = 50,
    drop_flat: bool = True,
) -> pd.DataFrame:
    """Assemble the leakage-free features + label DataFrame.

    Parameters
    ----------
    horizon : label look-ahead in **book updates**; ``label = 1`` iff the mid is
        higher ``horizon`` events later.
    drop_flat : drop events whose mid is unchanged over the horizon (no
        direction to learn); recommended.

    Returns a DataFrame with ``ts, mid``, the :data:`FEATURE_COLUMNS`,
    ``fwd_ret_bps`` (continuous forward return, for diagnostics) and ``label``.
    """
    feats = _book_features(book)
    tfeats = _trade_features(trades, book["ts"])
    # tfeats is built row-for-row against book["ts"] (same order/length as feats),
    # so join by POSITION. Do NOT merge on ts: book timestamps are ms-quantised
    # and heavily duplicated, and an equi-merge on ts would cartesian-explode.
    for col in ["tflow_1s", "tflow_5s", "tflow_imb_1s", "tintensity_1s"]:
        feats[col] = tfeats[col].to_numpy()

    # ---- label: sign of the mid move `horizon` events ahead (future info) ----
    mid = feats["mid"]
    fwd_mid = mid.shift(-horizon)
    feats["fwd_ret_bps"] = (fwd_mid / mid - 1.0) * 1e4
    feats["label"] = (fwd_mid > mid).astype("int8")

    # drop rolling warm-up NaNs and the trailing rows with no future label
    feats = feats.replace([np.inf, -np.inf], np.nan)
    valid = feats[FEATURE_COLUMNS].notna().all(axis=1) & fwd_mid.notna()
    if drop_flat:
        valid &= fwd_mid != mid
    feats = feats[valid].reset_index(drop=True)
    return feats


def forward_correlations(feats: pd.DataFrame) -> pd.Series:
    """Correlation of each feature with the forward return -- a leakage smell
    test. Directional features (OFI, imbalance, trade flow) should be small and
    *positive*; |corr| > ~0.5 means lookahead, not genius."""
    return (
        feats[FEATURE_COLUMNS]
        .corrwith(feats["fwd_ret_bps"])
        .sort_values(ascending=False)
    )
