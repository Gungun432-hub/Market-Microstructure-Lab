"""
data/loader.py
Download and parse Binance historical market data (data.binance.vision).

Provides two datasets for a symbol/date on the USDT-margined perp market
(``um``) by default, with parquet caching so repeat loads are instant:

* :func:`load_book_ticker` -- L1 order book: best bid/ask price and size on
  every top-of-book change. The raw material for OFI, microprice, spread and
  queue-imbalance features.
* :func:`load_agg_trades` -- aggregated trades with an aggressor sign derived
  from ``is_buyer_maker`` (buyer is maker => seller-initiated => sign -1).

Notes
-----
* Timestamps are parsed from epoch-milliseconds to timezone-aware UTC.
* ``max_rows`` caps how many rows are read (files are time-ordered, so this
  takes the earliest slice of the day) -- useful because a full day of BTCUSDT
  bookTicker is ~18M rows / ~1.5 GB uncompressed.
* Spot ``bookTicker`` is not published by Binance; ``um``/``cm`` futures are.
"""
from __future__ import annotations

import os
import urllib.error
import urllib.request
import zipfile
from datetime import date as _date, datetime, timedelta
from pathlib import Path
from typing import Iterable, List, Optional, Union

import pandas as pd

BASE_URL = "https://data.binance.vision/data"
CACHE_DIR = Path(__file__).resolve().parent / "cache"

# short market key -> path segment on data.binance.vision
_MARKETS = {"um": "futures/um", "cm": "futures/cm", "spot": "spot"}

DateLike = Union[str, _date, datetime]


# --------------------------------------------------------------------------- #
# download / cache plumbing
# --------------------------------------------------------------------------- #
def _norm_date(d: DateLike) -> str:
    if isinstance(d, str):
        return d
    return d.strftime("%Y-%m-%d")


def daterange(start: DateLike, end: DateLike) -> List[str]:
    """Inclusive list of ``YYYY-MM-DD`` strings from ``start`` to ``end``."""
    s = datetime.strptime(_norm_date(start), "%Y-%m-%d").date()
    e = datetime.strptime(_norm_date(end), "%Y-%m-%d").date()
    out, cur = [], s
    while cur <= e:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def _file_url(symbol: str, date: str, kind: str, market: str) -> str:
    seg = _MARKETS[market]
    return f"{BASE_URL}/{seg}/daily/{kind}/{symbol}/{symbol}-{kind}-{date}.zip"


def download_file(symbol: str, date: DateLike, kind: str, market: str = "um") -> Path:
    """Download one daily zip into the cache (skips if already present).

    ``kind`` is a Binance dataset name, e.g. ``"bookTicker"`` or ``"aggTrades"``.
    Raises ``FileNotFoundError`` if Binance has no file for that day.
    """
    date = _norm_date(date)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CACHE_DIR / f"{symbol}-{kind}-{date}.zip"
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    url = _file_url(symbol, date, kind, market)
    tmp = dest.with_suffix(".zip.part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "microstructure-lab"})
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    except urllib.error.HTTPError as e:
        if tmp.exists():
            tmp.unlink()
        if e.code == 404:
            raise FileNotFoundError(f"no Binance file for {symbol} {kind} {date} ({url})") from e
        raise
    tmp.replace(dest)
    return dest


def _read_zip_csv(zip_path: Path, expected_header_token: str, nrows: Optional[int]) -> pd.DataFrame:
    """Read the single CSV inside a Binance daily zip, tolerating the (rare)
    header-less variant by sniffing the first line."""
    with zipfile.ZipFile(zip_path) as z:
        name = z.namelist()[0]
        with z.open(name) as f:
            first = f.readline().decode("utf-8", "replace")
    has_header = expected_header_token in first
    return pd.read_csv(
        zip_path,
        compression="zip",
        header=0 if has_header else None,
        nrows=nrows,
    )


# --------------------------------------------------------------------------- #
# bookTicker (L1 order book)
# --------------------------------------------------------------------------- #
_BOOK_COLS = ["update_id", "best_bid_price", "best_bid_qty",
              "best_ask_price", "best_ask_qty", "transaction_time", "event_time"]


def _parse_book(df: pd.DataFrame) -> pd.DataFrame:
    if list(df.columns[:7]) != _BOOK_COLS:
        df = df.copy()
        df.columns = _BOOK_COLS[: df.shape[1]]
    out = pd.DataFrame({
        "ts": pd.to_datetime(df["transaction_time"], unit="ms", utc=True),
        "update_id": df["update_id"].astype("int64"),
        "bid_px": df["best_bid_price"].astype("float64"),
        "bid_qty": df["best_bid_qty"].astype("float64"),
        "ask_px": df["best_ask_price"].astype("float64"),
        "ask_qty": df["best_ask_qty"].astype("float64"),
    })
    # time order; drop exact duplicate update_ids (idempotent replays)
    out = out.sort_values("ts", kind="mergesort").reset_index(drop=True)
    out = out.drop_duplicates(subset="update_id", keep="first").reset_index(drop=True)
    # a crossed/locked book (bid >= ask) is bad data -- drop it
    out = out[out["ask_px"] > out["bid_px"]].reset_index(drop=True)
    return out


def load_book_ticker(
    symbol: str,
    date: DateLike,
    market: str = "um",
    max_rows: Optional[int] = None,
    cache: bool = True,
) -> pd.DataFrame:
    """Load cleaned L1 book updates: ``ts, update_id, bid_px, bid_qty, ask_px, ask_qty``."""
    date = _norm_date(date)
    suffix = "" if max_rows is None else f"-n{max_rows}"
    pq = CACHE_DIR / f"{symbol}-bookTicker-{date}{suffix}.parquet"
    if cache and pq.exists():
        return pd.read_parquet(pq)

    zip_path = download_file(symbol, date, "bookTicker", market)
    df = _parse_book(_read_zip_csv(zip_path, "update_id", max_rows))
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(pq, index=False)
    return df


# --------------------------------------------------------------------------- #
# aggTrades
# --------------------------------------------------------------------------- #
_AGG_COLS = ["agg_trade_id", "price", "quantity", "first_trade_id",
             "last_trade_id", "transact_time", "is_buyer_maker"]


def _parse_agg(df: pd.DataFrame) -> pd.DataFrame:
    if list(df.columns[:7]) != _AGG_COLS:
        df = df.copy()
        df.columns = _AGG_COLS[: df.shape[1]]
    is_buyer_maker = df["is_buyer_maker"]
    if is_buyer_maker.dtype == object:
        is_buyer_maker = is_buyer_maker.astype(str).str.lower().map({"true": True, "false": False})
    # buyer is maker  => trade was seller-initiated => aggressor sign -1
    # buyer is taker  => buyer-initiated           => aggressor sign +1
    aggressor = (~is_buyer_maker.astype(bool)).astype("int8") * 2 - 1
    out = pd.DataFrame({
        "ts": pd.to_datetime(df["transact_time"], unit="ms", utc=True),
        "price": df["price"].astype("float64"),
        "qty": df["quantity"].astype("float64"),
        "aggressor": aggressor.astype("int8"),
    })
    return out.sort_values("ts", kind="mergesort").reset_index(drop=True)


def load_agg_trades(
    symbol: str,
    date: DateLike,
    market: str = "um",
    max_rows: Optional[int] = None,
    cache: bool = True,
) -> pd.DataFrame:
    """Load cleaned aggregated trades: ``ts, price, qty, aggressor`` (+1 buy / -1 sell)."""
    date = _norm_date(date)
    suffix = "" if max_rows is None else f"-n{max_rows}"
    pq = CACHE_DIR / f"{symbol}-aggTrades-{date}{suffix}.parquet"
    if cache and pq.exists():
        return pd.read_parquet(pq)

    zip_path = download_file(symbol, date, "aggTrades", market)
    df = _parse_agg(_read_zip_csv(zip_path, "agg_trade_id", max_rows))
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(pq, index=False)
    return df


# --------------------------------------------------------------------------- #
# convenience: a day of aligned book + trades
# --------------------------------------------------------------------------- #
def load_day(
    symbol: str,
    date: DateLike,
    market: str = "um",
    book_max_rows: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a day's book updates and the trades that fall within the book's time
    window (so the two streams cover the same interval)."""
    book = load_book_ticker(symbol, date, market, max_rows=book_max_rows)
    trades = load_agg_trades(symbol, date, market)
    if len(book):
        trades = trades[trades["ts"] <= book["ts"].iloc[-1]].reset_index(drop=True)
    return book, trades


def audit(book: pd.DataFrame) -> dict:
    """Quick data-quality report for a book DataFrame (gaps / dupes / ranges)."""
    ts = book["ts"]
    mid = (book["bid_px"] + book["ask_px"]) / 2.0
    gaps_ms = ts.diff().dt.total_seconds().mul(1000)
    return {
        "rows": int(len(book)),
        "ts_start": str(ts.iloc[0]) if len(book) else None,
        "ts_end": str(ts.iloc[-1]) if len(book) else None,
        "ts_monotonic": bool(ts.is_monotonic_increasing),
        "dup_update_ids": int(book["update_id"].duplicated().sum()),
        "max_gap_ms": float(gaps_ms.max()) if len(book) > 1 else 0.0,
        "median_gap_ms": float(gaps_ms.median()) if len(book) > 1 else 0.0,
        "mid_min": float(mid.min()) if len(book) else None,
        "mid_max": float(mid.max()) if len(book) else None,
    }
