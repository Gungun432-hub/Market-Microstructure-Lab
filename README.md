# Market Microstructure Lab

A limit order book (LOB) **matching engine**, an order-flow **ML pipeline**, and a
**market-making strategy** backtested against that same engine — with a replay
dashboard.

> **One-line pitch:** I built the core data structure of an exchange, mined real
> predictive signal from order-flow data with leakage-free ML, and proved a
> strategy's PnL against my own matching engine.

The project is shipped in three independent phases:

| Phase | Layer | Status |
|------|-------|--------|
| **1. Matching engine** | quant dev / SDE | ✅ **shipped** (this repo) |
| 2. Order-flow features + ML | quant researcher | 🚧 in progress — pipeline built, honest metrics pending a clean run |
| 3. Market-making strategy + dashboard | quant trader | 🚧 planned |

---

## Architecture

```mermaid
flowchart LR
    D[Binance historical<br/>trades + book data] --> E[Matching Engine<br/>OrderBook + MatchingEngine]
    E --> F[Feature builder<br/>OFI, microprice, imbalance]
    F --> M[Models<br/>logistic / XGBoost]
    M --> S[Market-making strategy<br/>quote around microprice, skew by inventory]
    S --> E
    S --> R[Replay dashboard<br/>Streamlit]
```

Phase 1 delivers the **engine** box. Everything downstream backtests *through*
it, which is the whole point: the PnL numbers in Phase 3 come from my own
price-time-priority matcher, not a hand-wavy fill assumption.

---

## Repo layout

```
microstructure-lab/
├── engine/            # Phase 1 — the matching engine (this release)
│   ├── book.py        #   Order, PriceLevel, OrderBook  (storage, price-time priority)
│   └── matching.py    #   MatchingEngine, Trade, OrderResult  (matching logic)
├── tests/
│   ├── test_book.py       # order book unit tests
│   ├── test_matching.py   # matching-logic unit tests
│   └── benchmark.py       # 1M-event throughput / latency benchmark
├── data/              # Phase 2 — data loaders (placeholder)
├── features/          # Phase 2 — feature engineering (placeholder)
├── models/            # Phase 2 — training / validation (placeholder)
├── strategy/          # Phase 3 — market maker + reports (placeholder)
├── dashboard/         # Phase 3 — Streamlit replay (placeholder)
├── requirements.txt
└── pyproject.toml
```

---

## Phase 1 — the matching engine

### Data structures & why

| Structure | Used for | Cost |
|---|---|---|
| `sortedcontainers.SortedDict` (one per side) | price → level, kept sorted | best bid/ask **O(log n)**, new/removed level **O(log n)** |
| `PriceLevel` = intrusive **doubly-linked list** | FIFO time priority within a price | append **O(1)**, splice-out **O(1)** |
| `dict[id → Order]` | locate any resting order | lookup **O(1)** |

**Operation complexity**

| Op | Complexity | Notes |
|---|---|---|
| `add_limit_order` | **O(log n)** | O(1) append to the level; O(log n) only when a *new* price level is created |
| `cancel_order` | **O(1)** amortized | O(1) map lookup + O(1) splice; O(log n) only if the level empties and is dropped |
| `best_bid` / `best_ask` | **O(log n)** | `SortedDict.peekitem` at either end |
| `depth(k)` | **O(k)** | cached `total_qty` per level, no re-summing |
| match (per fill) | **O(1)** | consume head of the best level |

**Why an intrusive doubly-linked list instead of `collections.deque`?**
A deque gives O(1) append/pop from the ends but **O(n)** removal of an arbitrary
element. Cancels hit arbitrary resting orders and must be O(1) for HFT realism
(most order-book messages in real markets are cancels). So each `Order` doubles
as a list node — it carries `prev`/`next`/`level` — and the `id → Order` map lets
`cancel_order` find it and splice it out in constant time. This is exactly how
production matching engines model a price level.

### Matching semantics

- **Price-time priority.** Best price fills first; within a price, earliest order
  (head of the list) fills first.
- **Fills print at the maker's (resting) price.** A buy limit at 101 that hits a
  resting ask at 100 trades at **100** — price improvement accrues to the taker,
  the standard convention.
- **Partial fills** are exact: the taker's remainder rests as a new limit; a
  partially-filled maker stays at the head of its level with reduced quantity.
- **Market orders** walk the book ignoring price and never rest — any unfilled
  remainder (book exhausted) is dropped and reported.
- Floating-point dust below `1e-9` is treated as fully filled, so no phantom
  micro-orders rest.

Every fill emits a `Trade(maker_id, taker_id, price, qty, ts, aggressor_side)` to
a trade log and an optional callback — the hook the Phase-3 strategy and the
replay dashboard subscribe to.

### Benchmark

`tests/benchmark.py` feeds **1,000,000 synthetic events** (≈60% limit adds, 30%
cancels, 10% market orders; prices ~ Normal around a mid, rounded to a tick, so a
realistic multi-level book forms with frequent partial matches). Only the engine
call is timed.

| Metric | Value |
|---|---|
| Throughput | **≈ 150–175k ops/sec** |
| Latency p50 | **≈ 4.1 µs / op** |
| Latency p99 | **≈ 22 µs / op** |

*Single-threaded CPython 3.13, one commodity laptop; numbers vary by machine and
random seed (three seeds shown a 153k–177k ops/sec spread). This is pure Python —
honest for the language.* The planned C++ hot path (see roadmap) is where you'd
chase millions of ops/sec.

Reproduce:

```bash
python tests/benchmark.py --n 1000000          # full run
python tests/benchmark.py --n 200000 --seed 7  # quick pass
```

---

## Quickstart

```bash
# 1. install (Python 3.10+)
pip install -r requirements.txt

# 2. run the tests  (29 tests)
pytest

# 3. run the benchmark
python tests/benchmark.py --n 1000000
```

Minimal usage:

```python
from engine.matching import MatchingEngine
from engine.book import Side

eng = MatchingEngine()
eng.submit_limit_order(1, Side.SELL, 100.0, 5, ts=1)   # maker rests at 100
r = eng.submit_limit_order(2, Side.BUY, 101.0, 3, ts=2)  # aggressive buy

print(r.status, r.filled_qty, r.avg_price)   # OrderStatus.FILLED 3 100.0
print(eng.best_ask(), eng.microprice())      # 100.0  ...
```

---

## Design decisions & honesty notes

- **Prices are floats assumed pre-rounded to a tick** (as real tick data is). The
  engine never does price arithmetic, so float *comparison* is safe. A production
  system would use integer ticks to drop the assumption entirely — noted in the
  roadmap.
- **The book does no matching.** `OrderBook` is storage only; `MatchingEngine`
  owns crossing and only ever rests the non-crossing remainder. Clean separation
  keeps each piece testable.
- **Benchmark honesty.** The number is what a single-threaded interpreter does. I
  report the range across seeds rather than cherry-picking the best run.

---

## Roadmap

**Phase 2 — order-flow features + ML** (leakage-free by construction)
- Load Binance historical trades + book data → parquet.
- Features at each book update using only information available at-or-before `t`:
  order-flow imbalance (OFI), spread, top-k depth imbalance, rolling signed
  trade flow, short-horizon realized vol, microprice − mid.
- Label: sign of the mid-price move over the next `H` events.
- Chronological train/val/test split **with a purged gap**; baseline logistic
  regression → XGBoost; report AUC, feature importances. Expected AUC ≈ 0.52–0.58
  at tick horizon — modest, real signal, and honestly reported (0.9 would be a
  leakage bug, not genius).

**Phase 3 — strategy + replay dashboard**
- A market maker that quotes both sides around the microprice, skews by inventory
  (and optionally the Phase-2 signal), enforces inventory limits, and pays
  **maker/taker fees** on every fill — backtested through this engine.
- Risk report: PnL with/without fees, Sharpe, max drawdown, fill ratio, vs. a
  random-quoting baseline.
- Streamlit dashboard: animated book-depth heatmap, mid/microprice, live quotes,
  synced PnL + inventory, with play/pause.

**Engine v2**
- Port the hot path to C++ via `pybind11`; integer-tick prices; live paper
  trading off the Binance websocket.

---

## Concepts this project is built to defend

- Price-time priority; why cancels must be O(1) for HFT realism.
- Order-flow imbalance & microprice — the *mechanism* (queue pressure → adverse
  selection) behind short-horizon predictability, and when it fails.
- Lookahead leakage: why splits must be chronological, what purging is, and what
  leakage looks like when it sneaks in.
- Why AUC 0.55 at tick horizon is real signal and 0.9 is a bug.
- Maker/taker economics; inventory risk and why market makers skew quotes.
- Sharpe vs. total PnL; why drawdown matters.
