"""
tests/benchmark.py
Throughput / latency benchmark for the matching engine.

Generates a synthetic order stream (default 1,000,000 events):
    ~60% limit adds, ~30% cancels, ~10% market orders.
Limit prices are drawn from a normal distribution around a mid and rounded to a
tick, so the stream builds a realistic multi-level book with frequent partial
matches. Reports orders/sec and p50/p99 per-op latency.

Only the engine call itself is timed (argument generation happens outside the
timed region), so the numbers reflect engine work, not RNG overhead.

Run:
    python tests/benchmark.py                # 1M events
    python tests/benchmark.py --n 200000     # quick pass
    python tests/benchmark.py --seed 7
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

# Allow running as a plain script ("python tests/benchmark.py") from the repo
# root by putting the project root on the import path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.book import Side  # noqa: E402
from engine.matching import MatchingEngine  # noqa: E402


def _percentile(sorted_vals, q: float) -> float:
    """Nearest-rank percentile of an already-sorted list."""
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[idx]


def run(n_events: int, seed: int = 42) -> dict:
    rng = random.Random(seed)
    engine = MatchingEngine()
    active_ids: list[int] = []  # ids of orders believed to still be resting
    next_id = 1

    mid = 10_000.0
    tick = 0.5
    sigma = 5.0

    perf = time.perf_counter_ns
    latencies: list[int] = []
    counts = {"add": 0, "cancel": 0, "market": 0}

    for i in range(n_events):
        r = rng.random()
        if r < 0.60:
            # limit add -- prices cluster around the mid, so most rest and some cross
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            price = round(rng.gauss(mid, sigma) / tick) * tick
            if price <= 0:
                price = tick
            qty = rng.uniform(0.1, 5.0)
            oid = next_id
            next_id += 1
            t0 = perf()
            res = engine.submit_limit_order(oid, side, price, qty, i)
            latencies.append(perf() - t0)
            if res.resting_qty > 0:
                active_ids.append(oid)
            counts["add"] += 1
        elif r < 0.90:
            # cancel a previously-rested order (it may already be filled -> no-op)
            if not active_ids:
                continue
            j = rng.randrange(len(active_ids))
            oid = active_ids[j]
            active_ids[j] = active_ids[-1]
            active_ids.pop()
            t0 = perf()
            engine.cancel_order(oid)
            latencies.append(perf() - t0)
            counts["cancel"] += 1
        else:
            # market order -- small size, random side
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            qty = rng.uniform(0.1, 3.0)
            oid = next_id
            next_id += 1
            t0 = perf()
            engine.submit_market_order(oid, side, qty, i)
            latencies.append(perf() - t0)
            counts["market"] += 1

    total_ns = sum(latencies)
    n_ops = len(latencies)
    latencies.sort()
    return {
        "n_ops": n_ops,
        "counts": counts,
        "wall_seconds": total_ns / 1e9,
        "ops_per_sec": n_ops / (total_ns / 1e9) if total_ns else float("inf"),
        "p50_ns": _percentile(latencies, 0.50),
        "p99_ns": _percentile(latencies, 0.99),
        "resting_at_end": len(engine.book),
        "trades": len(engine.trades),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Matching engine throughput benchmark")
    ap.add_argument("--n", type=int, default=1_000_000, help="number of events")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"Processing {args.n:,} events (seed={args.seed}) ...")
    s = run(args.n, args.seed)
    print("\n=== Matching Engine Benchmark ===")
    print(f"timed ops         : {s['n_ops']:,}")
    print(f"  adds            : {s['counts']['add']:,}")
    print(f"  cancels         : {s['counts']['cancel']:,}")
    print(f"  markets         : {s['counts']['market']:,}")
    print(f"trades printed    : {s['trades']:,}")
    print(f"resting at end    : {s['resting_at_end']:,}")
    print(f"engine wall time  : {s['wall_seconds']:.3f} s")
    print(f"throughput        : {s['ops_per_sec']:,.0f} ops/sec")
    print(f"latency p50       : {s['p50_ns']:,.0f} ns/op")
    print(f"latency p99       : {s['p99_ns']:,.0f} ns/op")


if __name__ == "__main__":
    main()
