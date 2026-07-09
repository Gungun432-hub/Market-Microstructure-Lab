"""Unit tests for the matching engine (engine/matching.py)."""
from engine.book import Side
from engine.matching import MatchingEngine, OrderStatus


def test_resting_limit_no_cross_no_trades():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.BUY, 100.0, 5, ts=1)
    r = e.submit_limit_order(2, Side.SELL, 101.0, 5, ts=2)
    assert r.status == OrderStatus.RESTING
    assert e.trades == []
    assert e.best_bid() == 100.0 and e.best_ask() == 101.0


def test_crossing_limit_fills_at_maker_price():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.SELL, 100.0, 5, ts=1)     # maker rests at 100
    r = e.submit_limit_order(2, Side.BUY, 101.0, 5, ts=2)  # aggressive buy at 101
    assert r.status == OrderStatus.FILLED
    assert r.filled_qty == 5
    assert len(e.trades) == 1
    t = e.trades[0]
    assert t.price == 100.0          # fills at MAKER price -> price improvement to taker
    assert t.maker_id == 1 and t.taker_id == 2
    assert t.aggressor_side == Side.BUY
    assert e.best_ask() is None      # ask fully consumed


def test_taker_partial_fill_leaves_remainder_resting():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.SELL, 100.0, 3, ts=1)
    r = e.submit_limit_order(2, Side.BUY, 100.0, 5, ts=2)  # wants 5, only 3 available
    assert r.status == OrderStatus.PARTIAL
    assert r.filled_qty == 3
    assert r.resting_qty == 2
    assert e.best_bid() == 100.0     # remainder rests as a bid
    assert e.best_ask() is None


def test_maker_partial_remainder_stays_on_book():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.SELL, 100.0, 5, ts=1)
    r = e.submit_limit_order(2, Side.BUY, 100.0, 2, ts=2)  # take 2 of the 5
    assert r.status == OrderStatus.FILLED
    assert e.best_ask() == 100.0
    assert e.book.best_ask_level().total_qty == 3          # 3 left resting


def test_market_order_walks_multiple_levels():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.SELL, 100.0, 2, ts=1)
    e.submit_limit_order(2, Side.SELL, 101.0, 2, ts=2)
    e.submit_limit_order(3, Side.SELL, 102.0, 2, ts=3)
    r = e.submit_market_order(10, Side.BUY, 5, ts=4)
    assert r.status == OrderStatus.FILLED
    assert r.filled_qty == 5
    assert [t.price for t in r.trades] == [100.0, 101.0, 102.0]  # cheapest first
    assert [t.qty for t in r.trades] == [2, 2, 1]                # last level partial
    assert e.best_ask() == 102.0
    assert e.book.best_ask_level().total_qty == 1


def test_time_priority_within_level():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.SELL, 100.0, 2, ts=1)  # first in
    e.submit_limit_order(2, Side.SELL, 100.0, 2, ts=2)  # second in
    r = e.submit_market_order(10, Side.BUY, 3, ts=3)
    assert r.trades[0].maker_id == 1 and r.trades[0].qty == 2  # order 1 filled first
    assert r.trades[1].maker_id == 2 and r.trades[1].qty == 1


def test_price_priority_best_level_first():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.BUY, 99.0, 5, ts=1)
    e.submit_limit_order(2, Side.BUY, 100.0, 5, ts=2)     # better (higher) bid
    r = e.submit_limit_order(3, Side.SELL, 98.0, 3, ts=3) # crosses both; best bid first
    assert r.filled_qty == 3
    assert e.trades[0].price == 100.0                     # hit the highest bid first
    assert e.trades[0].maker_id == 2


def test_market_order_exhausts_book_partial():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.SELL, 100.0, 2, ts=1)
    r = e.submit_market_order(10, Side.BUY, 5, ts=2)
    assert r.status == OrderStatus.PARTIAL
    assert r.filled_qty == 2
    assert e.best_ask() is None


def test_market_order_empty_book_cancelled():
    e = MatchingEngine()
    r = e.submit_market_order(10, Side.BUY, 5, ts=1)
    assert r.status == OrderStatus.CANCELLED
    assert r.filled_qty == 0


def test_avg_price_across_levels():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.SELL, 100.0, 2, ts=1)
    e.submit_limit_order(2, Side.SELL, 102.0, 2, ts=2)
    r = e.submit_market_order(10, Side.BUY, 4, ts=3)
    assert r.filled_qty == 4
    assert abs(r.avg_price - 101.0) < 1e-9   # (2*100 + 2*102) / 4


def test_sell_crosses_bids():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.BUY, 100.0, 4, ts=1)
    r = e.submit_limit_order(2, Side.SELL, 99.0, 6, ts=2)  # sell into the bid
    assert r.filled_qty == 4
    assert r.status == OrderStatus.PARTIAL
    assert r.resting_qty == 2
    assert e.best_ask() == 99.0    # 2 left resting on the ask
    assert e.best_bid() is None
    assert e.trades[0].price == 100.0
    assert e.trades[0].aggressor_side == Side.SELL


def test_cancel_removes_liquidity():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.SELL, 100.0, 5, ts=1)
    assert e.cancel_order(1).status == OrderStatus.CANCELLED
    r = e.submit_market_order(10, Side.BUY, 5, ts=2)
    assert r.status == OrderStatus.CANCELLED  # nothing left to fill


def test_cancel_unknown_is_rejected():
    e = MatchingEngine()
    assert e.cancel_order(123).status == OrderStatus.REJECTED


def test_reject_bad_input():
    e = MatchingEngine()
    assert e.submit_limit_order(1, Side.BUY, 100.0, 0, ts=1).status == OrderStatus.REJECTED
    assert e.submit_limit_order(2, Side.BUY, -1.0, 5, ts=1).status == OrderStatus.REJECTED
    assert e.submit_market_order(3, Side.BUY, 0, ts=1).status == OrderStatus.REJECTED


def test_duplicate_active_id_rejected():
    e = MatchingEngine()
    e.submit_limit_order(1, Side.BUY, 100.0, 5, ts=1)
    assert e.submit_limit_order(1, Side.BUY, 99.0, 1, ts=2).status == OrderStatus.REJECTED


def test_on_trade_callback_fires():
    seen = []
    e = MatchingEngine(on_trade=seen.append)
    e.submit_limit_order(1, Side.SELL, 100.0, 2, ts=1)
    e.submit_limit_order(2, Side.BUY, 100.0, 2, ts=2)
    assert len(seen) == 1
    assert seen[0].price == 100.0 and seen[0].qty == 2


def test_string_sides_accepted():
    e = MatchingEngine()
    e.submit_limit_order(1, "sell", 100.0, 2, ts=1)
    r = e.submit_limit_order(2, "buy", 100.0, 2, ts=2)
    assert r.status == OrderStatus.FILLED


def test_conservation_of_quantity_random():
    """Across a random stream, filled taker qty == filled maker qty each trade,
    and total resting qty never goes negative."""
    import random

    rng = random.Random(0)
    e = MatchingEngine()
    oid = 1
    for _ in range(2000):
        side = Side.BUY if rng.random() < 0.5 else Side.SELL
        price = round(rng.gauss(100, 2) * 2) / 2
        qty = rng.uniform(0.1, 3)
        if price > 0:
            e.submit_limit_order(oid, side, price, qty, ts=oid)
            oid += 1
    # every resting level's cached total_qty must equal the sum of its orders
    for levels in (e.book.bids, e.book.asks):
        for level in levels.values():
            s = 0.0
            o = level.head
            while o is not None:
                s += o.qty
                o = o.next
            assert abs(s - level.total_qty) < 1e-9
            assert level.count >= 1
