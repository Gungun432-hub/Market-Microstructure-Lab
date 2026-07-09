"""Unit tests for the order book storage layer (engine/book.py)."""
import pytest

from engine.book import Order, OrderBook, Side


def mk(oid, side, price, qty, ts=0):
    return Order(oid, side, price, qty, ts)


def iter_level(level):
    o = level.head
    while o is not None:
        yield o
        o = o.next


def test_add_and_best_prices():
    b = OrderBook()
    b.add_limit_order(mk(1, Side.BUY, 100.0, 5))
    b.add_limit_order(mk(2, Side.BUY, 101.0, 3))
    b.add_limit_order(mk(3, Side.SELL, 103.0, 2))
    b.add_limit_order(mk(4, Side.SELL, 102.0, 4))
    assert b.best_bid() == 101.0
    assert b.best_ask() == 102.0
    assert b.mid_price() == 101.5
    assert b.spread() == 1.0
    assert len(b) == 4


def test_empty_book_top_of_book_is_none():
    b = OrderBook()
    assert b.best_bid() is None
    assert b.best_ask() is None
    assert b.mid_price() is None
    assert b.microprice() is None
    assert b.spread() is None


def test_fifo_within_level():
    b = OrderBook()
    b.add_limit_order(mk(1, Side.BUY, 100.0, 5, ts=1))
    b.add_limit_order(mk(2, Side.BUY, 100.0, 7, ts=2))
    level = b.best_bid_level()
    assert level.count == 2
    assert level.total_qty == 12
    assert level.head.id == 1  # first in is at the head (time priority)
    assert level.tail.id == 2


def test_cancel_updates_best_and_removes_empty_level():
    b = OrderBook()
    b.add_limit_order(mk(1, Side.BUY, 100.0, 5))
    b.add_limit_order(mk(2, Side.BUY, 101.0, 3))
    assert b.best_bid() == 101.0
    cancelled = b.cancel_order(2)
    assert cancelled is not None and cancelled.id == 2
    assert b.best_bid() == 100.0  # the 101 level is gone
    assert 101.0 not in b.bids
    assert len(b) == 1


def test_cancel_middle_of_level_preserves_fifo_and_qty():
    b = OrderBook()
    for oid, ts in [(1, 1), (2, 2), (3, 3)]:
        b.add_limit_order(mk(oid, Side.BUY, 100.0, 1, ts))
    b.cancel_order(2)  # remove the middle order -> O(1) splice
    level = b.best_bid_level()
    assert [o.id for o in iter_level(level)] == [1, 3]
    assert level.count == 2
    assert level.total_qty == 2


def test_cancel_unknown_returns_none():
    b = OrderBook()
    assert b.cancel_order(999) is None


def test_depth_aggregates_top_n():
    b = OrderBook()
    b.add_limit_order(mk(1, Side.BUY, 100.0, 5))
    b.add_limit_order(mk(2, Side.BUY, 100.0, 2))  # same level -> aggregates
    b.add_limit_order(mk(3, Side.BUY, 99.0, 4))
    b.add_limit_order(mk(4, Side.BUY, 98.0, 1))
    b.add_limit_order(mk(5, Side.SELL, 101.0, 3))
    d = b.depth(2)
    assert d["bids"] == [(100.0, 7), (99.0, 4)]  # best-first, level 98 excluded
    assert d["asks"] == [(101.0, 3)]


def test_microprice_leans_toward_thin_side():
    b = OrderBook()
    b.add_limit_order(mk(1, Side.BUY, 100.0, 9))   # heavy bid
    b.add_limit_order(mk(2, Side.SELL, 101.0, 1))  # thin ask
    # (100*1 + 101*9) / 10 = 100.9 -> pulled toward the ask (thin side)
    assert abs(b.microprice() - 100.9) < 1e-9
    assert b.mid_price() == 100.5


def test_duplicate_active_id_rejected():
    b = OrderBook()
    b.add_limit_order(mk(1, Side.BUY, 100.0, 5))
    with pytest.raises(ValueError):
        b.add_limit_order(mk(1, Side.SELL, 200.0, 1))


def test_non_positive_qty_or_price_rejected():
    b = OrderBook()
    with pytest.raises(ValueError):
        b.add_limit_order(mk(1, Side.BUY, 100.0, 0))
    with pytest.raises(ValueError):
        b.add_limit_order(mk(2, Side.BUY, -5.0, 1))


def test_cancel_then_reuse_id_allowed():
    b = OrderBook()
    b.add_limit_order(mk(1, Side.BUY, 100.0, 5))
    b.cancel_order(1)
    # id is free again after cancel
    b.add_limit_order(mk(1, Side.BUY, 99.0, 2))
    assert b.best_bid() == 99.0
