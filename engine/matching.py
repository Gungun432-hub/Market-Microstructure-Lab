"""
engine/matching.py
A price-time-priority matching engine wrapping :class:`~engine.book.OrderBook`.

Rules implemented
-----------------
* An incoming **limit** order matches the opposite side while its price crosses,
  consuming resting orders in strict price-then-time priority. Each fill prints
  at the **maker's** (resting) price, so any price improvement accrues to the
  taker -- the standard exchange convention. Any unfilled remainder rests.
* An incoming **market** order walks the opposite side ignoring price until it
  is filled or the book is exhausted; it never rests (unfilled qty is dropped).
* **Cancel** removes a resting order in O(1).

Every fill emits a :class:`Trade` to ``self.trades`` (and to an optional
``on_trade`` callback used by the strategy/replay layers), and every submission
returns an :class:`OrderResult` fill report.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional, Union

from engine.book import Order, OrderBook, Side

# Quantities are floats (crypto sizes are fractional). Treat any residual below
# this as fully filled, so floating-point dust never rests as a phantom order.
_EPS = 1e-9

SideLike = Union[Side, str]


@dataclass(frozen=True)
class Trade:
    """A single fill between a resting maker and an aggressing taker."""

    maker_id: int
    taker_id: int
    price: float
    qty: float
    ts: int
    aggressor_side: Side  # the taker's side: BUY = buy pressure, SELL = sell


class OrderStatus(Enum):
    FILLED = "filled"        # fully filled
    PARTIAL = "partial"      # partially filled (limit: remainder rested; market: book exhausted)
    RESTING = "resting"      # no fill; fully rested (limit only)
    CANCELLED = "cancelled"  # cancel ack, or a market order with nothing to hit
    REJECTED = "rejected"    # never entered the book (bad input / duplicate id)


@dataclass
class OrderResult:
    """Fill report returned by every submission."""

    order_id: int
    status: OrderStatus
    filled_qty: float = 0.0
    avg_price: float = 0.0
    resting_qty: float = 0.0
    trades: List[Trade] = field(default_factory=list)


def _coerce_side(side: SideLike) -> Side:
    if isinstance(side, Side):
        return side
    if isinstance(side, str):
        s = side.strip().lower()
        if s in ("buy", "bid", "b"):
            return Side.BUY
        if s in ("sell", "ask", "s"):
            return Side.SELL
    raise ValueError(f"invalid side: {side!r}")


class MatchingEngine:
    """Matching engine over a single :class:`OrderBook`."""

    def __init__(self, on_trade: Optional[Callable[[Trade], None]] = None) -> None:
        self.book = OrderBook()
        self.trades: List[Trade] = []
        self._on_trade = on_trade

    # -- public API ------------------------------------------------------
    def submit_limit_order(
        self, order_id: int, side: SideLike, price: float, qty: float, ts: int
    ) -> OrderResult:
        """Submit a limit order: match what crosses, rest the remainder."""
        if qty <= 0 or price <= 0:
            return OrderResult(order_id, OrderStatus.REJECTED)
        if order_id in self.book.orders:
            return OrderResult(order_id, OrderStatus.REJECTED)
        side = _coerce_side(side)

        fills, filled_qty, notional = self._match(order_id, side, qty, ts, limit_price=price)
        remaining = qty - filled_qty
        if remaining > _EPS:
            self.book.add_limit_order(Order(order_id, side, price, remaining, ts))
            status = OrderStatus.PARTIAL if filled_qty > _EPS else OrderStatus.RESTING
        else:
            remaining = 0.0
            status = OrderStatus.FILLED
        avg = notional / filled_qty if filled_qty > _EPS else 0.0
        return OrderResult(order_id, status, filled_qty, avg, remaining, fills)

    def submit_market_order(
        self, order_id: int, side: SideLike, qty: float, ts: int
    ) -> OrderResult:
        """Submit a market order: walk the book, drop any unfilled remainder."""
        if qty <= 0:
            return OrderResult(order_id, OrderStatus.REJECTED)
        side = _coerce_side(side)

        fills, filled_qty, notional = self._match(order_id, side, qty, ts, limit_price=None)
        remaining = qty - filled_qty
        if filled_qty <= _EPS:
            status = OrderStatus.CANCELLED          # empty book, nothing hit
        elif remaining > _EPS:
            status = OrderStatus.PARTIAL            # book exhausted mid-order
        else:
            status = OrderStatus.FILLED
        avg = notional / filled_qty if filled_qty > _EPS else 0.0
        return OrderResult(order_id, status, filled_qty, avg, 0.0, fills)

    def cancel_order(self, order_id: int) -> OrderResult:
        """Cancel a resting order by id."""
        cancelled = self.book.cancel_order(order_id)
        status = OrderStatus.CANCELLED if cancelled is not None else OrderStatus.REJECTED
        return OrderResult(order_id, status)

    # -- book passthroughs (convenience for strategy / dashboard) --------
    def best_bid(self) -> Optional[float]:
        return self.book.best_bid()

    def best_ask(self) -> Optional[float]:
        return self.book.best_ask()

    def mid_price(self) -> Optional[float]:
        return self.book.mid_price()

    def microprice(self) -> Optional[float]:
        return self.book.microprice()

    def depth(self, n_levels: int) -> dict:
        return self.book.depth(n_levels)

    # -- core matching ---------------------------------------------------
    def _match(self, taker_id, taker_side, qty, ts, limit_price):
        """Consume the opposite side in price-time priority.

        Returns ``(trades, filled_qty, notional)`` where ``notional`` is the
        sum of ``fill * maker_price`` (used to compute the taker's avg price).
        """
        book = self.book
        if taker_side is Side.BUY:
            levels = book.asks                      # buy hits asks, lowest first
            peek = lambda: levels.peekitem(0)
            crosses = (lambda p: True) if limit_price is None else (lambda p: p <= limit_price)
        else:
            levels = book.bids                      # sell hits bids, highest first
            peek = lambda: levels.peekitem(-1)
            crosses = (lambda p: True) if limit_price is None else (lambda p: p >= limit_price)

        remaining = float(qty)
        filled = 0.0
        notional = 0.0
        fills: List[Trade] = []
        on_trade = self._on_trade

        while remaining > _EPS and levels:
            best_price, level = peek()
            if not crosses(best_price):
                break
            # Consume orders at this level in time priority (from the head).
            while remaining > _EPS and level.head is not None:
                maker = level.head
                if remaining >= maker.qty:
                    fill = maker.qty                # maker fully filled
                    level.unlink(maker)
                    del book.orders[maker.id]
                    remaining -= fill
                else:
                    fill = remaining                # maker partially filled, stays resting
                    maker.qty -= fill
                    level.total_qty -= fill
                    remaining = 0.0
                trade = Trade(maker.id, taker_id, best_price, fill, ts, taker_side)
                fills.append(trade)
                self.trades.append(trade)
                if on_trade is not None:
                    on_trade(trade)
                filled += fill
                notional += fill * best_price
            if level.is_empty():
                del levels[best_price]

        return fills, filled, notional
