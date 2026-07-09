"""
engine/book.py
Limit order book (LOB) core data structures with price-time priority.

Design
------
* Two book sides, each a ``sortedcontainers.SortedDict`` keyed by price:
    - ``bids``: resting buyers; best (highest) bid is the LAST key.
    - ``asks``: resting sellers; best (lowest) ask is the FIRST key.
  Keeping prices sorted makes best bid/ask and depth queries cheap, while
  inserting or removing a *new* price level is O(log n).
* Each price maps to a :class:`PriceLevel`: an intrusive doubly-linked FIFO
  queue of resting orders, giving time priority within a price.
* A single ``id -> Order`` map lets us locate any resting order in O(1).

Why an intrusive doubly-linked list instead of ``collections.deque``?
    A deque gives O(1) append / popleft but only O(n) removal of an *arbitrary*
    element. Cancels target arbitrary orders and must be O(1) for HFT realism,
    so each :class:`Order` doubles as a list node (it stores ``prev``/``next``
    and a back-reference to its level) and is spliced out in O(1).

This module implements storage only -- there is no matching here. Crossing
orders would create a crossed book; matching lives in ``engine/matching.py``.

A note on prices: prices are plain ``float`` and are assumed to already be
rounded to the instrument's tick size (as real exchange tick data is). The
engine never does price arithmetic, so float *comparison* is safe; a production
system would store integer ticks to remove the assumption entirely.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from sortedcontainers import SortedDict


class Side(Enum):
    """Order side. Buy orders rest as bids; sell orders rest as asks."""

    BUY = 1
    SELL = -1

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


@dataclass
class Order:
    """A single order, resting or incoming.

    ``qty`` is the *remaining* quantity and is mutated in place as the order
    fills. ``prev`` / ``next`` / ``level`` are book-keeping pointers used while
    the order rests inside a :class:`PriceLevel`; they are ``None`` for an order
    that is not currently on the book.
    """

    id: int
    side: Side
    price: float
    qty: float
    timestamp: int
    # Intrusive linked-list pointers (valid only while resting on the book).
    prev: Optional["Order"] = field(default=None, repr=False, compare=False)
    next: Optional["Order"] = field(default=None, repr=False, compare=False)
    level: Optional["PriceLevel"] = field(default=None, repr=False, compare=False)


class PriceLevel:
    """FIFO queue of orders at one price, as an intrusive doubly-linked list.

    ``total_qty`` (sum of resting quantity) and ``count`` are maintained
    incrementally so depth queries are O(1) per level.
    """

    __slots__ = ("price", "head", "tail", "total_qty", "count")

    def __init__(self, price: float) -> None:
        self.price = price
        self.head: Optional[Order] = None
        self.tail: Optional[Order] = None
        self.total_qty: float = 0.0
        self.count: int = 0

    def append(self, order: Order) -> None:
        """Append an order at the back of the queue (loses time priority). O(1)."""
        order.prev = self.tail
        order.next = None
        order.level = self
        if self.tail is not None:
            self.tail.next = order
        else:
            self.head = order
        self.tail = order
        self.total_qty += order.qty
        self.count += 1

    def unlink(self, order: Order) -> None:
        """Splice an order out of the queue. O(1).

        Subtracts the order's *current remaining* ``qty`` from ``total_qty``.
        """
        prev_o, next_o = order.prev, order.next
        if prev_o is not None:
            prev_o.next = next_o
        else:
            self.head = next_o
        if next_o is not None:
            next_o.prev = prev_o
        else:
            self.tail = prev_o
        order.prev = order.next = order.level = None
        self.total_qty -= order.qty
        self.count -= 1

    def is_empty(self) -> bool:
        return self.head is None

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"PriceLevel(price={self.price}, count={self.count}, "
            f"total_qty={self.total_qty})"
        )


class OrderBook:
    """A two-sided limit order book with price-time priority (storage only).

    :class:`~engine.matching.MatchingEngine` owns matching and only ever rests
    the *non-crossing* remainder of an order here via :meth:`add_limit_order`.
    """

    def __init__(self) -> None:
        # price -> PriceLevel, keys sorted ascending on BOTH sides:
        #   best bid = last key (highest price), best ask = first key (lowest).
        self.bids: SortedDict = SortedDict()
        self.asks: SortedDict = SortedDict()
        self.orders: dict[int, Order] = {}

    # -- mutations -------------------------------------------------------
    def add_limit_order(self, order: Order) -> None:
        """Rest an order on its side of the book. O(log n) worst case.

        Does *not* match. Raises ``ValueError`` on a non-positive price/qty or a
        duplicate active id.
        """
        if order.qty <= 0:
            raise ValueError(f"order qty must be positive, got {order.qty}")
        if order.price <= 0:
            raise ValueError(f"order price must be positive, got {order.price}")
        if order.id in self.orders:
            raise ValueError(f"duplicate active order id: {order.id}")
        levels = self.bids if order.side is Side.BUY else self.asks
        level = levels.get(order.price)
        if level is None:
            level = PriceLevel(order.price)
            levels[order.price] = level
        level.append(order)
        self.orders[order.id] = order

    def cancel_order(self, order_id: int) -> Optional[Order]:
        """Remove a resting order by id.

        O(1) amortized (O(log n) only when the price level becomes empty and is
        dropped from the ``SortedDict``). Returns the cancelled order, or
        ``None`` if the id is unknown (already filled, or never existed).
        """
        order = self.orders.pop(order_id, None)
        if order is None:
            return None
        level = order.level
        assert level is not None  # an order in ``self.orders`` always has a level
        price = level.price
        side_is_buy = order.side is Side.BUY
        level.unlink(order)
        if level.is_empty():
            levels = self.bids if side_is_buy else self.asks
            del levels[price]
        return order

    # -- top of book -----------------------------------------------------
    def best_bid(self) -> Optional[float]:
        """Highest bid price, or ``None`` if there are no bids. O(log n)."""
        if not self.bids:
            return None
        return self.bids.peekitem(-1)[0]

    def best_ask(self) -> Optional[float]:
        """Lowest ask price, or ``None`` if there are no asks. O(log n)."""
        if not self.asks:
            return None
        return self.asks.peekitem(0)[0]

    def best_bid_level(self) -> Optional[PriceLevel]:
        if not self.bids:
            return None
        return self.bids.peekitem(-1)[1]

    def best_ask_level(self) -> Optional[PriceLevel]:
        if not self.asks:
            return None
        return self.asks.peekitem(0)[1]

    def mid_price(self) -> Optional[float]:
        """Arithmetic mid of best bid and ask; ``None`` if a side is empty."""
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return None
        return (bb + ba) / 2.0

    def microprice(self) -> Optional[float]:
        """Size-weighted mid: ``(bid*ask_sz + ask*bid_sz) / (bid_sz + ask_sz)``.

        Leans toward the thinner side -- the side more likely to be consumed
        next -- so it is a better short-horizon fair-value estimate than the
        arithmetic mid. ``None`` if a side is empty.
        """
        bl, al = self.best_bid_level(), self.best_ask_level()
        if bl is None or al is None:
            return None
        bid_sz, ask_sz = bl.total_qty, al.total_qty
        denom = bid_sz + ask_sz
        if denom <= 0:
            return None
        return (bl.price * ask_sz + al.price * bid_sz) / denom

    def spread(self) -> Optional[float]:
        """Best ask minus best bid; ``None`` if a side is empty."""
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return None
        return ba - bb

    # -- depth -----------------------------------------------------------
    def depth(self, n_levels: int) -> dict:
        """Top ``n_levels`` on each side as aggregated ``(price, total_qty)``.

        Bids are returned best-first (descending price), asks best-first
        (ascending price). O(n_levels).
        """
        bids: list[tuple[float, float]] = []
        for price in reversed(self.bids):
            if len(bids) >= n_levels:
                break
            bids.append((price, self.bids[price].total_qty))
        asks: list[tuple[float, float]] = []
        for price in self.asks:
            if len(asks) >= n_levels:
                break
            asks.append((price, self.asks[price].total_qty))
        return {"bids": bids, "asks": asks}

    def __len__(self) -> int:
        """Number of resting orders across both sides."""
        return len(self.orders)
