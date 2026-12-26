"""Money value object."""
from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


class CurrencyMismatch(ValueError):
    pass


def to_cents(value):
    """Round a Decimal to cents using commercial rounding (half up)."""
    return Decimal(value).quantize(CENT, rounding=ROUND_HALF_UP)


class Money:
    __slots__ = ("amount", "currency")

    def __init__(self, amount, currency="USD"):
        if isinstance(amount, float):
            amount = repr(amount)
        self.amount = to_cents(Decimal(amount))
        self.currency = currency.upper()

    def _check(self, other):
        if not isinstance(other, Money):
            raise TypeError(f"expected Money, got {type(other).__name__}")
        if other.currency != self.currency:
            raise CurrencyMismatch(f"{self.currency} != {other.currency}")

    def __add__(self, other):
        self._check(other)
        return Money(self.amount + other.amount, self.currency)

    def __sub__(self, other):
        self._check(other)
        return Money(self.amount - other.amount, self.currency)

    def __mul__(self, factor):
        if isinstance(factor, Money):
            raise TypeError("cannot multiply Money by Money")
        return Money(self.amount * Decimal(str(factor)), self.currency)

    __rmul__ = __mul__

    def __neg__(self):
        return Money(-self.amount, self.currency)

    def __eq__(self, other):
        return isinstance(other, Money) and (self.amount, self.currency) == (other.amount, other.currency)

    def __hash__(self):
        return hash((self.amount, self.currency))

    def __lt__(self, other):
        self._check(other)
        return self.amount < other.amount

    def __repr__(self):
        return f"Money('{self.amount}', '{self.currency}')"

    @property
    def cents(self):
        return int(self.amount * 100)

    @classmethod
    def from_cents(cls, cents, currency="USD"):
        return cls(Decimal(cents) / 100, currency)

    @classmethod
    def zero(cls, currency="USD"):
        return cls(0, currency)
