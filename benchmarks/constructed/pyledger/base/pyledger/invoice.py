"""Invoices with line items, discount and tax."""
from dataclasses import dataclass, field
from decimal import Decimal

from .money import Money, to_cents


@dataclass
class LineItem:
    description: str
    unit_price: Money
    quantity: int = 1

    def total(self):
        return self.unit_price * self.quantity


@dataclass
class Invoice:
    currency: str = "USD"
    tax_rate: Decimal = Decimal("0")
    discount: Money = None
    items: list = field(default_factory=list)

    def add(self, description, unit_price, quantity=1):
        price = unit_price if isinstance(unit_price, Money) else Money(unit_price, self.currency)
        self.items.append(LineItem(description, price, quantity))
        return self

    def subtotal(self):
        total = Money.zero(self.currency)
        for item in self.items:
            total = total + item.total()
        return total

    def discounted_subtotal(self):
        sub = self.subtotal()
        if self.discount is None:
            return sub
        if self.discount > sub:
            return Money.zero(self.currency)
        return sub - self.discount

    def tax(self):
        base = self.discounted_subtotal()
        return Money(to_cents(base.amount * Decimal(self.tax_rate)), self.currency)

    def total(self):
        return self.discounted_subtotal() + self.tax()
