from decimal import Decimal

import pytest

from pyledger import CurrencyMismatch, Invoice, Money, allocate


def test_money_basics():
    assert Money("1.10") + Money("2.20") == Money("3.30")
    assert Money("5") * 3 == Money("15.00")
    assert Money.from_cents(250).amount == Decimal("2.50")


def test_currency_mismatch_on_sub():
    with pytest.raises(CurrencyMismatch):
        Money("1", "USD") - Money("1", "EUR")


def test_allocate_even():
    parts = allocate(Money("10.00"), [1, 1])
    assert parts == [Money("5.00"), Money("5.00")]


def test_invoice_without_discount():
    inv = Invoice(tax_rate=Decimal("0.10")).add("widget", "10.00", 2)
    assert inv.subtotal() == Money("20.00")
    assert inv.total() == Money("22.00")
