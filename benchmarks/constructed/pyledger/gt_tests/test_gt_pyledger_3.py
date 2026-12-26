from decimal import Decimal
from pyledger import Invoice, Money
def test_tax_on_discounted_subtotal():
    inv = Invoice(tax_rate=Decimal("0.10"), discount=Money("20.00")).add("a", "50.00", 2)
    assert inv.tax() == Money("8.00")
    assert inv.total() == Money("88.00")
