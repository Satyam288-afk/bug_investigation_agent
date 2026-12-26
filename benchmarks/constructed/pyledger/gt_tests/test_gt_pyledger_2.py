from decimal import Decimal
from pyledger import Money
def test_half_up_rounding():
    assert Money("2.345").amount == Decimal("2.35")
    assert Money("2.355").amount == Decimal("2.36")
