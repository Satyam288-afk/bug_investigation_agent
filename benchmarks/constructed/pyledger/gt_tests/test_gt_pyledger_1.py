from pyledger import Money, allocate
def test_allocate_preserves_total():
    parts = allocate(Money("100.00"), [1, 1, 1])
    assert sum((p.cents for p in parts)) == 10000
    assert parts == [Money("33.34"), Money("33.33"), Money("33.33")]
