"""Split money by ratios without losing cents (largest remainder method)."""
from .money import Money


def allocate(money, ratios):
    """Split ``money`` into parts proportional to ``ratios``.

    The parts always sum exactly to ``money``. Leftover cents are given one at a time to the
    parts with the largest fractional remainders (ties go to the earlier part).
    """
    if not ratios or any(r < 0 for r in ratios) or sum(ratios) == 0:
        raise ValueError("ratios must be non-negative and not all zero")
    total = sum(ratios)
    cents = money.cents
    shares = [cents * r // total for r in ratios]
    remainders = [(cents * r) % total for r in ratios]
    leftover = cents - sum(shares)
    order = sorted(range(len(ratios)), key=lambda i: (-remainders[i], i))
    for i in order[:leftover]:
        shares[i] += 1
    return [Money.from_cents(s, money.currency) for s in shares]
