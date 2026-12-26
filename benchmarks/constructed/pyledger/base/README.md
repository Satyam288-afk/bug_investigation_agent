# pyledger

Exact money arithmetic for small invoicing tools.

* `Money` stores amounts as `Decimal` with a currency; arithmetic across currencies raises
  `CurrencyMismatch`.
* Rounding to cents uses ROUND_HALF_UP (commercial rounding).
* `allocate()` splits an amount by ratios without losing or creating cents.
* `Invoice.total()` = (subtotal - discount) + tax, where tax is computed on the discounted subtotal.
