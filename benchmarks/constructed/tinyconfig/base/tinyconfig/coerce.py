"""Convert configuration strings into Python values."""

_TRUE = {"true", "yes", "on"}
_FALSE = {"false", "no", "off"}


def coerce_value(text):
    """Coerce a string: booleans, integers, floats and ``null``; otherwise return it unchanged.

    Integers with leading zeros (e.g. zip codes such as ``"02134"``) are kept as strings.
    """
    stripped = text.strip()
    lowered = stripped.lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    if lowered in ("null", "none", "~"):
        return None
    if stripped.lstrip("-").isdigit():
        digits = stripped.lstrip("-")
        if len(digits) > 1 and digits.startswith("0"):
            return text
        return int(stripped)
    try:
        return float(stripped)
    except ValueError:
        return text
