"""Calendar helpers."""
from datetime import date, datetime, timedelta


def is_weekend(d):
    """True for Saturday and Sunday."""
    return d.weekday() >= 5


def business_days_between(start, end):
    """Number of weekdays in the half-open interval [start, end). Negative if end < start."""
    if end < start:
        return -business_days_between(end, start)
    days = (end - start).days
    full_weeks, extra = divmod(days, 7)
    count = full_weeks * 5
    for i in range(extra):
        if not is_weekend(start + timedelta(days=i)):
            count += 1
    return count


def daterange(start, end, step_days=1):
    """Yield dates from start to end inclusive, every ``step_days`` days."""
    if step_days <= 0:
        raise ValueError("step_days must be positive")
    current = start
    while current <= end:
        yield current
        current += timedelta(days=step_days)


def next_occurrence(after, weekday, hour=0, minute=0):
    """Next datetime strictly after ``after`` falling on ``weekday`` (Mon=0) at hour:minute."""
    candidate = after.replace(hour=hour, minute=minute, second=0, microsecond=0)
    days_ahead = (weekday - after.weekday()) % 7
    candidate += timedelta(days=days_ahead)
    if candidate <= after:
        candidate += timedelta(days=7)
    return candidate
