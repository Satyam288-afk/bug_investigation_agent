from datetime import date, datetime

import pytest

from schedkit import business_days_between, daterange, format_duration, next_occurrence, parse_duration


def test_parse_duration_basic():
    assert parse_duration("1h30m") == 5400
    assert parse_duration("2d") == 172800
    with pytest.raises(ValueError):
        parse_duration("abc")


def test_format_duration():
    assert format_duration(3723) == "1h 2m 3s"


def test_business_days_full_week():
    assert business_days_between(date(2024, 1, 1), date(2024, 1, 8)) == 5


def test_daterange_single_day():
    assert list(daterange(date(2024, 1, 1), date(2024, 1, 1))) == [date(2024, 1, 1)]


def test_next_occurrence_later_same_week():
    # Monday 2024-01-01 10:00 -> Wednesday 09:00
    assert next_occurrence(datetime(2024, 1, 1, 10), 2, 9) == datetime(2024, 1, 3, 9)
