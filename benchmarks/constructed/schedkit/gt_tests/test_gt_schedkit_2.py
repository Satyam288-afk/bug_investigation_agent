from datetime import date
from schedkit import business_days_between, is_weekend
def test_friday_is_business_day():
    assert business_days_between(date(2024, 1, 5), date(2024, 1, 6)) == 1
    assert not is_weekend(date(2024, 1, 5))
    assert is_weekend(date(2024, 1, 6))
