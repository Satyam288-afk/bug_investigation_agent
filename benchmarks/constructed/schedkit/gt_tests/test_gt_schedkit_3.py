from datetime import datetime
from schedkit import next_occurrence
def test_same_day_later_time():
    assert next_occurrence(datetime(2024, 1, 1, 8), 0, 9) == datetime(2024, 1, 1, 9)
    assert next_occurrence(datetime(2024, 1, 1, 10), 0, 9) == datetime(2024, 1, 8, 9)
