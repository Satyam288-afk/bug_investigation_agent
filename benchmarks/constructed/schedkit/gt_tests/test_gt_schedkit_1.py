from schedkit import parse_duration
def test_ms_unit():
    assert parse_duration("250ms") == 0.25
    assert parse_duration("1s500ms") == 1.5
