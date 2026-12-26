from tinyconfig import Config, coerce_value
def test_leading_zero_kept():
    assert coerce_value("02134") == "02134"
    assert Config({"zip": "02134"}).get("zip") == "02134"
    assert coerce_value("0") == 0
