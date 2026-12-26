from tinyconfig import interpolate
def test_colon_dash_empty_uses_default():
    assert interpolate("${LOG_LEVEL:-info}", {"LOG_LEVEL": ""}) == "info"
    assert interpolate("${LOG_LEVEL-info}", {"LOG_LEVEL": ""}) == ""
