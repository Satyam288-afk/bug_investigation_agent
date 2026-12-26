import pytest

from tinyconfig import Config, ConfigError, coerce_value, deep_merge, interpolate


def test_merge_layers():
    cfg = Config.from_layers({"db": {"host": "a", "port": 1}}, {"db": {"port": 2}})
    assert cfg.get("db.host") == "a"
    assert cfg.get("db.port") == 2


def test_missing_path():
    with pytest.raises(ConfigError):
        Config({"a": 1}).get("b")
    assert Config({"a": 1}).get("b", default=3) == 3


def test_set_creates_nested():
    cfg = Config()
    cfg.set("a.b.c", 5)
    assert cfg.get("a.b.c") == 5


def test_interpolation_basic():
    assert interpolate("${HOME_DIR}/x", {"HOME_DIR": "/h"}) == "/h/x"
    assert interpolate("${NOPE-dflt}", {}) == "dflt"
    assert interpolate("cost $$5", {}) == "cost $5"


def test_coerce():
    assert coerce_value("true") is True
    assert coerce_value("42") == 42
    assert coerce_value("1.5") == 1.5
    assert coerce_value("hello") == "hello"


def test_get_interpolates():
    cfg = Config({"url": "http://${H}:80"}, environ={"H": "example"})
    assert cfg.get("url") == "http://example:80"


def test_deep_merge_basic():
    assert deep_merge({"a": {"b": 1}}, {"a": {"c": 2}}) == {"a": {"b": 1, "c": 2}}
