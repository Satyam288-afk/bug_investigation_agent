from tinyconfig import Config
def test_later_layers_win():
    cfg = Config.from_layers({"db": {"port": 5432, "host": "h"}}, {"db": {"port": 6543}})
    assert cfg.get("db.port") == 6543
    assert cfg.get("db.host") == "h"
