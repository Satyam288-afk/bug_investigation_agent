from tinyconfig import Config
def test_list_index_paths():
    cfg = Config({"servers": [{"host": "a"}, {"host": "b"}]})
    assert cfg.get("servers.1.host") == "b"
