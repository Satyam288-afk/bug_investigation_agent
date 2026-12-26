import pytest

from userstore import LRUCache, UserStore
from userstore.store import UserNotFound


def test_create_and_get():
    s = UserStore()
    s.create(1, name="ada")
    assert s.get(1)["name"] == "ada"


def test_missing_user():
    with pytest.raises(UserNotFound):
        UserStore().get(42)


def test_delete_invalidates():
    s = UserStore()
    s.create(1, name="ada")
    s.delete(1)
    with pytest.raises(UserNotFound):
        s.get(1)


def test_lru_eviction():
    c = LRUCache(capacity=2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")
    c.put("c", 3)
    assert c.get("b") is None
    assert c.get("a") == 1
