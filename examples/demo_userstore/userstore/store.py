"""User records backed by a dict 'database' with a read-through cache."""
from .cache import LRUCache


class UserNotFound(KeyError):
    pass


class UserStore:
    def __init__(self, db=None, cache=None):
        self._db = db if db is not None else {}
        self._cache = cache if cache is not None else LRUCache(capacity=64)

    def create(self, user_id, **fields):
        if user_id in self._db:
            raise ValueError(f"user {user_id} exists")
        self._db[user_id] = dict(fields, id=user_id)
        return self.get(user_id)

    def get(self, user_id):
        cached = self._cache.get(user_id)
        if cached is not None:
            return dict(cached)
        record = self._db.get(user_id)
        if record is None:
            raise UserNotFound(user_id)
        self._cache.put(user_id, dict(record))
        return dict(record)

    def update(self, user_id, **fields):
        if user_id not in self._db:
            raise UserNotFound(user_id)
        record = dict(self._db[user_id])
        record.update(fields)
        self._db[user_id] = record
        return dict(record)

    def delete(self, user_id):
        self._db.pop(user_id, None)
        self._cache.invalidate(user_id)
