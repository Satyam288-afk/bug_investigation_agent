"""Core configuration object."""
import copy

from .coerce import coerce_value
from .interpolate import interpolate

_MISSING = object()


class ConfigError(KeyError):
    """Raised when a configuration path cannot be resolved."""


def deep_merge(base, override):
    """Return a new dict with ``override`` merged into ``base`` recursively.

    Neither input is modified. Nested dicts are merged; any other value in ``override`` replaces
    the value in ``base``.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _split_path(path):
    if not path:
        raise ConfigError("empty configuration path")
    return path.split(".")


class Config:
    def __init__(self, data=None, environ=None):
        self._data = copy.deepcopy(data) if data else {}
        self._environ = environ

    @classmethod
    def from_layers(cls, *layers, environ=None):
        merged = {}
        for layer in layers:
            merged = deep_merge(merged, layer)
        return cls(merged, environ=environ)

    def as_dict(self):
        return copy.deepcopy(self._data)

    def _resolve(self, path):
        node = self._data
        for segment in _split_path(path):
            if isinstance(node, list):
                try:
                    node = node[int(segment)]
                except (ValueError, IndexError):
                    raise ConfigError(path)
            elif isinstance(node, dict):
                if segment not in node:
                    raise ConfigError(path)
                node = node[segment]
            else:
                raise ConfigError(path)
        return node

    def get(self, path, default=_MISSING, coerce=True):
        try:
            value = self._resolve(path)
        except ConfigError:
            if default is _MISSING:
                raise
            return default
        if isinstance(value, str):
            value = interpolate(value, self._environ)
            if coerce:
                value = coerce_value(value)
        return value

    def set(self, path, value):
        segments = _split_path(path)
        node = self._data
        for segment in segments[:-1]:
            node = node.setdefault(segment, {})
            if not isinstance(node, dict):
                raise ConfigError(path)
        node[segments[-1]] = value

    def with_overrides(self, overrides):
        """Return a new Config with ``overrides`` merged on top; ``self`` is unchanged."""
        return Config(deep_merge(self._data, overrides), environ=self._environ)
