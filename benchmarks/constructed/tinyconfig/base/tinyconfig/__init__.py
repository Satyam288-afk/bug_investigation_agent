from .core import Config, ConfigError, deep_merge
from .interpolate import interpolate
from .coerce import coerce_value

__all__ = ["Config", "ConfigError", "deep_merge", "interpolate", "coerce_value"]
__version__ = "0.4.1"
