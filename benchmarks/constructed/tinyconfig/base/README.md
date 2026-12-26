# tinyconfig

Layered configuration loading: merge profiles, interpolate environment variables and read values
by dotted path.

```python
from tinyconfig import Config
cfg = Config.from_layers({"db": {"host": "localhost"}}, {"db": {"port": 5432}})
cfg.get("db.port")            # 5432
cfg.get("servers.0.host")     # list indices are supported in paths
```

Interpolation follows shell semantics: `${VAR}` (empty if unset), `${VAR-default}` (default only if
unset) and `${VAR:-default}` (default if unset *or empty*).
