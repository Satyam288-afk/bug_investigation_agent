"""Shell-style ${VAR} interpolation."""
import os
import re

_PATTERN = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:(?P<op>:?-)(?P<default>[^}]*))?\}")


def interpolate(text, environ=None):
    """Expand ${VAR}, ${VAR-default} and ${VAR:-default} in ``text``.

    * ``${VAR}``           -> value of VAR, or '' if unset
    * ``${VAR-default}``   -> default only if VAR is unset
    * ``${VAR:-default}``  -> default if VAR is unset or empty
    ``$$`` escapes a literal dollar sign.
    """
    env = os.environ if environ is None else environ
    placeholder = "\x00DOLLAR\x00"
    text = text.replace("$$", placeholder)

    def repl(match):
        name, op, default = match.group("name"), match.group("op"), match.group("default")
        value = env.get(name)
        if op == ":-":
            return value if value else default
        if op == "-":
            return value if value is not None else default
        return value if value is not None else ""

    return _PATTERN.sub(repl, text).replace(placeholder, "$")
