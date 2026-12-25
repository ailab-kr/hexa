"""Validate the request override before it enters the one-line engine protocol."""

SCRIPTS = frozenset(("cjk", "hangul", "kana", "cyrillic", "thai", "arabic", "hebrew", "devanagari"))


def script_filter_key(mode) -> str:
    if mode is None:
        return ""
    if mode in ("auto", "auto-ko", "only-ko", "off", "ban-cjk", "ban-latin"):
        return f" script_filter={mode}"
    if isinstance(mode, str) and mode.startswith("auto+") and len(mode) <= 80:
        names = mode[5:].split("+")
        if len(set(names)) == len(names) and set(names) <= SCRIPTS:
            return f" script_filter={mode}"
    raise ValueError("script_filter: expected off, ban-cjk, ban-latin, auto-ko, only-ko or auto with optional +script names")
