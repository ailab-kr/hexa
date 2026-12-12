"""OpenAI `logit_bias`: a {token id: bias} map added to the logits before sampling, checked before any streaming."""
from __future__ import annotations

import math
import re

# the engine-side key of a request; the handler stores the checked map there, for supported APIs
REQUEST_KEY = "_logit_bias"


def normalize(value, vocab_size: int | None = None, *, allow_pairs: bool = False) -> dict[int, float]:
    """The request's `logit_bias` as {token id: bias}; ValueError naming the problem otherwise.  Biases are -100..100
    (-100 bans the token); an empty or absent map is no bias."""
    if value is None:
        return {}
    pairs = allow_pairs and isinstance(value, list)
    if not pairs and not isinstance(value, dict):
        raise ValueError("logit_bias: expected an object mapping token ids to biases")
    out: dict[int, float] = {}
    entries = value if pairs else value.items()
    for entry in entries:
        if pairs and (not isinstance(entry, list) or len(entry) != 2 or type(entry[0]) is not int):
            raise ValueError("logit_bias: expected [integer token id, bias] pairs")
        key, bias = entry
        if type(key) is int:
            token = key
        elif isinstance(key, str) and re.fullmatch(r"[0-9]+", key):
            token = int(key)
        else:
            raise ValueError(f"logit_bias: {key!r} is not a token id (a non-negative whole number)")
        if not 0 <= token <= 2**31 - 1 or (vocab_size is not None and token >= vocab_size):
            raise ValueError(f"logit_bias: token id {token} is outside the model's vocabulary")
        if token in out:
            raise ValueError(f"logit_bias: token id {token} appears twice")
        if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not -100 <= bias <= 100 \
                or not math.isfinite(bias):
            raise ValueError(f"logit_bias: the bias of token {token} must be a number from -100 to 100")
        out[token] = float(bias)
    if vocab_size is not None and sum(b == -100 for b in out.values()) >= vocab_size:
        raise ValueError("logit_bias: it bans every token")
    return out


def engine_key(bias: dict[int, float] | None) -> str:
    """The engine protocol's ` logit_bias=id:value,...` (sorted by id), or nothing.  Only a map with integer ids, as
    `normalize` makes it, is sent: a request body (whose JSON keys are strings) cannot carry one."""
    if not bias or not all(isinstance(i, int) and isinstance(b, float) for i, b in bias.items()):
        return ""
    # Default :g rounds -99.99999 to -100, which the engine treats as a token ban.
    return " logit_bias=" + ",".join(f"{i}:{b:.9g}" for i, b in sorted(bias.items()))


def checked(req: dict, engine) -> dict[int, float]:
    return check_engine(normalize(req.get("logit_bias")), engine)


def check_engine(bias: dict[int, float], engine) -> dict[int, float]:
    """Check the normalized values against the capabilities reported after lazy loading."""
    if not bias:
        return bias
    info = getattr(engine, "info", None)
    started = isinstance(info, dict) and "context" in info
    vocab = info.get("logit_bias") if started else None
    known = isinstance(vocab, int) and vocab > 1
    if known:
        largest = max(bias)
        if largest >= vocab:
            raise ValueError(f"logit_bias: token id {largest} is outside the model's vocabulary")
        if len(bias) == vocab and all(b == -100 for b in bias.values()):
            raise ValueError("logit_bias: it bans every token")
    if started and not known:
        raise ValueError("logit_bias: this engine build cannot apply token biases")
    if getattr(engine, "batch", 0) and not (isinstance(info, dict) and info.get("slot_bias")):
        raise ValueError("logit_bias: not supported beside other slots on this model")
    return bias
