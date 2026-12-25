"""The Dory 2 dialect: ChatML turns, `<tool_call><function=...>` calls and two lengths of thinking. The release's template
asks for the short one with a note after the last user turn (`medium_effort`)."""
from __future__ import annotations

from serve.models.qwen import Qwen, _Renderer
from serve.util.text import IM_END


class _Dory2Renderer(_Renderer):
    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        if kwargs.pop("reasoning_effort", None) == "low":
            kwargs["medium_effort"] = True
        return super().render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)


class Dory2(Qwen):
    name = "dory2"
    stop_texts = (IM_END, "</s>")
    reasoning_close = "\n</think>"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.\n</think>"
    effort_turn = ""
    video_pad = video_marker = ""

    def effort_level(self, level):
        """`low` is the short thinking, every other level the full one."""
        if isinstance(level, int):
            return super().effort_level(level)
        return "low" if level in ("minimal", "low") else "high"

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        if "preserve_reasoning" in out:
            out["truncate_history_thinking"] = not out.pop("preserve_reasoning")
        return out

    def template(self, source):
        return _Dory2Renderer(source)
