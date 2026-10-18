"""OpenAI-compatible chat client (Groq by default) with backoff and token accounting."""
from __future__ import annotations

import os
import time

from .config import Config


class LLM:
    def __init__(self, cfg: Config, model: str | None = None, client=None):
        self.model = model or cfg.llm.model
        self.temperature = cfg.llm.temperature
        if client is None:
            from openai import OpenAI

            key = os.environ.get(cfg.llm.api_key_env)
            if not key:
                raise RuntimeError(f"{cfg.llm.api_key_env} is not set (put it in .env)")
            client = OpenAI(base_url=cfg.llm.base_url, api_key=key, max_retries=0)
        self.client = client
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

    def reset_usage(self):
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

    def chat(self, messages, tools=None, max_tries: int = 6):
        import openai

        kw = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            kw |= {"tools": tools, "tool_choice": "auto"}
        for i in range(max_tries):
            try:
                resp = self.client.chat.completions.create(**kw)
                break
            except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError) as e:
                if i == max_tries - 1:
                    raise
                wait = _retry_after(e) or min(60, 2 ** (i + 1))
                time.sleep(wait)
        u = getattr(resp, "usage", None)
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
        self.usage["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
        return resp.choices[0].message


def _retry_after(e) -> float | None:
    try:
        return min(120.0, float(e.response.headers.get("retry-after")))
    except Exception:
        return None
