"""Language-model access for the stages that code cannot fully cover.

Design rule: the LLM only *proposes*; a code check accepts it or the item goes to the review queue.
Every call is cached on disk by a hash of (model, prompt, schema) so reruns are free and reproducible.
Without credentials or with `llm: off` in the project, `ask()` returns None and callers fall back to code
defaults + a review item.

Uses the official Anthropic SDK (Claude Opus 5.5, adaptive thinking, structured outputs).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

MODEL = "claude-opus-5-5"


class LLM:
    def __init__(self, cache_dir: Path, enabled: bool = True, model: str = MODEL, effort: str = "high", log=print):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.effort = effort
        self.log = log
        self.client = None
        self.enabled = enabled
        self.calls = 0
        if enabled:
            try:
                import anthropic  # noqa: F401
                self.client = anthropic.Anthropic()
            except Exception as e:  # SDK missing or no credentials: run code-only
                self.log(f"[llm] disabled ({type(e).__name__}: {e}); code fallbacks + review queue only")
                self.enabled = False

    # ------------------------------------------------------------------ core
    def ask(self, system: str, prompt: str, schema: Optional[dict] = None, images: Optional[List[Path]] = None,
            web: bool = False, max_tokens: int = 16000, tag: str = "") -> Optional[Any]:
        """returns parsed JSON (when schema is given) or text; None when the LLM is unavailable or refused"""
        key_src = json.dumps({"m": self.model, "s": system, "p": prompt, "schema": schema, "web": web,
                              "img": [_file_hash(p) for p in (images or [])]}, sort_keys=True)
        key = hashlib.sha256(key_src.encode()).hexdigest()[:24]
        cpath = self.cache_dir / f"{tag or 'q'}_{key}.json"
        if cpath.exists():
            return json.loads(cpath.read_text())["answer"]
        if not self.enabled:
            return None
        content: List[dict] = []
        for p in images or []:
            content.append({"type": "image", "source": {"type": "base64", "media_type": _mime(p),
                                                        "data": base64.standard_b64encode(Path(p).read_bytes()).decode()}})
        content.append({"type": "text", "text": prompt})
        kw: Dict[str, Any] = dict(model=self.model, max_tokens=max_tokens, system=system,
                                  messages=[{"role": "user", "content": content}],
                                  thinking={"type": "adaptive"}, output_config={"effort": self.effort})
        if schema is not None:
            kw["output_config"]["format"] = {"type": "json_schema", "schema": schema}
        if web:
            kw["tools"] = [{"type": "web_search_20260209", "name": "web_search", "max_uses": 8},
                           {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 8}]
        import anthropic
        try:
            with self.client.messages.stream(**kw) as stream:
                msg = stream.get_final_message()
        except anthropic.RateLimitError as e:
            self.log(f"[llm] rate limited ({tag}): {e}")
            return None
        except anthropic.APIStatusError as e:
            self.log(f"[llm] API error {e.status_code} ({tag}): {e.message}")
            return None
        except anthropic.APIConnectionError as e:
            self.log(f"[llm] connection error ({tag}): {e}")
            return None
        self.calls += 1
        if msg.stop_reason == "refusal":
            self.log(f"[llm] refused ({tag})")
            return None
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        answer: Any = text
        if schema is not None:
            try:
                answer = json.loads(text)
            except json.JSONDecodeError:
                self.log(f"[llm] bad JSON ({tag})")
                return None
        cpath.write_text(json.dumps({"tag": tag, "model": self.model, "answer": answer}, ensure_ascii=False, indent=1))
        return answer


def _file_hash(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def _mime(p) -> str:
    ext = Path(p).suffix.lower()
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ext, "image/png")


def credentials_present() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
