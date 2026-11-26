"""Language-model access for the stages that code cannot fully cover.

Design rule: the LLM only *proposes*; a code check accepts it or the item goes to the review queue.
Every call is cached on disk by a hash of (model, prompt, schema, images) so reruns are free and reproducible.

Backends (project `llm.backend`, default "claude_code"):
  claude_code - the Claude Code CLI on this machine (`claude -p`), headless. Structured output through
                --json-schema; images are passed as file paths the CLI may Read; web lookups use its own
                WebSearch / WebFetch tools. This is the default (user decision 2026-11-26).
  api         - the Anthropic Python SDK (needs ANTHROPIC_API_KEY or an `ant auth` profile).
  off         - no model: ask() returns None, callers fall back to code defaults + a review item.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List, Optional

MODEL = "claude-opus-5-5"
CLAUDE_BIN_CANDIDATES = ["claude", os.path.expanduser("~/.local/bin/claude")]


class LLM:
    def __init__(self, cache_dir: Path, enabled: bool = True, model: str = MODEL, effort: str = "high",
                 backend: str = "claude_code", timeout_s: int = 900, oauth_token_file: str = "", log=print):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model, self.effort, self.timeout_s, self.log = model, effort, timeout_s, log
        self.backend = backend if enabled else "off"
        self.calls = 0
        self.claude = None
        self.client = None
        self.env = dict(os.environ)
        self.env["PATH"] = os.path.expanduser("~/.local/bin") + os.pathsep + self.env.get("PATH", "")
        if oauth_token_file:   # a Claude Code login token file (CLAUDE_CODE_OAUTH_TOKEN), when the CLI itself is not logged in
            tf = Path(oauth_token_file).expanduser()
            if tf.exists():
                self.env["CLAUDE_CODE_OAUTH_TOKEN"] = tf.read_text().strip()
            else:
                self.log(f"[llm] token file {tf} not found; using the CLI's own login")
        if self.backend == "claude_code":
            self.claude = next((b for b in CLAUDE_BIN_CANDIDATES if shutil.which(b)), None)
            if not self.claude:
                self.log("[llm] claude CLI not found; LLM steps fall back to code defaults + review queue")
                self.backend = "off"
        elif self.backend == "api":
            try:
                import anthropic
                self.client = anthropic.Anthropic()
            except Exception as e:
                self.log(f"[llm] Anthropic SDK unavailable ({type(e).__name__}: {e}); LLM off")
                self.backend = "off"

    @property
    def enabled(self) -> bool:
        return self.backend != "off"

    # ------------------------------------------------------------------ core
    def ask(self, system: str, prompt: str, schema: Optional[dict] = None, images: Optional[List[Path]] = None,
            web: bool = False, max_tokens: int = 16000, tag: str = "") -> Optional[Any]:
        """returns parsed JSON (when schema is given) or text; None when unavailable / refused / invalid"""
        key_src = json.dumps({"m": self.model, "s": system, "p": prompt, "schema": schema, "web": web,
                              "img": [_file_hash(p) for p in (images or [])]}, sort_keys=True)
        key = hashlib.sha256(key_src.encode()).hexdigest()[:24]
        cpath = self.cache_dir / f"{tag or 'q'}_{key}.json"
        if cpath.exists():
            return json.loads(cpath.read_text())["answer"]
        if not self.enabled:
            return None
        if self.backend == "claude_code":
            answer = self._ask_cli(system, prompt, schema, images, web, tag)
        else:
            answer = self._ask_api(system, prompt, schema, images, web, max_tokens, tag)
        if answer is None:
            return None
        if schema is not None and not _schema_ok(answer, schema):
            self.log(f"[llm] answer does not match the schema ({tag}); ignored")
            return None
        self.calls += 1
        cpath.write_text(json.dumps({"tag": tag, "model": self.model, "backend": self.backend, "answer": answer},
                                    ensure_ascii=False, indent=1))
        return answer

    def _ask_cli(self, system, prompt, schema, images, web, tag):
        tools = ["Read"] + (["WebSearch", "WebFetch"] if web else [])
        text = prompt
        if images:
            text += "\n\nImages to look at (open each with the Read tool):\n" + "\n".join(str(Path(p).resolve()) for p in images)
        cmd = [self.claude, "-p", text, "--output-format", "json", "--model", self.model,
               "--append-system-prompt", system, "--allowedTools", ",".join(tools)]
        if images:
            for d in sorted({str(Path(p).resolve().parent) for p in images}):
                cmd += ["--add-dir", d]
        if schema is not None:
            cmd += ["--json-schema", json.dumps(schema)]
        with tempfile.TemporaryDirectory(prefix="bmkgen_llm_") as cwd:
            try:
                r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=self.timeout_s, env=self.env)
            except subprocess.TimeoutExpired:
                self.log(f"[llm] claude CLI timed out ({tag})")
                return None
        if r.returncode != 0:
            self.log(f"[llm] claude CLI exit {r.returncode} ({tag}): {r.stderr.strip()[-300:]}")
            return None
        try:
            out = json.loads(r.stdout)
        except json.JSONDecodeError:
            self.log(f"[llm] claude CLI printed non-JSON ({tag})")
            return None
        if out.get("is_error"):
            self.log(f"[llm] claude CLI error ({tag}): {str(out.get('result'))[:300]}")
            return None
        if schema is None:
            return (out.get("result") or "").strip()
        if isinstance(out.get("structured_output"), (dict, list)):
            return out["structured_output"]
        return _first_json(out.get("result") or "")

    def _ask_api(self, system, prompt, schema, images, web, max_tokens, tag):
        import base64
        import anthropic
        content = [{"type": "image", "source": {"type": "base64", "media_type": _mime(p),
                                                "data": base64.standard_b64encode(Path(p).read_bytes()).decode()}}
                   for p in images or []]
        content.append({"type": "text", "text": prompt})
        kw = dict(model=self.model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": content}],
                  thinking={"type": "adaptive"}, output_config={"effort": self.effort})
        if schema is not None:
            kw["output_config"]["format"] = {"type": "json_schema", "schema": schema}
        if web:
            kw["tools"] = [{"type": "web_search_20260209", "name": "web_search", "max_uses": 8},
                           {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 8}]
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
        if msg.stop_reason == "refusal":
            return None
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        return _first_json(text) if schema is not None else text


def _first_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1:] if "\n" in text else text
    for start in range(len(text)):
        if text[start] in "{[":
            try:
                return json.JSONDecoder().raw_decode(text[start:])[0]
            except json.JSONDecodeError:
                continue
    return None


def _schema_ok(v, schema) -> bool:
    """minimal check: type + required keys of the top level (full validation is the caller's code check)"""
    t = schema.get("type")
    if t == "object":
        return isinstance(v, dict) and all(k in v for k in schema.get("required", []))
    if t == "array":
        return isinstance(v, list)
    return True


def _file_hash(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def _mime(p) -> str:
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
        Path(p).suffix.lower(), "image/png")
