"""Human review queue.

Anything code could not verify (an LLM proposal, a default value that matters, a failed check) becomes a
review item in <out>/review.yaml. A person edits `decision` (accept | reject | value) and reruns; the
pipeline reads decisions back and treats accepted values as source "human".
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class Review:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.items: Dict[str, dict] = {}
        if self.path.exists():
            self.items = {it["id"]: it for it in json.loads(self.path.read_text() or "[]")}

    def add(self, item_id: str, stage: str, question: str, proposed: Any = None, source: str = "default",
            evidence: Optional[dict] = None, blocking: bool = False) -> dict:
        """register (or refresh) an item; an existing decision is kept"""
        old = self.items.get(item_id, {})
        it = {"id": item_id, "stage": stage, "question": question, "proposed": proposed, "source": source,
              "evidence": evidence or {}, "blocking": blocking,
              "decision": old.get("decision"), "value": old.get("value"), "note": old.get("note", "")}
        self.items[item_id] = it
        return it

    def decided(self, item_id: str) -> Optional[dict]:
        it = self.items.get(item_id)
        return it if it and it.get("decision") in ("accept", "reject", "value") else None

    def resolve(self, item_id: str, default: Any = None) -> Any:
        """value to use: human value > accepted proposal > default (the proposal itself until reviewed)"""
        it = self.items.get(item_id)
        if not it:
            return default
        if it.get("decision") == "value":
            return it.get("value")
        if it.get("decision") == "reject":
            return default
        return it.get("proposed", default)

    def open_items(self, blocking_only=False) -> List[dict]:
        return [it for it in self.items.values() if not self.decided(it["id"]) and (it["blocking"] or not blocking_only)]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(sorted(self.items.values(), key=lambda x: x["id"]), ensure_ascii=False, indent=1))
