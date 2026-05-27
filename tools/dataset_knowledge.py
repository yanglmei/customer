from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_KB_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "knowledge_base_samples.json"

STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "for",
    "of",
    "in",
    "on",
    "with",
    "is",
    "are",
    "my",
    "i",
    "you",
    "it",
    "this",
    "that",
    "please",
    "can",
    "could",
    "would",
}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9_#-]+", (text or "").lower())
    return {word for word in words if len(word) > 2 and word not in STOPWORDS}


@lru_cache(maxsize=1)
def load_knowledge_base(path: str = str(DEFAULT_KB_PATH)) -> List[Dict[str, Any]]:
    kb_path = Path(path)
    if not kb_path.exists():
        return []
    return json.loads(kb_path.read_text(encoding="utf-8"))


def search_knowledge_base(
    query: str,
    query_type: Optional[str] = None,
    top_k: int = 3,
    path: str = str(DEFAULT_KB_PATH),
) -> List[Dict[str, Any]]:
    records = load_knowledge_base(path)
    query_tokens = _tokens(query)
    if not records or not query_tokens:
        return []

    scored = []
    for record in records:
        if query_type and record.get("query_type") != query_type:
            continue
        candidate_text = " ".join(
            str(record.get(field, ""))
            for field in ("question", "answer", "domain", "intent", "context")
        )
        overlap = len(query_tokens & _tokens(candidate_text))
        if overlap:
            scored.append((overlap, record))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [record for _, record in scored[:top_k]]


def format_knowledge_snippets(records: List[Dict[str, Any]]) -> str:
    if not records:
        return ""

    lines = []
    for index, record in enumerate(records, start=1):
        question = str(record.get("question", "")).strip()
        answer = str(record.get("answer", "")).strip()
        domain = str(record.get("domain", "")).strip()
        intent = str(record.get("intent", "")).strip()
        lines.append(
            f"[{index}] domain={domain}, intent={intent}\n"
            f"Customer question: {question}\n"
            f"Reference answer: {answer}"
        )
    return "\n\n".join(lines)
