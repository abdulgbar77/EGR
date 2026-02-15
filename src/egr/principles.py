"""Natural Language Principles Utilization (NLPU).

This module implements the :
  - Input: a small set of *most consistent & recurrent* incorrect examples (MCRE)
  - Output: a reusable list of concise, general principles to avoid those
    recurrent failure modes in the next iteration.

The implementation intentionally requests JSON output for stable parsing, and
falls back to conservative line-based parsing when needed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from prompts.principles import PRINCIPLES_SYSTEM, PRINCIPLES_TEMPLATE
from utils import get_chat_response


@dataclass
class PrinciplesResult:
    """NLPU output."""

    principles: List[str]
    raw_response: str


_BULLET_RE = re.compile(r"^\s*(?:[-*]|\d+\.|\d+\)|•)\s+")


def _normalize_principle(p: str) -> str:
    p = p.strip()
    p = _BULLET_RE.sub("", p).strip()
    # Remove surrounding quotes.
    p = p.strip('"\'')
    # Collapse whitespace.
    p = re.sub(r"\s+", " ", p).strip()
    # Avoid empty.
    return p


def _parse_principles(text: str) -> List[str]:
    """Parse principles from an LLM response.

    Preferred format: JSON array of strings.
    Fallback: bullet/numbered list.
    """
    t = text.strip()

    # Try JSON array first.
    try:
        obj = json.loads(t)
        if isinstance(obj, list) and all(isinstance(x, str) for x in obj):
            out = [_normalize_principle(x) for x in obj]
            return [x for x in out if x]
    except Exception:
        pass

    # Try to extract JSON from within fenced or surrounding text.
    m = re.search(r"\[[\s\S]*\]", t)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, list) and all(isinstance(x, str) for x in obj):
                out = [_normalize_principle(x) for x in obj]
                return [x for x in out if x]
        except Exception:
            pass

    # Fallback: split lines and keep non-empty.
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    out: List[str] = []
    for ln in lines:
        ln2 = _normalize_principle(ln)
        if ln2 and ln2.lower() not in {"principles", "rules", "guidelines"}:
            out.append(ln2)

    # De-duplicate while preserving order.
    seen = set()
    dedup: List[str] = []
    for p in out:
        key = p.lower()
        if key not in seen:
            seen.add(key)
            dedup.append(p)
    return dedup


def format_principles_for_prompt(principles: List[str]) -> str:
    """Format principles as a compact bullet list for prompt injection."""
    if not principles:
        return "(none)"
    return "\n".join([f"- {p}" for p in principles])


def build_principles(
    args: Any,
    *,
    mcre_examples_text: str,
    api_key: str,
    org_id: Optional[str],
    max_principles: int = 12,
) -> PrinciplesResult:
    """Generate NL principles from MCRE examples.

    Args:
        args: the argparse Namespace used throughout the repo (must contain
              at least `model` and `temperature`).
        mcre_examples_text: prompt-ready MCRE examples (typically from
              outputs/<dataset>/guidance/<iter>/*_mcre_examples.txt).
        api_key: OpenAI API key.
        org_id: OpenAI org id (or None).
        max_principles: soft cap requested from the model.
    """
    prompt = PRINCIPLES_TEMPLATE.format(
        mcre_examples=mcre_examples_text.strip(),
        max_principles=max_principles,
    )
    chat_input = [
        {"role": "system", "content": PRINCIPLES_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    raw = get_chat_response(args, chat_input, api_key, org_id)
    principles = _parse_principles(raw)
    # Respect max_principles if model outputs too many.
    if max_principles > 0 and len(principles) > max_principles:
        principles = principles[:max_principles]
    return PrinciplesResult(principles=principles, raw_response=raw)


def serialize_principles_json(principles: List[str], meta: Optional[Dict[str, Any]] = None) -> str:
    payload: Dict[str, Any] = {"principles": principles}
    if meta:
        payload["meta"] = meta
    return json.dumps(payload, ensure_ascii=False, indent=2)
