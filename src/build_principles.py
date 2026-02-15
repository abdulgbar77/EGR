"""Build NLPU principles from MEU-selected MCRE examples.

This script runs once per iteration after `build_guidance.py`.

Inputs:
  - Directory containing `pot_mcre_examples.txt` and `eot_mcre_examples.txt`
    (produced by `src/build_guidance.py`).

Outputs (under --out_dir):
  - pot_principles.json / pot_principles.txt
  - eot_principles.json / eot_principles.txt
  - principles.json (combined)

Rationale:
  - `pot_*` artifacts are derived from *PoT error MCRE* and are intended to guide
    the next iteration when generating *equations* (EoT) after a PoT failure.
  - `eot_*` artifacts are derived from *EoT error MCRE* and are intended to guide
    the next iteration when generating *code* (PoT) after an EoT failure.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Optional

from egr.principles import (
    build_principles,
    format_principles_for_prompt,
    serialize_principles_json,
)


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _optional(s: str) -> Optional[str]:
    s2 = (s or "").strip()
    return s2 if s2 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guidance_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    # LLM config (match repo conventions)
    ap.add_argument("--model", default="gpt-4o-mini", type=str)
    ap.add_argument("--temperature", default=0.0, type=float)
    ap.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY", ""), type=str)
    ap.add_argument("--org_id", default=os.environ.get("OPENAI_ORG_ID", ""), type=str)

    ap.add_argument("--max_principles", default=12, type=int)

    args = ap.parse_args()

    if not args.api_key:
        raise SystemExit(
            "Missing API key. Provide --api_key or set OPENAI_API_KEY in the environment."
        )

    os.makedirs(args.out_dir, exist_ok=True)

    pot_mcre_path = os.path.join(args.guidance_dir, "pot_mcre_examples.txt")
    eot_mcre_path = os.path.join(args.guidance_dir, "eot_mcre_examples.txt")

    if not os.path.exists(pot_mcre_path):
        raise SystemExit(f"Missing file: {pot_mcre_path}")
    if not os.path.exists(eot_mcre_path):
        raise SystemExit(f"Missing file: {eot_mcre_path}")

    pot_mcre_examples = _read_text(pot_mcre_path)
    eot_mcre_examples = _read_text(eot_mcre_path)

    org_id = _optional(args.org_id)

    # Build principles from PoT error MCRE (to guide EoT next iteration)
    pot_res = build_principles(
        args,
        mcre_examples_text=pot_mcre_examples,
        api_key=args.api_key,
        org_id=org_id,
        max_principles=args.max_principles,
    )
    pot_principles_txt = format_principles_for_prompt(pot_res.principles)

    _write_text(os.path.join(args.out_dir, "pot_principles.txt"), pot_principles_txt + "\n")
    _write_text(
        os.path.join(args.out_dir, "pot_principles.json"),
        serialize_principles_json(
            pot_res.principles,
            meta={"source": "pot_mcre_examples.txt", "model": args.model},
        )
        + "\n",
    )

    # Build principles from EoT error MCRE (to guide PoT next iteration)
    eot_res = build_principles(
        args,
        mcre_examples_text=eot_mcre_examples,
        api_key=args.api_key,
        org_id=org_id,
        max_principles=args.max_principles,
    )
    eot_principles_txt = format_principles_for_prompt(eot_res.principles)

    _write_text(os.path.join(args.out_dir, "eot_principles.txt"), eot_principles_txt + "\n")
    _write_text(
        os.path.join(args.out_dir, "eot_principles.json"),
        serialize_principles_json(
            eot_res.principles,
            meta={"source": "eot_mcre_examples.txt", "model": args.model},
        )
        + "\n",
    )

    _write_text(
        os.path.join(args.out_dir, "principles.json"),
        json.dumps(
            {
                "pot_principles": pot_res.principles,
                "eot_principles": eot_res.principles,
                "meta": {"model": args.model},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )

    print("[NLPU] Wrote principles to:", args.out_dir)
    print(f"  pot_principles: {len(pot_res.principles)}")
    print(f"  eot_principles: {len(eot_res.principles)}")


if __name__ == "__main__":
    main()
