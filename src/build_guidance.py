"""Build MEU guidance artifacts from first-iteration error JSONL files.

This script implements the paper's MEU step at the *dataset level*:
  1) Embed incorrect traces (BGE-M3)
  2) Cluster errors (HDBSCAN)
  3) Score clusters with ERS and select top-K MCRE examples

Expected inputs are the two files produced by `retrieve_data.py` after the first
iteration (MPV stage):
  - pot_error_first.jsonl  (failed MPV after PoT)
  - eot_error_first.jsonl  (failed MPV after EoT)

Outputs (written under --out_dir):
  - pot_mcre.json
  - eot_mcre.json
  - mcre.json (combined)
  - pot_mcre_examples.txt (ready to inject into EOT_ERROR prompt)
  - eot_mcre_examples.txt (ready to inject into POT_ERROR prompt)
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict

from egr.error_analyzer import ErrorAnalyzer, write_json


def _truncate(s: str, max_chars: int) -> str:
    if max_chars <= 0:
        return s
    s = s.strip()
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 20].rstrip() + "\n... [TRUNCATED] ...\n"


def _truncate_examples(mcre: Dict[str, Any], max_chars: int) -> Dict[str, Any]:
    if max_chars <= 0:
        return mcre
    out = dict(mcre)
    out["selected_examples"] = []
    for ex in mcre.get("selected_examples", []):
        ex2 = dict(ex)
        if isinstance(ex2.get("trace"), str):
            ex2["trace"] = _truncate(ex2["trace"], max_chars)
        out["selected_examples"].append(ex2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pot_error_first", type=str, required=True)
    ap.add_argument("--eot_error_first", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--min_cluster_size", type=int, default=3)
    ap.add_argument("--min_samples", type=int, default=None)

    ap.add_argument("--model_name", type=str, default="BAAI/bge-m3")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--batch_size", type=int, default=32)

    ap.add_argument("--alpha", type=float, default=0.4)
    ap.add_argument("--beta", type=float, default=0.4)
    ap.add_argument("--gamma", type=float, default=0.2)

    ap.add_argument(
        "--max_trace_chars",
        type=int,
        default=2500,
        help="Truncate traces in *_examples.txt to limit prompt length (0 disables).",
    )

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    analyzer = ErrorAnalyzer(
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
    )

    pot_errors, eot_errors = analyzer.load_error_records(
        pot_error_first_path=args.pot_error_first,
        eot_error_first_path=args.eot_error_first,
    )

    pot_mcre = analyzer.build_mcre(pot_errors, top_k=args.top_k)
    eot_mcre = analyzer.build_mcre(eot_errors, top_k=args.top_k)

    # Persist JSON artifacts
    write_json(os.path.join(args.out_dir, "pot_mcre.json"), pot_mcre)
    write_json(os.path.join(args.out_dir, "eot_mcre.json"), eot_mcre)
    write_json(
        os.path.join(args.out_dir, "mcre.json"),
        {
            "pot": pot_mcre,
            "eot": eot_mcre,
        },
    )

    # Persist prompt-ready examples
    pot_examples = _truncate_examples(pot_mcre, args.max_trace_chars).get("selected_examples", [])
    eot_examples = _truncate_examples(eot_mcre, args.max_trace_chars).get("selected_examples", [])

    pot_examples_txt = analyzer.format_pot_error_examples(pot_examples)
    eot_examples_txt = analyzer.format_eot_error_examples(eot_examples)

    with open(os.path.join(args.out_dir, "pot_mcre_examples.txt"), "w", encoding="utf-8") as f:
        f.write(pot_examples_txt)
    with open(os.path.join(args.out_dir, "eot_mcre_examples.txt"), "w", encoding="utf-8") as f:
        f.write(eot_examples_txt)

    # Console summary
    print("[MEU] Input counts:")
    print(f"  PoT errors: {len(pot_errors)}")
    print(f"  EoT errors: {len(eot_errors)}")

    print("[MEU] Selected MCRE examples:")
    print(f"  PoT: {len(pot_mcre.get('selected_examples', []))} (noise={pot_mcre.get('noise_count')})")
    print(f"  EoT: {len(eot_mcre.get('selected_examples', []))} (noise={eot_mcre.get('noise_count')})")
    print(f"[MEU] Wrote artifacts to: {args.out_dir}")


if __name__ == "__main__":
    main()
