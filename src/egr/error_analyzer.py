import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ErrorRecord:
    """A minimally-normalized error record extracted from a JSONL line."""

    method: str  # "pot" or "eot"
    qid: Any
    question: str
    gold_answer: Optional[float]
    trace: str
    pred_answer: Optional[float]
    raw: Dict[str, Any]


@dataclass(frozen=True)
class ClusterStats:
    cluster_id: int
    ers: float
    size: int
    frequency: float
    cohesion: float
    dispersion: float
    representative_index: int
    member_indices: List[int]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        if isinstance(x, (float, int)):
            # Handle NaN
            if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
                return None
            return float(x)
        # Some jsonl lines may contain "NaN" as a string
        if isinstance(x, str):
            x = x.strip()
            if x.lower() in {"nan", "null", "none", ""}:
                return None
            return float(x)
    except Exception:
        return None
    return None


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Python's json module accepts NaN/Infinity by default (allow_nan=True).
            items.append(json.loads(line))
    return items


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm = np.maximum(norm, eps)
    return x / norm


class ErrorAnalyzer:
    """Implements MEU mining: embed -> cluster -> ERS -> select representatives.

    Notes:
      - Uses BGE-M3 embeddings by default (SentenceTransformers).
      - Uses HDBSCAN for clustering on normalized embeddings.
      - Computes ERS (Error Reliability Score) as:
          ERS = alpha * frequency + beta * cohesion - gamma * dispersion
        with defaults alpha=0.4, beta=0.4, gamma=0.2.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: Optional[str] = None,
        batch_size: int = 32,
        min_cluster_size: int = 3,
        min_samples: Optional[int] = None,
        alpha: float = 0.4,
        beta: float = 0.4,
        gamma: float = 0.2,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self._embedder = None

    # -------------------------
    # Public API
    # -------------------------
    def load_error_records(self, pot_error_first_path: str, eot_error_first_path: str) -> Tuple[List[ErrorRecord], List[ErrorRecord]]:
        """Load and normalize error_first JSONLs.

        Returns:
            (pot_errors, eot_errors)
        """

        pot_raw = _read_jsonl(pot_error_first_path)
        eot_raw = _read_jsonl(eot_error_first_path)

        pot_errors = [self._to_error_record(item, method="pot") for item in pot_raw]
        pot_errors = [x for x in pot_errors if x is not None]  # type: ignore

        eot_errors = [self._to_error_record(item, method="eot") for item in eot_raw]
        eot_errors = [x for x in eot_errors if x is not None]  # type: ignore

        return pot_errors, eot_errors

    def build_mcre(
        self,
        errors: Sequence[ErrorRecord],
        top_k: int = 5,
        return_all_clusters: bool = True,
    ) -> Dict[str, Any]:
        """Compute MCRE (most consistent & recurrent errors) for one method."""

        if len(errors) == 0:
            return {
                "created_at": _utc_now_iso(),
                "config": self._config_dict(top_k=top_k),
                "total_errors": 0,
                "clusters": [],
                "selected_examples": [],
                "noise_count": 0,
            }

        texts = [self._embedding_text(e) for e in errors]
        emb = self._embed(texts)
        emb = _l2_normalize(emb.astype(np.float32))

        labels = self._cluster(emb)

        stats, noise_count = self._compute_cluster_stats(emb, labels)
        selected = self._select_top_clusters(stats, top_k=top_k)

        # Fallback: if HDBSCAN finds no non-noise clusters, select a small set of
        # individual errors so downstream prompts are still populated.
        if len(selected) == 0 and len(errors) > 0:
            n = len(errors)
            k = min(top_k, n)
            fallback = []
            for i in range(k):
                # Treat each chosen sample as its own pseudo-cluster.
                fallback.append(
                    ClusterStats(
                        cluster_id=-(i + 1),
                        ers=float(self.alpha * (1.0 / n)),
                        size=1,
                        frequency=float(1.0 / n),
                        cohesion=1.0,
                        dispersion=0.0,
                        representative_index=i,
                        member_indices=[i],
                    )
                )
            selected = fallback

        clusters_out = []
        for st in (stats if return_all_clusters else selected):
            rep = errors[st.representative_index]
            clusters_out.append(
                {
                    "cluster_id": st.cluster_id,
                    "ers": float(st.ers),
                    "size": int(st.size),
                    "frequency": float(st.frequency),
                    "cohesion": float(st.cohesion),
                    "dispersion": float(st.dispersion),
                    "representative": self._record_to_json(rep),
                    "members": [self._record_to_json(errors[i], minimal=True) for i in st.member_indices],
                }
            )

        selected_examples = [self._record_to_json(errors[st.representative_index]) for st in selected]

        return {
            "created_at": _utc_now_iso(),
            "config": self._config_dict(top_k=top_k),
            "total_errors": len(errors),
            "clusters": clusters_out,
            "selected_examples": selected_examples,
            "noise_count": int(noise_count),
        }

    # -------------------------
    # Formatting helpers
    # -------------------------
    @staticmethod
    def format_pot_error_examples(examples: Sequence[Dict[str, Any]]) -> str:
        """Format PoT error examples for use in the EoT error prompt."""
        blocks = []
        for ex in examples:
            q = ex.get("question", "")
            trace = ex.get("trace", "")
            blocks.append(f"\n\nQuestion: {q}\nThis is an error programming process: ‘{trace}’\n")
        return "".join(blocks).strip() + "\n"

    @staticmethod
    def format_eot_error_examples(examples: Sequence[Dict[str, Any]]) -> str:
        """Format EoT error examples for use in the PoT error prompt."""
        blocks = []
        for ex in examples:
            q = ex.get("question", "")
            trace = ex.get("trace", "")
            blocks.append(f"\n\nQuestion: {q}\nError formula reasoning process: ‘{trace}’\n")
        return "".join(blocks).strip() + "\n"

    # -------------------------
    # Internals
    # -------------------------
    def _config_dict(self, top_k: int) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "device": self.device,
            "batch_size": self.batch_size,
            "min_cluster_size": self.min_cluster_size,
            "min_samples": self.min_samples,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
            "top_k": top_k,
        }

    def _to_error_record(self, item: Dict[str, Any], method: str) -> Optional[ErrorRecord]:
        qid = item.get("id")
        question = item.get("inst/question")
        gold = _safe_float(item.get("inst/gold_answer"))

        if not isinstance(question, str) or not question.strip():
            return None

        if method == "pot":
            trace = item.get("reason/pot")
            pred = _safe_float(item.get("reason/pot/ans"))
        elif method == "eot":
            # Prefer the original reasoning text; fall back to joined equations.
            trace = item.get("reason/eot")
            if not trace:
                eqs = item.get("reason/eot/equations")
                if isinstance(eqs, list):
                    trace = "\n".join(str(x) for x in eqs)
            pred = _safe_float(item.get("reason/eot/ans"))
        else:
            raise ValueError(f"Unknown method: {method}")

        if not isinstance(trace, str) or not trace.strip():
            return None

        return ErrorRecord(
            method=method,
            qid=qid,
            question=question,
            gold_answer=gold,
            trace=trace,
            pred_answer=pred,
            raw=item,
        )

    @staticmethod
    def _embedding_text(err: ErrorRecord) -> str:
        # Cluster by error *style*, not by the question statement alone.
        # Include the question lightly to preserve context while emphasizing the trace.
        return f"Method: {err.method}\nQuestion: {err.question}\nTrace:\n{err.trace}"

    def _ensure_embedder(self):
        if self._embedder is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as e:
            raise ImportError(
                "Missing dependency 'sentence-transformers'. Install it (and its dependencies) "
                "to run MEU embedding with BGE-M3."
            ) from e

        kwargs = {}
        if self.device is not None:
            kwargs["device"] = self.device
        self._embedder = SentenceTransformer(self.model_name, **kwargs)

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_embedder()
        # normalize_embeddings=False here; we normalize explicitly.
        emb = self._embedder.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        if emb.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got shape {emb.shape}")
        return emb

    def _cluster(self, embeddings: np.ndarray) -> np.ndarray:
        try:
            import hdbscan
        except Exception as e:
            raise ImportError(
                "Missing dependency 'hdbscan'. Install it to run MEU clustering (paper uses HDBSCAN)."
            ) from e

        # With L2-normalized embeddings, Euclidean distance is monotonic w.r.t cosine distance.
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric="euclidean",
        )
        labels = clusterer.fit_predict(embeddings)
        return labels

    def _compute_cluster_stats(self, emb: np.ndarray, labels: np.ndarray) -> Tuple[List[ClusterStats], int]:
        n = len(labels)
        unique = sorted(set(int(x) for x in labels if int(x) >= 0))
        noise_count = int(np.sum(labels < 0))

        stats: List[ClusterStats] = []
        if n == 0:
            return stats, noise_count

        for cid in unique:
            idxs = np.where(labels == cid)[0]
            if len(idxs) == 0:
                continue

            cluster_emb = emb[idxs]
            centroid = cluster_emb.mean(axis=0)
            centroid = centroid / max(np.linalg.norm(centroid), 1e-12)

            # Cosine similarity because all are normalized.
            sims = cluster_emb @ centroid
            # Map [-1,1] -> [0,1] for interpretability / normalization.
            sims01 = np.clip((sims + 1.0) / 2.0, 0.0, 1.0)
            cohesion = float(np.mean(sims01))

            # Dispersion: mean cosine distance to centroid, normalized to [0,1]
            # cosine_distance = 1 - cosine_similarity in [-1,1] => [0,2]
            dispersion = float(np.mean((1.0 - sims) / 2.0))
            dispersion = float(np.clip(dispersion, 0.0, 1.0))

            frequency = float(len(idxs) / n)
            frequency = float(np.clip(frequency, 0.0, 1.0))

            ers = self.alpha * frequency + self.beta * cohesion - self.gamma * dispersion

            # Representative: medoid via max similarity to centroid.
            rep_local = int(np.argmax(sims))
            rep_idx = int(idxs[rep_local])

            stats.append(
                ClusterStats(
                    cluster_id=int(cid),
                    ers=float(ers),
                    size=int(len(idxs)),
                    frequency=float(frequency),
                    cohesion=float(cohesion),
                    dispersion=float(dispersion),
                    representative_index=rep_idx,
                    member_indices=[int(i) for i in idxs.tolist()],
                )
            )

        # Sort clusters by ERS (desc), then size (desc)
        stats.sort(key=lambda s: (s.ers, s.size), reverse=True)
        return stats, noise_count

    @staticmethod
    def _select_top_clusters(stats: Sequence[ClusterStats], top_k: int) -> List[ClusterStats]:
        if top_k <= 0:
            return []
        return list(stats[: min(top_k, len(stats))])

    @staticmethod
    def _record_to_json(err: ErrorRecord, minimal: bool = False) -> Dict[str, Any]:
        base = {
            "method": err.method,
            "id": err.qid,
            "question": err.question,
        }
        if minimal:
            return base
        base.update(
            {
                "gold_answer": err.gold_answer,
                "pred_answer": err.pred_answer,
                "trace": err.trace,
                "flags": {
                    "think": err.raw.get(f"think/check/{err.method}/flag"),
                    "process": err.raw.get(f"check/process/{err.method}/flag"),
                    "answer": err.raw.get(f"check/answer/{err.method}/flag"),
                    "final": err.raw.get(f"check/final/{err.method}/flag"),
                },
            }
        )
        return base


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
