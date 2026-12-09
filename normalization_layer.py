import hashlib
import importlib
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
# In production, these are required:
# import asyncpg
# from sentence_transformers import SentenceTransformer

_darksnail_debias: Any = None
_darksnail_debias_checked = False


def _get_darksnail_debias() -> Any:
    """Lazily imports optional `darksnail.debias` only when explicitly requested."""
    global _darksnail_debias, _darksnail_debias_checked
    if not _darksnail_debias_checked:
        _darksnail_debias_checked = True
        try:
            _darksnail_debias = importlib.import_module("darksnail.debias")
        except Exception:
            _darksnail_debias = None
    return _darksnail_debias

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')


# ==========================================
# 0. Bridge 2: Pure-NumPy Anisotropic Cone Debiasing
#    (Compatible with DarkSnail AllButTheTopGramHook / darksnail.debias;
#     zero PyTorch requirement.)
# ==========================================
def _mean_off_diagonal_cosine_np(x: np.ndarray, eps: float = 1e-8) -> float:
    """Computes mean off-diagonal pairwise cosine similarity on a 2D (N, D) array."""
    n = int(x.shape[0])
    if n <= 1:
        return 0.0
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    x_unit = np.where(norms > eps, x / np.maximum(norms, eps), 0.0)
    sim = x_unit @ x_unit.T
    off_diag_sum = float(np.sum(sim) - np.trace(sim))
    return off_diag_sum / float(n * (n - 1))


def fit_anisotropic_cone_debias(
    embeddings: Any,
    num_pcs: int = 2,
    power_iter_steps: int = 8,
    eps: float = 1e-8,
) -> Dict[str, Any]:
    """
    Fits All-but-the-Top anisotropic cone debiasing statistics (mu, V_k) on a
    corpus embedding matrix of shape (N, D) (e.g. 384-D all-MiniLM-L6-v2) using
    deterministic power iteration compatible with DarkSnail's AllButTheTopGramHook.

    Persist the returned (mu, V_k) stats and pass them into debias_anisotropic_cone(..., stats=stats)
    so indexed pgvector HNSW embeddings and runtime query vectors share one consistent frame.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D (N, D) embeddings array to fit cone debiasing, got shape {x.shape}")

    n_samples, dim = x.shape
    if n_samples == 0 or dim == 0:
        raise ValueError(f"Cannot fit cone debiasing on empty array with shape {x.shape}")

    raw_mean_cos = _mean_off_diagonal_cosine_np(x, eps=eps)

    mu = np.mean(x, axis=0)  # (D,)
    x_work = x - mu[None, :]

    k_target = max(0, min(int(num_pcs), n_samples - 1, dim))
    pcs: List[np.ndarray] = []

    if n_samples >= 2 and k_target > 0:
        for _ in range(k_target):
            row_norms = np.linalg.norm(x_work, axis=-1)
            max_idx = int(np.argmax(row_norms))
            if float(row_norms[max_idx]) <= eps:
                break

            v = x_work[max_idx] / float(row_norms[max_idx])
            for _ in range(max(1, int(power_iter_steps))):
                v_next = x_work.T @ (x_work @ v)
                v_norm = float(np.linalg.norm(v_next))
                if v_norm <= eps:
                    break
                v = v_next / v_norm

            # Gram-Schmidt re-orthogonalization guarantees orthonormal basis V_k
            for prev in pcs:
                v = v - float(np.dot(v, prev)) * prev
            v_norm = float(np.linalg.norm(v))
            if v_norm <= eps:
                break
            v = v / v_norm

            x_work = x_work - np.outer(x_work @ v, v)
            pcs.append(v)

    v_k = np.stack(pcs, axis=0) if pcs else np.zeros((0, dim), dtype=np.float64)

    norms = np.linalg.norm(x_work, axis=-1, keepdims=True)
    x_sphere = np.where(norms > eps, x_work / np.maximum(norms, eps), 0.0)
    debiased_mean_cos = _mean_off_diagonal_cosine_np(x_sphere, eps=eps)
    sphere_norms = np.linalg.norm(x_sphere, axis=-1)
    nonzero_mask = sphere_norms > eps
    unit_err = float(np.max(np.abs(sphere_norms[nonzero_mask] - 1.0))) if np.any(nonzero_mask) else 0.0
    centroid_norm = float(np.linalg.norm(np.mean(x_sphere, axis=0)))

    return {
        "mu": mu,
        "V_k": v_k,
        "num_pcs": int(v_k.shape[0]),
        "dim": int(dim),
        "power_iter_steps": int(power_iter_steps),
        "eps": float(eps),
        "backend": "numpy",
        "raw_mean_cosine": float(raw_mean_cos),
        "debiased_mean_cosine": float(debiased_mean_cos),
        "unit_sphere_norm_error": float(unit_err),
        "debiased_centroid_norm": float(centroid_norm),
    }


def debias_anisotropic_cone(
    embeddings: Any,
    num_pcs: int = 2,
    power_iter_steps: int = 8,
    stats: Optional[Dict[str, Any]] = None,
    *,
    eps: float = 1e-8,
    prefer_darksnail: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Applies All-but-the-Top anisotropic cone debiasing onto the unit sphere S^{D-1}.

    - Batch mode (`stats=None`): fits `(mu, V_k)` from `embeddings` (shape `(N, D)`).
    - Query / persisted-stats mode (`stats` provided): transforms a single query
      embedding `(D,)` or batch `(N, D)` using the persisted corpus `(mu, V_k)` so
      pgvector HNSW index and query vectors remain aligned.
    - Pure-NumPy by default (no PyTorch dependency); optionally delegates to
      `darksnail.debias` when `prefer_darksnail=True` and installed.
    """
    arr = np.asarray(embeddings, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        x = arr[None, :]
    elif arr.ndim == 2:
        x = arr
    else:
        raise ValueError(f"Expected 1D (D,) or 2D (N, D) embeddings, got shape {arr.shape}")

    if stats is None:
        if is_1d:
            raise ValueError("Persisted `stats` (mu, V_k) is required to debias a single 1D query vector.")
        if prefer_darksnail:
            ds_mod = _get_darksnail_debias()
            ds_fn = getattr(ds_mod, "debias_anisotropic_cone_np", None) if ds_mod is not None else None
            if callable(ds_fn):
                try:
                    out = ds_fn(
                        x,
                        num_pcs=num_pcs,
                        power_iter_steps=power_iter_steps,
                        eps=eps,
                        dtype=np.float64,
                    )
                    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
                        ds_stats = dict(out[1])
                        ds_stats.setdefault("dim", int(x.shape[1]))
                        vk_arr = np.asarray(ds_stats.get("V_k", []), dtype=np.float64)
                        ds_stats.setdefault("num_pcs", int(vk_arr.shape[0]) if vk_arr.ndim == 2 else 0)
                        ds_stats["backend"] = "darksnail.debias"
                        return np.asarray(out[0], dtype=np.float64), ds_stats
                except Exception:
                    pass
        stats = fit_anisotropic_cone_debias(
            x,
            num_pcs=num_pcs,
            power_iter_steps=power_iter_steps,
            eps=eps,
        )

    mu = np.asarray(stats["mu"], dtype=np.float64)
    if mu.ndim == 2 and mu.shape[0] == 1:
        mu = mu[0]
    if x.shape[1] != mu.shape[0]:
        raise ValueError(
            f"Embedding dimension mismatch: got {x.shape[1]}, expected {mu.shape[0]} from cone stats."
        )

    v_k_raw = stats.get("V_k", stats.get("components"))
    if v_k_raw is None:
        v_k = np.zeros((0, mu.shape[0]), dtype=np.float64)
    else:
        v_k = np.asarray(v_k_raw, dtype=np.float64)
        if v_k.ndim == 1:
            v_k = v_k[None, :] if v_k.size > 0 else np.zeros((0, mu.shape[0]), dtype=np.float64)

    eff_eps = float(stats.get("eps", eps))
    x_centered = x - mu[None, :]
    if v_k.shape[0] > 0:
        x_centered = x_centered - (x_centered @ v_k.T) @ v_k

    norms = np.linalg.norm(x_centered, axis=-1, keepdims=True)
    x_sphere = np.where(norms > eff_eps, x_centered / np.maximum(norms, eff_eps), 0.0)

    return (x_sphere[0] if is_1d else x_sphere), stats


def serialize_cone_debias_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Converts cone debiasing stats to a JSON-serializable dict for Postgres/disk persistence."""
    return {
        "mu": np.asarray(stats["mu"], dtype=np.float64).tolist(),
        "V_k": np.asarray(stats["V_k"], dtype=np.float64).tolist(),
        "num_pcs": int(stats.get("num_pcs", 0)),
        "dim": int(stats.get("dim", len(stats["mu"]))),
        "power_iter_steps": int(stats.get("power_iter_steps", 8)),
        "eps": float(stats.get("eps", 1e-8)),
        "backend": str(stats.get("backend", "numpy")),
        "raw_mean_cosine": float(stats.get("raw_mean_cosine", 0.0)),
        "debiased_mean_cosine": float(stats.get("debiased_mean_cosine", 0.0)),
        "unit_sphere_norm_error": float(stats.get("unit_sphere_norm_error", 0.0)),
        "debiased_centroid_norm": float(stats.get("debiased_centroid_norm", 0.0)),
    }


def deserialize_cone_debias_stats(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Restores serialized cone debiasing stats back to NumPy arrays."""
    mu = np.asarray(payload["mu"], dtype=np.float64)
    dim = int(payload.get("dim", mu.shape[0]))
    raw_vk = payload.get("V_k", [])
    v_k = np.asarray(raw_vk, dtype=np.float64) if raw_vk else np.zeros((0, dim), dtype=np.float64)
    if v_k.ndim == 1 and v_k.size == 0:
        v_k = np.zeros((0, dim), dtype=np.float64)
    restored = dict(payload)
    restored["mu"] = mu
    restored["V_k"] = v_k
    restored["dim"] = dim
    restored["num_pcs"] = int(v_k.shape[0])
    return restored


# ==========================================
# 1. The Normalization Schema (PostgreSQL + pgvector)
# ==========================================
POSTGRES_DDL = """
-- 1. Enable pgvector for C-level semantic math
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. The Source of Truth
CREATE TABLE IF NOT EXISTS canonical_entities (
    entity_id UUID PRIMARY KEY,
    entity_type VARCHAR(50) NOT NULL, -- 'institution', 'publication', 'award'
    canonical_name VARCHAR(255) NOT NULL,
    embedding VECTOR(384) -- Dimension size for all-MiniLM-L6-v2 (cone-debiased on S^383)
);
CREATE INDEX IF NOT EXISTS idx_canonical_entities_hnsw
    ON canonical_entities USING hnsw (embedding vector_cosine_ops);
-- Note: For selective `WHERE entity_type = $2` filtered queries on pgvector >= 0.8,
-- set `SET LOCAL hnsw.iterative_scan = relaxed_order;` inside the transaction.

-- 2b. Persisted Anisotropic Cone Debiasing Corpus Stats (mu, V_k)
CREATE TABLE IF NOT EXISTS embedding_debias_stats (
    model_name VARCHAR(128) PRIMARY KEY,
    dim INTEGER NOT NULL,
    num_pcs INTEGER NOT NULL,
    stats_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- 3. The O(1) Alias Dictionary (Fixes the Acronym Trap)
CREATE TABLE IF NOT EXISTS entity_aliases (
    alias_hash UUID PRIMARY KEY, -- MD5 of the raw lowercase string
    raw_string VARCHAR(255) NOT NULL,
    canonical_id UUID NOT NULL REFERENCES canonical_entities(entity_id)
);

-- 4. The Quarantine Queue (Fixes Garbage Growth)
CREATE TABLE IF NOT EXISTS unresolved_entities (
    raw_string VARCHAR(255) PRIMARY KEY,
    entity_type VARCHAR(50) NOT NULL,
    occurrences INTEGER DEFAULT 1,
    first_seen TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);
"""


# ==========================================
# 2. The Execution Engine
# ==========================================
class NormalizationEngine:
    def __init__(
        self,
        similarity_threshold: float = 0.92,
        *,
        num_pcs: int = 2,
        power_iter_steps: int = 8,
        enable_cone_debias: bool = True,
        cone_debias_stats: Optional[Dict[str, Any]] = None,
        encoder: Optional[Callable[[str], Any]] = None,
    ):
        # In production: self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.similarity_threshold = float(similarity_threshold)
        self.num_pcs = int(num_pcs)
        self.power_iter_steps = int(power_iter_steps)
        self.enable_cone_debias = bool(enable_cone_debias)
        self.cone_debias_stats = cone_debias_stats
        self.encoder = encoder
        self._alias_cache: Dict[str, str] = {}
        self._canonical_entities: List[Dict[str, Any]] = []
        self._quarantine: Dict[str, Dict[str, Any]] = {}

    def _hash_string(self, raw_string: str) -> str:
        """Standardizes and hashes the raw string for O(1) lookup."""
        clean_string = raw_string.strip().lower()
        return hashlib.md5(clean_string.encode("utf-8")).hexdigest()

    def fit_cone_debias(self, corpus_embeddings: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Fits corpus (mu, V_k) anisotropic cone debiasing stats on canonical entity
        embeddings (e.g. N x 384) and persists them on the engine for query transforms.
        """
        debiased, stats = debias_anisotropic_cone(
            corpus_embeddings,
            num_pcs=self.num_pcs,
            power_iter_steps=self.power_iter_steps,
            stats=None,
        )
        self.cone_debias_stats = stats
        return debiased, stats

    def preprocess_embedding(self, embedding: Any) -> np.ndarray:
        """
        Applies persisted corpus cone debiasing (when enabled & fitted) to a single
        (D,) or batch (N, D) embedding before pgvector HNSW indexing/querying.
        """
        if self.enable_cone_debias and self.cone_debias_stats is not None:
            transformed, _ = debias_anisotropic_cone(
                embedding,
                num_pcs=self.num_pcs,
                power_iter_steps=self.power_iter_steps,
                stats=self.cone_debias_stats,
            )
            return transformed

        arr = np.asarray(embedding, dtype=np.float64)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return np.where(norms > 1e-8, arr / np.maximum(norms, 1e-8), 0.0)

    def register_canonical_entity(
        self,
        entity_id: str,
        entity_type: str,
        canonical_name: str,
        embedding: Any,
    ) -> np.ndarray:
        """Registers a canonical entity in the local index using preprocessed embeddings."""
        vec = self.preprocess_embedding(embedding)
        self._canonical_entities.append({
            "entity_id": entity_id,
            "entity_type": entity_type,
            "canonical_name": canonical_name,
            "embedding": vec,
        })
        self._alias_cache[self._hash_string(canonical_name)] = entity_id
        return vec

    async def normalize_entity(
        self,
        raw_string: str,
        entity_type: str,
        embedding: Optional[Any] = None,
    ) -> Optional[str]:
        """
        Executes the three-stage resolution pipeline:
        1. O(1) Alias Lookup
        2. Cone-Debiased Vector Semantic Search
        3. Quarantine
        """
        alias_hash = self._hash_string(raw_string)

        logging.info(f"[*] Normalizing: '{raw_string}' ({entity_type})")

        # -----------------------------------------------------
        # STAGE 1: Exact Alias Lookup (The Acronym Fix)
        # -----------------------------------------------------
        canonical_id = self._alias_cache.get(alias_hash)
        if canonical_id:
            logging.info(f"    -> [STAGE 1] Cache Hit. Canonical ID: {canonical_id}")
            return canonical_id

        # -----------------------------------------------------
        # STAGE 2: Semantic Vector Search (Cone-Debiased)
        # -----------------------------------------------------
        logging.info("    -> [STAGE 2] Alias miss. Generating 384D Semantic Vector...")
        query_raw = embedding
        if query_raw is None and self.encoder is not None:
            query_raw = self.encoder(raw_string)

        if query_raw is not None and self._canonical_entities:
            query_vec = self.preprocess_embedding(query_raw)
            best_sim = -1.0
            best_entity: Optional[Dict[str, Any]] = None
            for entity in self._canonical_entities:
                if entity["entity_type"] != entity_type:
                    continue
                sim = float(np.dot(query_vec, entity["embedding"]))
                if sim > best_sim:
                    best_sim = sim
                    best_entity = entity

            if best_entity is not None and best_sim >= self.similarity_threshold:
                matched_id = best_entity["entity_id"]
                matched_name = best_entity["canonical_name"]
                logging.info(
                    f"    -> [STAGE 2] Vector Match Found: '{matched_name}' "
                    f"(Confidence: {best_sim * 100:.2f}%)"
                )
                self._alias_cache[alias_hash] = matched_id
                return matched_id

            # Stage 3: Quarantine miss
            logging.info("    -> [STAGE 3] Confidence below threshold. Routing to Quarantine Queue.")
            entry = self._quarantine.setdefault(
                raw_string,
                {"entity_type": entity_type, "occurrences": 0},
            )
            entry["occurrences"] += 1
            return None

        # Standalone demo fallback when no DB / encoder / canonical index is attached
        mock_similarity = 0.95
        mock_canonical_id = "uuid-for-iowa-writers-workshop"
        mock_canonical_name = "Iowa Writers' Workshop"

        if mock_similarity >= self.similarity_threshold:
            logging.info(
                f"    -> [STAGE 2] Vector Match Found: '{mock_canonical_name}' "
                f"(Confidence: {mock_similarity * 100}%)"
            )
            logging.info(
                f"    -> [CACHE] String '{raw_string}' permanently aliased to '{mock_canonical_name}'."
            )
            return mock_canonical_id

        # -----------------------------------------------------
        # STAGE 3: The Quarantine Queue
        # -----------------------------------------------------
        logging.info("    -> [STAGE 3] Confidence below threshold. Routing to Quarantine Queue.")
        return None


async def main():
    print("=== DEPLOYING NORMALIZATION LAYER ===\n")
    print(POSTGRES_DDL)
    print("--------------------------------------------------\n")

    engine = NormalizationEngine()

    # Simulating the raw output from Llama 3
    raw_llm_outputs = ["Iowa MFA", "University of Iowa Writers Workshop"]

    for raw in raw_llm_outputs:
        canonical_uuid = await engine.normalize_entity(raw, "institution")
        print("---")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())

