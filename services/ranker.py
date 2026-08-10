"""
app/services/ranker.py

PyTorch Neural Ranking Engine — loads a ~100M parameter ranking model
into VRAM (falls back to CPU when CUDA is unavailable) and exposes an
async `score_candidates()` method that balances Price vs. Merchant Trust
vs. Semantic Relevance into a single Deal Quality Score.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from app.core.config import get_settings
from app.models.schemas import (
    RankedCandidate,
    RankerModelOutput,
    ScrapedCandidate,
    TrustScoreBreakdown,
)

logger = logging.getLogger(__name__)
settings = get_settings()

MODEL_VERSION = "trust-pricing-ranker-v1.0-100m"


class DealQualityRankingModel(nn.Module):
    """
    ~100M parameter feed-forward ranking head over a concatenated feature
    vector of [price_signal, domain_reputation, semantic_relevance,
    sentence-embedding-derived context]. Sized primarily via the embedding
    context projection + deep MLP trunk (width/depth tuned to land near
    100M params for the trunk + projection layers).
    """

    def __init__(self, embed_dim: int = 384, hidden_dim: int = 2048, depth: int = 12):
        super().__init__()
        input_dim = embed_dim + 3  # embedding + [price, reputation, relevance]

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        blocks = []
        for _ in range(depth):
            blocks.append(
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim * 4),
                    nn.GELU(),
                    nn.Linear(hidden_dim * 4, hidden_dim),
                )
            )
        self.blocks = nn.ModuleList(blocks)

        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(features)
        for block in self.blocks:
            x = x + block(x)  # residual trunk
        logits = self.output_head(x).squeeze(-1)
        return torch.sigmoid(logits)


class NeuralRanker:
    """
    Owns the in-VRAM model + sentence embedder. Instantiate once at app
    startup (see app/main.py lifespan) and reuse across requests.
    """

    def __init__(self) -> None:
        requested_device = settings.RANKER_DEVICE
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable — falling back to CPU.")
            requested_device = "cpu"
        self.device = torch.device(requested_device)

        self.model = DealQualityRankingModel(embed_dim=settings.RANKER_EMBED_DIM)
        self._load_weights(settings.RANKER_MODEL_PATH)
        self.model.to(self.device)
        self.model.eval()

        # Lightweight sentence embedder for semantic relevance (query vs title).
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2", device=str(self.device))

        param_count = sum(p.numel() for p in self.model.parameters())
        logger.info(
            "NeuralRanker loaded on %s | trunk params=%.1fM | model_version=%s",
            self.device, param_count / 1e6, MODEL_VERSION,
        )

    def _load_weights(self, path: str) -> None:
        try:
            state_dict = torch.load(path, map_location="cpu")
            self.model.load_state_dict(state_dict)
            logger.info("Loaded ranker weights from %s", path)
        except FileNotFoundError:
            logger.warning(
                "Ranker checkpoint not found at %s — using randomly initialized "
                "weights (fine for smoke-testing, NOT for production scoring).",
                path,
            )
        except Exception as exc:
            logger.error("Failed to load ranker weights from %s: %s", path, exc)
            raise

    async def score_candidates(
        self, query: str, candidates: list[ScrapedCandidate]
    ) -> RankerModelOutput:
        """
        Async entrypoint. CPU/GPU-bound tensor work is offloaded to a
        worker thread so the event loop never blocks (non-blocking rule).
        """
        if not candidates:
            return RankerModelOutput(ranked_candidates=[], inference_latency_ms=0, model_version=MODEL_VERSION)

        started = time.perf_counter()
        ranked = await asyncio.to_thread(self._score_sync, query, candidates)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        return RankerModelOutput(
            ranked_candidates=ranked,
            inference_latency_ms=elapsed_ms,
            model_version=MODEL_VERSION,
        )

    @torch.inference_mode()
    def _score_sync(
        self, query: str, candidates: list[ScrapedCandidate]
    ) -> list[RankedCandidate]:
        price_signals = self._normalize_prices(candidates)
        reputation_signals = [c.domain_signal.reputation_score_raw for c in candidates]
        relevance_signals = self._semantic_relevance(query, candidates)

        query_embedding = self.embedder.encode(query, convert_to_tensor=True, device=self.device)
        query_embedding = query_embedding.unsqueeze(0).repeat(len(candidates), 1)

        feature_scalars = torch.tensor(
            list(zip(price_signals, reputation_signals, relevance_signals)),
            dtype=torch.float32,
            device=self.device,
        )
        features = torch.cat([query_embedding.float(), feature_scalars], dim=1)

        scores = self.model(features).clamp(0.0, 1.0).cpu().tolist()

        ranked: list[RankedCandidate] = []
        for candidate, price_sig, rep_sig, rel_sig, score in zip(
            candidates, price_signals, reputation_signals, relevance_signals, scores
        ):
            breakdown = TrustScoreBreakdown(
                price_signal=round(price_sig, 4),
                domain_reputation=round(rep_sig, 4),
                semantic_relevance=round(rel_sig, 4),
                deal_quality_score=round(score, 4),
            )
            ranked.append(
                RankedCandidate(
                    merchant_name=candidate.merchant_name,
                    source_url=candidate.source_url,
                    price=candidate.raw_price,
                    currency=candidate.currency,
                    stock_status=candidate.stock_status,
                    score=breakdown,
                )
            )

        ranked.sort(key=lambda rc: rc.score.deal_quality_score, reverse=True)
        return ranked

    @staticmethod
    def _normalize_prices(candidates: list[ScrapedCandidate]) -> list[float]:
        """Lower price -> higher signal. Min-max normalized, inverted."""
        prices = [c.raw_price for c in candidates]
        lo, hi = min(prices), max(prices)
        if hi == lo:
            return [1.0 for _ in prices]
        return [1.0 - ((p - lo) / (hi - lo)) for p in prices]

    def _semantic_relevance(self, query: str, candidates: list[ScrapedCandidate]) -> list[float]:
        titles = [c.title for c in candidates]
        query_emb = self.embedder.encode(query, convert_to_tensor=True, device=self.device)
        title_embs = self.embedder.encode(titles, convert_to_tensor=True, device=self.device)
        cos_sim = F.cosine_similarity(query_emb.unsqueeze(0), title_embs, dim=1)
        # Cosine similarity in [-1, 1] -> [0, 1]
        return ((cos_sim + 1.0) / 2.0).clamp(0.0, 1.0).cpu().tolist()


_ranker_singleton: Optional[NeuralRanker] = None


def get_ranker() -> NeuralRanker:
    """FastAPI dependency accessor for the process-wide ranker singleton."""
    if _ranker_singleton is None:
        raise RuntimeError(
            "NeuralRanker not initialized — ensure app startup lifespan "
            "calls init_ranker() before serving requests."
        )
    return _ranker_singleton


def init_ranker() -> NeuralRanker:
    global _ranker_singleton
    if _ranker_singleton is None:
        _ranker_singleton = NeuralRanker()
    return _ranker_singleton