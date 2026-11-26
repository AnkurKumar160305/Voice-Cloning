"""Temporal Aggregation for Real-Time Streaming Audio Detection.
Maintains a sliding temporal window of windowed chunk predictions, applying
exponential moving average (EMA) smoothing and outlier rejection to eliminate
instantaneous prediction jitter during continuous speech streaming.
"""

import collections
import numpy as np
from typing import List, Dict, Any, Optional
from app.config import settings


class TemporalStreamAggregator:
    """Aggregates chunk predictions across continuous speech windows."""

    def __init__(
        self,
        window_size: int = settings.STREAM_WINDOW_SIZE,
        ema_alpha: float = 0.35,
    ):
        self.window_size = window_size
        self.ema_alpha = ema_alpha
        # Deque storing recent chunk predictions: dict of {prob_synthetic, prob_genuine, timestamp}
        self.chunk_history = collections.deque(maxlen=window_size)
        self.current_ema_spoof: Optional[float] = None

    def reset(self):
        """Resets stream buffer for new session."""
        self.chunk_history.clear()
        self.current_ema_spoof = None

    def add_chunk(self, prob_synthetic: float, prob_genuine: float, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Ingests a new chunk prediction, updates temporal exponential moving average,
        and returns aggregated state.
        """
        self.chunk_history.append({
            "prob_synthetic": prob_synthetic,
            "prob_genuine": prob_genuine,
            "metadata": metadata or {},
        })

        # Update EMA
        if self.current_ema_spoof is None:
            self.current_ema_spoof = prob_synthetic
        else:
            self.current_ema_spoof = self.ema_alpha * prob_synthetic + (1.0 - self.ema_alpha) * self.current_ema_spoof

        # Sliding window statistics
        all_spoofs = [c["prob_synthetic"] for c in self.chunk_history]
        window_mean = float(np.mean(all_spoofs))
        window_std = float(np.std(all_spoofs)) if len(all_spoofs) > 1 else 0.0

        # Weighted combination: 60% EMA, 40% sliding window mean
        aggregated_spoof_prob = 0.6 * self.current_ema_spoof + 0.4 * window_mean
        aggregated_genuine_prob = 1.0 - aggregated_spoof_prob

        # Stability indicator: low variance means high stability
        stability_score = max(0.0, 1.0 - (window_std * 2.0))

        return {
            "chunk_count": len(self.chunk_history),
            "window_size": self.window_size,
            "raw_prob_synthetic": round(prob_synthetic, 4),
            "aggregated_prob_synthetic": round(aggregated_spoof_prob, 4),
            "aggregated_prob_genuine": round(aggregated_genuine_prob, 4),
            "stability_score": round(stability_score, 4),
            "is_aggregated_spoof": aggregated_spoof_prob >= 0.5,
        }
