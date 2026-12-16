"""
Echo — Vector Steering Layer
Secret sauce: modifies hidden states during inference.

Math (exact, from spec):
  hidden_state = hidden_state + tension_vec * tension_strength
                               + tone_vec * tone_strength
                               + elara_vec * focus_strength

  attention_scores = attention_scores + attention_bias
  attention_bias[token_positions_of_box] += steering_strength  # 2.0 - 5.0

Vectors are difference-of-means at layers 16-20 (default layer 18):
  vec_concept = mean(activations | concept A) - mean(activations | concept B)
  e.g. tension = mean(tense stories) - mean(relaxed stories), 100 pairs each.
  PCA is applied to denoise / rank the direction.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional

STEERING_LAYER = 18
STEERING_LAYERS = (16, 17, 18, 19, 20)
ATTENTION_BIAS_MIN = 2.0
ATTENTION_BIAS_MAX = 5.0


@dataclass
class SteeringVector:
    name: str
    positive_label: str
    negative_label: str
    layer: int = STEERING_LAYER
    vector: np.ndarray = field(default_factory=lambda: np.zeros(4096, dtype=np.float32))
    n_pairs: int = 0

    def apply(self, hidden: np.ndarray, strength: float) -> np.ndarray:
        """hidden: [batch, seq, hidden_dim] or [hidden_dim]. Returns steered copy."""
        return hidden + self.vector * float(strength)

    def neutralize(self, hidden: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """Cancel leaked steering: subtract the same direction."""
        return hidden - self.vector * float(strength)


def difference_of_means(
    pos_acts: np.ndarray, neg_acts: np.ndarray
) -> np.ndarray:
    """pos_acts / neg_acts: [n_examples, hidden_dim] at the steering layer.
    Returns unit-normalised difference vector."""
    vec = pos_acts.mean(axis=0) - neg_acts.mean(axis=0)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.astype(np.float32)


def pca_denoise(vec: np.ndarray, acts: np.ndarray, n_components: int = 1) -> np.ndarray:
    """Project the difference vector onto the top PCA component of the
    activation differences, to remove noise. Falls back to raw vec."""
    try:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=n_components)
        pca.fit(acts)
        comp = pca.components_[0].astype(np.float32)
        # Keep the sign aligned with the original vector
        if float(np.dot(comp, vec)) < 0:
            comp = -comp
        return comp
    except Exception:
        return vec


def build_vector_from_pairs(
    name: str,
    positive_label: str,
    negative_label: str,
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    layer: int = STEERING_LAYER,
) -> SteeringVector:
    vec = difference_of_means(pos_acts, neg_acts)
    diffs = pos_acts - neg_acts
    vec = pca_denoise(vec, diffs)
    return SteeringVector(
        name=name, positive_label=positive_label, negative_label=negative_label,
        layer=layer, vector=vec, n_pairs=len(pos_acts),
    )


class AttentionBox:
    """Word-level focus. A box drawn around e.g. 'Elara' in the UI."""

    def __init__(self, token_positions: List[int], strength: float = 3.0):
        self.token_positions = list(token_positions)
        self.strength = float(np.clip(strength, ATTENTION_BIAS_MIN, ATTENTION_BIAS_MAX))

    def bias_vector(self, seq_len: int) -> np.ndarray:
        bias = np.zeros(seq_len, dtype=np.float32)
        for pos in self.token_positions:
            if 0 <= pos < seq_len:
                bias[pos] += self.strength
        return bias

    def apply_to_scores(self, attention_scores: np.ndarray) -> np.ndarray:
        """attention_scores: [..., seq_len]. Adds bias BEFORE softmax.
        Caller must apply softmax after this."""
        bias = self.bias_vector(attention_scores.shape[-1])
        return attention_scores + bias


@dataclass
class SteeringState:
    """Live 2D plane state. X: Tension (-1) <-> Resolution (+1).
    Y: Tender (-1) <-> Wondrous (+1). Focus: Elara (-1) <-> Narrator (+1)."""
    tension: float = 0.0      # -1.0 .. +1.0, + = tense, - = resolved
    tone: float = 0.0         # -1.0 .. +1.0, + = wondrous, - = tender
    focus: float = -1.0       # -1.0 = Elara, +1.0 = Narrator
    strength: float = 1.0     # global scale
    vectors: Dict[str, SteeringVector] = field(default_factory=dict)

    def combined_delta(self) -> Optional[np.ndarray]:
        """0.3*tension_vec + 0.5*tone_vec + 0.2*elara_vec style combination.
        Returns None when no vectors are loaded (prototype mode)."""
        if not self.vectors:
            return None
        total = None
        terms = [
            ("tension", self.tension),
            ("tone", self.tone),
            ("focus_elara", -self.focus),  # focus=-1 (Elara) => +elara_vec
        ]
        for name, coeff in terms:
            vec = self.vectors.get(name)
            if vec is None or coeff == 0:
                continue
            delta = vec.vector * (coeff * self.strength)
            total = delta if total is None else total + delta
        return total

    def describe(self) -> dict:
        return {
            "tension": self.tension,
            "tone": self.tone,
            "focus": self.focus,
            "focus_label": "Elara" if self.focus < 0 else "Narrator",
            "tension_label": "Tension" if self.tension >= 0 else "Resolution",
            "tone_label": "Wondrous" if self.tone >= 0 else "Tender",
            "strength": self.strength,
            "layer": STEERING_LAYER,
            "formula": "hidden = base + tension_vec*tension + tone_vec*tone + elara_vec*focus",
        }
