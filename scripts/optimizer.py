"""
optimizer.py — OJ competition prediction optimizer.

Takes a Dixon-Coles scoreline probability matrix and ranks every possible
prediction (0-0 through 6-6) by expected OJ competition points using the
5/3/2/0 scoring system.
"""
import sys
import os
import numpy as np
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(__file__))
from score_prediction import expected_points, score_prediction

MAX_GOALS = 6


@dataclass
class PredictionOption:
    home: int
    away: int
    expected_oj_pts: float
    p_five: float        # P(exact score or exact draw) = 5 pts
    p_three_draw: float  # P(correct tendency draw)    = 3 pts
    p_three_gd: float    # P(correct tendency + GD)    = 3 pts
    p_two: float         # P(correct tendency)         = 2 pts
    p_zero: float        # P(wrong)                    = 0 pts
    label: str           # "1-0", "0-0", etc.

    @property
    def p_nonzero(self) -> float:
        return 1.0 - self.p_zero

    @property
    def p_five_total(self) -> float:
        return self.p_five

    @property
    def p_three_total(self) -> float:
        return self.p_three_draw + self.p_three_gd


def rank_predictions(matrix: np.ndarray, top_n: int = 10) -> list[PredictionOption]:
    """
    Rank all (0..MAX_GOALS)² predictions by expected OJ points (descending).

    Args:
        matrix: (MAX_GOALS+1) × (MAX_GOALS+1) probability array from dixon_coles
        top_n:  how many top predictions to return

    Returns:
        List of PredictionOption sorted by expected_oj_pts descending.
    """
    size = matrix.shape[0]
    score_probs = {
        (i, j): float(matrix[i, j])
        for i in range(size)
        for j in range(size)
    }

    results: list[PredictionOption] = []

    for ph in range(MAX_GOALS + 1):
        for pa in range(MAX_GOALS + 1):
            ep = expected_points(ph, pa, score_probs)

            p5 = p3d = p3g = p2 = p0 = 0.0

            for (rh, ra), prob in score_probs.items():
                pts, desc = score_prediction(ph, pa, rh, ra)
                d = desc.lower()
                if pts == 5:
                    p5 += prob
                elif pts == 3 and "draw" in d:
                    p3d += prob
                elif pts == 3:
                    p3g += prob
                elif pts == 2:
                    p2 += prob
                else:
                    p0 += prob

            results.append(PredictionOption(
                home=ph, away=pa,
                expected_oj_pts=round(ep, 4),
                p_five=round(p5, 4),
                p_three_draw=round(p3d, 4),
                p_three_gd=round(p3g, 4),
                p_two=round(p2, 4),
                p_zero=round(p0, 4),
                label=f"{ph}-{pa}",
            ))

    results.sort(key=lambda x: x.expected_oj_pts, reverse=True)
    return results[:top_n]


def best_safe(options: list[PredictionOption]) -> PredictionOption:
    """Prediction that minimises the chance of scoring 0 points."""
    return max(options, key=lambda x: x.p_nonzero)


def best_aggressive(options: list[PredictionOption]) -> PredictionOption:
    """Prediction that maximises the chance of scoring 5 points."""
    return max(options, key=lambda x: x.p_five_total)


if __name__ == "__main__":
    import numpy as np
    # Quick smoke test with a uniform-ish matrix
    m = np.ones((7, 7)) / 49
    opts = rank_predictions(m)
    print("Top 5 predictions on uniform matrix:")
    for o in opts[:5]:
        print(f"  {o.label}: {o.expected_oj_pts:.4f} exp pts")
