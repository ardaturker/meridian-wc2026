"""
OJ Betting — Score prediction utilities.
Core functions for scoring predictions and calculating expected points.
"""


def score_prediction(pred_home: int, pred_away: int, result_home: int, result_away: int) -> tuple[int, str]:
    """
    Score a single prediction against the actual result.
    Returns (points, description).
    """
    ph, pa = pred_home, pred_away
    rh, ra = result_home, result_away

    # Exact result
    if ph == rh and pa == ra:
        return 5, "Exact result"

    pred_draw = ph == pa
    result_draw = rh == ra

    # Both draw (but different score)
    if pred_draw and result_draw:
        return 3, "Correct tendency draw"

    pred_diff = ph - pa
    result_diff = rh - ra

    def sign(x: int) -> int:
        return 1 if x > 0 else (-1 if x < 0 else 0)

    if sign(pred_diff) == sign(result_diff):
        if pred_diff == result_diff:
            return 3, "Correct tendency + goal difference"
        return 2, "Correct tendency"

    return 0, "Wrong tendency"


def expected_points(pred_home: int, pred_away: int, score_probs: dict[tuple[int, int], float]) -> float:
    """
    Calculate expected points for a given prediction over a probability distribution of scorelines.

    Args:
        pred_home: predicted home goals
        pred_away: predicted away goals
        score_probs: dict of {(home_goals, away_goals): probability}

    Returns:
        Expected points (float)
    """
    total = 0.0
    for (rh, ra), prob in score_probs.items():
        pts, _ = score_prediction(pred_home, pred_away, rh, ra)
        total += pts * prob
    return total


def best_prediction(score_probs: dict[tuple[int, int], float], max_goals: int = 6) -> tuple[int, int, float]:
    """
    Find the prediction with highest expected points given a score probability distribution.

    Returns:
        (best_home, best_away, expected_points)
    """
    best = (-1, -1, -1.0)
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            ep = expected_points(h, a, score_probs)
            if ep > best[2]:
                best = (h, a, ep)
    return best


# Quick test
if __name__ == "__main__":
    cases = [
        (3, 1, 3, 1, 5, "Exact result"),
        (0, 1, 0, 3, 2, "Correct tendency"),
        (2, 1, 1, 0, 3, "Correct tendency + goal difference"),
        (1, 1, 1, 1, 5, "Exact draw"),
        (3, 3, 2, 2, 3, "Correct tendency draw"),
        (1, 0, 0, 1, 0, "Wrong tendency"),
    ]
    print("Score prediction unit tests:")
    for ph, pa, rh, ra, expected_pts, label in cases:
        pts, desc = score_prediction(ph, pa, rh, ra)
        status = "PASS" if pts == expected_pts else "FAIL"
        print(f"  [{status}] {ph}:{pa} vs {rh}:{ra} → {pts} pts ({desc}) — expected {label}")
