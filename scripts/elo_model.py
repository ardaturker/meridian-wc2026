"""
elo_model.py — Elo rating calibration for international football.

K-factors:  World Cup = 60 | Continental = 50 | Qualifiers = 40 | Friendlies = 20
Home adv:   +100 Elo points (neutral venue = no bonus)
Goal mult:  1 + 0.5 * log(1 + |goal_diff|)
"""
import math
import pandas as pd

DEFAULT_ELO = 1500

_TOURNAMENT_K: list[tuple[str, float]] = [
    ("FIFA World Cup",                  60),
    ("Confederations Cup",              50),
    ("Copa América",                    50),
    ("Copa America",                    50),
    ("UEFA Euro",                       50),
    ("Africa Cup of Nations",           50),
    ("Asian Cup",                       50),
    ("CONCACAF Gold Cup",               50),
    ("FIFA World Cup qualification",    40),
    ("UEFA Euro qualification",         40),
    ("Copa América qualification",      40),
    ("Copa America qualification",      40),
    ("African Nations Championship",    40),
    ("Friendly",                        20),
]


def get_k(tournament: str) -> float:
    t_lower = tournament.lower()
    for key, val in _TOURNAMENT_K:
        if key.lower() in t_lower:
            return val
    return 30  # unknown tournament


def expected_result(r_a: float, r_b: float) -> float:
    """Expected score (win probability) for team A vs B."""
    return 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))


def goal_multiplier(home: int, away: int) -> float:
    diff = abs(home - away)
    return 1.0 + 0.5 * math.log(1.0 + diff) if diff > 0 else 1.0


def calibrate_elo(df: pd.DataFrame) -> dict[str, float]:
    """
    Run full Elo calibration over all matches in df (sorted date ascending).
    Returns dict of {team_name: elo_rating} using martj42 dataset team names.
    """
    ratings: dict[str, float] = {}

    for row in df.sort_values("date").itertuples():
        home = row.home_team
        away = row.away_team
        neutral = bool(row.neutral)

        r_h = ratings.get(home, DEFAULT_ELO)
        r_a = ratings.get(away, DEFAULT_ELO)

        r_h_adj = r_h + (0 if neutral else 100)

        k = get_k(str(getattr(row, "tournament", "")))
        gm = goal_multiplier(int(row.home_score), int(row.away_score))

        exp_h = expected_result(r_h_adj, r_a)

        if row.home_score > row.away_score:
            actual = 1.0
        elif row.home_score < row.away_score:
            actual = 0.0
        else:
            actual = 0.5

        delta = k * gm * (actual - exp_h)
        ratings[home] = r_h + delta
        ratings[away] = r_a - delta

    return ratings


def elo_win_draw_loss(r_home: float, r_away: float,
                      neutral: bool = True) -> tuple[float, float, float]:
    """
    Convert Elo ratings to W/D/L probabilities.
    Draw probability modelled as Gaussian bump peaking at 0.25 when teams equal.
    """
    r_home_adj = r_home + (0 if neutral else 100)
    diff = r_home_adj - r_away

    p_win = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
    draw_prob = 0.25 * math.exp(-abs(diff) / 600.0)

    p_home = max(0.0, p_win - draw_prob / 2.0)
    p_away = max(0.0, 1.0 - p_win - draw_prob / 2.0)

    total = p_home + draw_prob + p_away
    return p_home / total, draw_prob / total, p_away / total


def top_teams(ratings: dict[str, float], n: int = 20) -> list[tuple[str, float]]:
    """Return top-n teams by Elo rating."""
    return sorted(ratings.items(), key=lambda x: x[1], reverse=True)[:n]


if __name__ == "__main__":
    from data_loader import load_results
    df = load_results()
    ratings = calibrate_elo(df)
    print("Top 20 Elo ratings:")
    for i, (team, r) in enumerate(top_teams(ratings, 20), 1):
        print(f"  {i:>2}. {team:<30} {r:.0f}")
