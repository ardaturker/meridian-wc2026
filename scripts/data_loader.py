"""
data_loader.py — Download and cache international match results.
Source: martj42/international_results (public domain, 49k+ matches)
"""
import os
import pandas as pd
import requests
from datetime import datetime, timedelta

RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
CACHE_PATH = os.path.join(os.path.dirname(__file__), "../data/raw/results.csv")
CACHE_MAX_AGE_HOURS = 24

# Team name mapping: our display names → martj42 dataset names
# Maps app display names → martj42 dataset names (only where they differ)
TEAM_NAME_MAP = {
    "United States":          "United States",
    "Czechia":                "Czech Republic",
    "Turkey":                 "Turkey",        # FIFA calls them Turkiye; dataset uses Turkey
    "Curaçao":                "Curaçao",
    "Ivory Coast":            "Ivory Coast",
    "Bosnia and Herzegovina": "Bosnia and Herzegovina",
    "South Korea":            "South Korea",
    "DR Congo":               "DR Congo",
    "Cape Verde":             "Cape Verde",
}


def _reverse_map() -> dict[str, str]:
    return {v: k for k, v in TEAM_NAME_MAP.items()}


def to_dataset_name(team: str) -> str:
    """Convert display name to martj42 dataset name."""
    return TEAM_NAME_MAP.get(team, team)


def to_display_name(team: str) -> str:
    """Convert martj42 dataset name to display name."""
    return _reverse_map().get(team, team)


def load_results(min_year: int = 2018, force_refresh: bool = False) -> pd.DataFrame:
    """
    Load international match results, downloading from martj42 if cache is stale.
    Filters to min_year onwards.
    Returns DataFrame with columns:
        date, home_team, away_team, home_score, away_score, tournament, neutral
    """
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)

    needs_download = force_refresh
    if not os.path.exists(CACHE_PATH):
        needs_download = True
    else:
        age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(CACHE_PATH))
        if age > timedelta(hours=CACHE_MAX_AGE_HOURS):
            needs_download = True

    if needs_download:
        print("Downloading match data from martj42/international_results...")
        r = requests.get(RESULTS_URL, timeout=30)
        r.raise_for_status()
        with open(CACHE_PATH, "wb") as f:
            f.write(r.content)
        print(f"Downloaded {len(r.content) // 1024}KB — {CACHE_PATH}")

    df = pd.read_csv(CACHE_PATH, parse_dates=["date"])
    df = df[df["date"].dt.year >= min_year].copy()
    df = df.dropna(subset=["home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].fillna(False).astype(bool)
    df = df.reset_index(drop=True)
    return df


def get_all_teams(df: pd.DataFrame) -> list[str]:
    """Return sorted list of all teams in the dataset (display names)."""
    teams = set(df["home_team"].unique()) | set(df["away_team"].unique())
    return sorted(to_display_name(t) for t in teams)


if __name__ == "__main__":
    df = load_results()
    print(f"Loaded {len(df):,} matches from {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Teams: {len(get_all_teams(df))}")
