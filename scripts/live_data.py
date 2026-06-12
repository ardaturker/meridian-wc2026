"""
live_data.py — Live squad, lineup and injury data from API-Football (api-sports.io).
Free tier: 100 requests/day. Set APIFOOTBALL_KEY env var to enable.
App works fully without it — all functions return safe empty defaults.
"""
import os
import requests
from dataclasses import dataclass, field

API_BASE = "https://v3.football.api-sports.io"
WC2026_LEAGUE_ID = 1
WC2026_SEASON    = 2026

# Display name → API-Football team ID
TEAM_IDS: dict[str, int] = {
    "Spain": 9, "France": 2, "Brazil": 6, "Argentina": 26,
    "Germany": 25, "England": 10, "Portugal": 27, "Netherlands": 1,
    "Belgium": 4, "Uruguay": 14, "United States": 2415, "Mexico": 16,
    "Japan": 15, "South Korea": 149, "Australia": 24, "Morocco": 32,
    "Senegal": 46, "Croatia": 3, "Denmark": 21, "Switzerland": 13,
    "Poland": 24, "Serbia": 14, "Colombia": 20, "Ecuador": 23,
    "Canada": 18, "Chile": 19, "Paraguay": 17, "Turkey": 22,
    "Iran": 29, "Iraq": 41, "Algeria": 35, "Austria": 44,
    "Jordan": 48, "Norway": 41, "Sweden": 11, "Scotland": 1160,
    "Ghana": 22, "Panama": 89, "DR Congo": 111, "Uzbekistan": 63,
    "Haiti": 500, "Qatar": 116, "New Zealand": 80, "South Africa": 55,
    "Cape Verde": 209, "Saudi Arabia": 71, "Ivory Coast": 31,
    "Curaçao": 547, "Egypt": 40, "Czechia": 56,
    "Bosnia and Herzegovina": 91, "Tunisia": 33,
}


@dataclass
class Player:
    number: int
    name: str
    position: str          # GK / DEF / MID / FWD
    injured: bool = False
    injury_type: str = ""


@dataclass
class LiveContext:
    home_squad:   list[Player] = field(default_factory=list)
    away_squad:   list[Player] = field(default_factory=list)
    home_xi:      list[Player] = field(default_factory=list)  # confirmed starting 11
    away_xi:      list[Player] = field(default_factory=list)
    home_injured: list[Player] = field(default_factory=list)
    away_injured: list[Player] = field(default_factory=list)
    home_form:    str = ""
    away_form:    str = ""
    home_strength_adj: float = 1.0
    away_strength_adj: float = 1.0
    lineup_confirmed: bool = False
    available: bool = False
    notes: list[str] = field(default_factory=list)


def _key() -> str:
    return os.environ.get("APIFOOTBALL_KEY", "").strip()


def _h() -> dict:
    return {"x-apisports-key": _key()}


def _get(path: str, params: dict) -> dict | None:
    if not _key():
        return None
    try:
        r = requests.get(f"{API_BASE}{path}", headers=_h(), params=params, timeout=8)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def _pos_short(pos: str) -> str:
    p = pos.upper()
    if "GOAL" in p or p == "G":    return "GK"
    if "DEFEND" in p or p == "D":  return "DEF"
    if "MID" in p or p == "M":     return "MID"
    if "FORWARD" in p or "ATTACK" in p or p == "F": return "FWD"
    return pos[:3].upper()


def _fetch_squad(team_name: str) -> list[Player]:
    tid = TEAM_IDS.get(team_name)
    if not tid:
        return []
    data = _get("/players/squads", {"team": tid})
    if not data:
        return []
    players = []
    for entry in data.get("response", []):
        for p in entry.get("players", []):
            players.append(Player(
                number=p.get("number") or 0,
                name=p.get("name", ""),
                position=_pos_short(p.get("position", "")),
            ))
    return sorted(players, key=lambda x: (
        {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}.get(x.position, 4), x.number
    ))


def _fetch_injuries(team_name: str) -> list[Player]:
    tid = TEAM_IDS.get(team_name)
    if not tid:
        return []
    data = _get("/injuries", {"league": WC2026_LEAGUE_ID, "season": WC2026_SEASON, "team": tid})
    if not data:
        return []
    injured = []
    for entry in data.get("response", []):
        p = entry.get("player", {})
        injured.append(Player(
            number=0,
            name=p.get("name", ""),
            position=_pos_short(p.get("type", "")),
            injured=True,
            injury_type=p.get("reason", "Injury"),
        ))
    return injured


def _fetch_form(team_name: str) -> str:
    tid = TEAM_IDS.get(team_name)
    if not tid:
        return ""
    data = _get("/teams/statistics", {
        "league": WC2026_LEAGUE_ID, "season": WC2026_SEASON, "team": tid
    })
    if not data:
        return ""
    resp = data.get("response", {})
    if not isinstance(resp, dict):
        return ""
    return (resp.get("form") or "")[-5:]


def get_live_context(home_team: str, away_team: str) -> LiveContext:
    if not _key():
        return LiveContext(notes=["API key not set"])

    ctx = LiveContext(available=True)

    # Squads
    ctx.home_squad   = _fetch_squad(home_team)
    ctx.away_squad   = _fetch_squad(away_team)
    ctx.home_injured = _fetch_injuries(home_team)
    ctx.away_injured = _fetch_injuries(away_team)
    ctx.home_form    = _fetch_form(home_team)
    ctx.away_form    = _fetch_form(away_team)

    # Mark injured players in squad
    injured_names_h = {p.name for p in ctx.home_injured}
    injured_names_a = {p.name for p in ctx.away_injured}
    for p in ctx.home_squad:
        if p.name in injured_names_h:
            p.injured = True
    for p in ctx.away_squad:
        if p.name in injured_names_a:
            p.injured = True

    # Strength adjustment
    h_inj = len(ctx.home_injured)
    a_inj = len(ctx.away_injured)
    ctx.home_strength_adj = 0.88 if h_inj >= 5 else (0.93 if h_inj >= 3 else 1.0)
    ctx.away_strength_adj = 0.88 if a_inj >= 5 else (0.93 if a_inj >= 3 else 1.0)

    if h_inj:
        ctx.notes.append(f"{home_team}: {h_inj} injury/suspension(s)")
    if a_inj:
        ctx.notes.append(f"{away_team}: {a_inj} injury/suspension(s)")

    return ctx
