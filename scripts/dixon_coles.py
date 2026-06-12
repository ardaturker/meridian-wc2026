"""
dixon_coles.py — Dixon-Coles bivariate Poisson model for football score prediction.

Reference: Dixon & Coles (1997) "Modelling Association Football Scores and
           Inefficiencies in the Football Betting Market"

Model:
  Home goals ~ Poisson(λ)  where λ = alpha_home * beta_away * gamma  (home advantage)
  Away goals ~ Poisson(μ)  where μ = alpha_away * beta_home
  alpha_i = attack strength of team i
  beta_i  = defense weakness of team i (higher = leakier defense)
  gamma   = home advantage multiplier (~1.3)
  rho     = tau correction parameter (~-0.1)

Tau correction τ(x, y, λ, μ, ρ) adjusts low-scoring cell probabilities:
  (0,0): (1 - λμρ)
  (1,0): (1 + μρ)
  (0,1): (1 + λρ)
  (1,1): (1 - ρ)
  else:   1

Time-decay weight: exp(-PHI * days_ago), half-life ~1 year at PHI=0.002
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from datetime import datetime
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

PHI = 0.002        # time-decay per day (~1 yr half-life)
MAX_GOALS = 6      # score matrix dimension (0..MAX_GOALS each side)


# ── Utilities ──────────────────────────────────────────────────────────────


def _time_weight(date: pd.Timestamp, ref: datetime) -> float:
    days = max(0, (ref - date.to_pydatetime().replace(tzinfo=None)).days)
    return float(np.exp(-PHI * days))


def _tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    """Dixon-Coles tau correction for low-scoring cells."""
    if x == 0 and y == 0:
        return 1.0 - lam * mu * rho
    if x == 1 and y == 0:
        return 1.0 + mu * rho
    if x == 0 and y == 1:
        return 1.0 + lam * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def _build_team_index(df: pd.DataFrame) -> dict[str, int]:
    teams = sorted(set(df["home_team"]) | set(df["away_team"]))
    return {t: i for i, t in enumerate(teams)}


# ── Negative log-likelihood ────────────────────────────────────────────────


def _neg_ll(params: np.ndarray, home: np.ndarray, away: np.ndarray,
            hg: np.ndarray, ag: np.ndarray, neutral: np.ndarray,
            weights: np.ndarray, n: int) -> float:
    """Vectorised negative weighted log-likelihood."""
    log_alpha = params[:n]
    log_beta  = params[n:2*n]
    gamma     = np.exp(params[2*n])
    rho       = params[2*n + 1]

    alpha = np.exp(log_alpha)
    beta  = np.exp(log_beta)

    lam = alpha[home] * beta[away] * np.where(neutral, 1.0, gamma)
    mu  = alpha[away] * beta[home]

    # Log Poisson
    ll = (weights * (
        hg * np.log(lam + 1e-10) - lam
        + ag * np.log(mu  + 1e-10) - mu
    )).sum()

    # Tau correction (only low-scoring cells matter)
    mask_00 = (hg == 0) & (ag == 0)
    mask_10 = (hg == 1) & (ag == 0)
    mask_01 = (hg == 0) & (ag == 1)
    mask_11 = (hg == 1) & (ag == 1)

    def safe_log_tau(t_vals, mask):
        t_clipped = np.where(mask, np.maximum(t_vals, 1e-10), 1.0)
        return (weights * mask * np.log(t_clipped)).sum()

    ll += safe_log_tau(1.0 - lam * mu * rho,  mask_00)
    ll += safe_log_tau(1.0 + mu * rho,         mask_10)
    ll += safe_log_tau(1.0 + lam * rho,        mask_01)
    ll += safe_log_tau(1.0 - rho,              mask_11)

    return -ll


# ── Model fitting ──────────────────────────────────────────────────────────


def fit(df: pd.DataFrame) -> dict:
    """
    Fit Dixon-Coles model on a match DataFrame.

    Args:
        df: DataFrame with columns date, home_team, away_team,
            home_score, away_score, neutral

    Returns:
        model dict with keys: team_idx, alpha, beta, gamma, rho, converged
    """
    ref = datetime.now()
    weights = np.array([_time_weight(r.date, ref) for r in df.itertuples()])

    team_idx = _build_team_index(df)
    n = len(team_idx)

    home_idx    = np.array([team_idx[t] for t in df["home_team"]])
    away_idx    = np.array([team_idx[t] for t in df["away_team"]])
    home_goals  = df["home_score"].values.astype(int)
    away_goals  = df["away_score"].values.astype(int)
    neutral_arr = df["neutral"].values.astype(bool)

    # Initial params: log(alpha)=0, log(beta)=0, log(gamma)=log(1.3), rho=-0.1
    x0 = np.zeros(2 * n + 2)
    x0[2 * n]     = np.log(1.3)
    x0[2 * n + 1] = -0.1

    bounds = [(None, None)] * (2 * n + 1) + [(-0.49, 0.49)]

    print(f"  Fitting Dixon-Coles: {len(df):,} matches, {n} teams...")
    result = minimize(
        _neg_ll,
        x0,
        args=(home_idx, away_idx, home_goals, away_goals, neutral_arr, weights, n),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 1000, "ftol": 1e-10},
    )

    alpha_arr = np.exp(result.x[:n])
    beta_arr  = np.exp(result.x[n:2*n])
    gamma_val = float(np.exp(result.x[2*n]))
    rho_val   = float(result.x[2*n + 1])

    idx2team = {v: k for k, v in team_idx.items()}
    alpha_d = {idx2team[i]: float(alpha_arr[i]) for i in range(n)}
    beta_d  = {idx2team[i]: float(beta_arr[i])  for i in range(n)}

    print(f"  Converged: {result.success}  gamma={gamma_val:.3f}  rho={rho_val:.4f}")

    return {
        "team_idx":  team_idx,
        "alpha":     alpha_d,
        "beta":      beta_d,
        "gamma":     gamma_val,
        "rho":       rho_val,
        "converged": result.success,
    }


# ── Prediction ─────────────────────────────────────────────────────────────


def _get(d: dict, key: str, fallback: float) -> float:
    return d.get(key, fallback)


def score_matrix(model: dict, home_team: str, away_team: str,
                 neutral: bool = True,
                 max_goals: int = MAX_GOALS) -> np.ndarray:
    """
    Return a (max_goals+1) × (max_goals+1) probability matrix.
    matrix[i, j] = P(home scores i goals, away scores j goals).

    Falls back to mean attack/defense for unknown teams.
    """
    mean_alpha = float(np.mean(list(model["alpha"].values()))) if model["alpha"] else 1.0
    mean_beta  = float(np.mean(list(model["beta"].values())))  if model["beta"]  else 1.0

    alpha_h = _get(model["alpha"], home_team, mean_alpha)
    beta_h  = _get(model["beta"],  home_team, mean_beta)
    alpha_a = _get(model["alpha"], away_team, mean_alpha)
    beta_a  = _get(model["beta"],  away_team, mean_beta)

    lam = alpha_h * beta_a * (1.0 if neutral else model["gamma"])
    mu  = alpha_a * beta_h
    rho = model["rho"]

    size = max_goals + 1
    matrix = np.zeros((size, size))

    for i in range(size):
        for j in range(size):
            t = _tau(i, j, lam, mu, rho)
            matrix[i, j] = max(0.0, t) * poisson.pmf(i, lam) * poisson.pmf(j, mu)

    total = matrix.sum()
    if total > 0:
        matrix /= total
    return matrix


def win_draw_loss(matrix: np.ndarray) -> tuple[float, float, float]:
    """Extract W/D/L probabilities from a score matrix."""
    n = matrix.shape[0]
    p_home = float(sum(matrix[i, j] for i in range(n) for j in range(n) if i > j))
    p_draw = float(sum(matrix[i, i] for i in range(n)))
    p_away = float(sum(matrix[i, j] for i in range(n) for j in range(n) if i < j))
    return p_home, p_draw, p_away


def most_likely_score(matrix: np.ndarray) -> tuple[int, int, float]:
    """Return (home_goals, away_goals, probability) for the most likely scoreline."""
    idx = np.unravel_index(np.argmax(matrix), matrix.shape)
    return int(idx[0]), int(idx[1]), float(matrix[idx])


if __name__ == "__main__":
    from data_loader import load_results
    from elo_model import calibrate_elo

    print("Loading data...")
    df = load_results()
    print("Calibrating Elo...")
    elo = calibrate_elo(df)
    print("Fitting Dixon-Coles model...")
    model = fit(df)

    print("\nSpain vs France (neutral):")
    mat = score_matrix(model, "Spain", "France", neutral=True)
    pw, pd_, pa = win_draw_loss(mat)
    print(f"  Spain win: {pw*100:.1f}%  Draw: {pd_*100:.1f}%  France win: {pa*100:.1f}%")
    h, a, p = most_likely_score(mat)
    print(f"  Most likely score: {h}-{a} ({p*100:.1f}%)")
    print(f"  0-0 probability: {mat[0,0]*100:.2f}%")
    print(f"  1-1 probability: {mat[1,1]*100:.2f}%")
