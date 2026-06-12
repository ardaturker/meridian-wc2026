"""
app.py — MERIDIAN WC2026 Match Prediction App
Launch: bash scripts/run_app.sh
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from data_loader import load_results, to_dataset_name
from elo_model   import calibrate_elo
from dixon_coles import fit, score_matrix, win_draw_loss, most_likely_score
from live_data   import get_live_context, Player
from optimizer   import rank_predictions, best_safe, best_aggressive

st.set_page_config(
    page_title="Meridian — WC2026",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# DESIGN SYSTEM — editorial sports × broadcast data
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<link rel="stylesheet"
  href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css"
  crossorigin="anonymous" referrerpolicy="no-referrer"/>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Antonio:wght@400;700&family=Libre+Franklin:ital,wght@0,300;0,400;0,600;1,300&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

<style>
:root {
  --bg:    #101010;
  --s1:    #171717;
  --s2:    #1f1f1f;
  --rule:  #2a2a2a;
  --rule2: #383838;
  --gold:  #d4a53a;
  --goldb: #edc155;
  --fire:  #d95f2b;
  --teal:  #3cb8a0;
  --red:   #c94040;
  --white: #e8e8e8;
  --dim:   #888888;
  --mute:  #404040;
  --fa: 'Antonio', sans-serif;
  --fb: 'Libre Franklin', sans-serif;
  --fm: 'JetBrains Mono', monospace;
}

/* ── Reset ── */
html, .stApp { background: var(--bg) !important; }
.stApp > header { background: transparent !important; box-shadow: none !important; }
.main .block-container { padding: 0 2.2rem 4rem; max-width: 1380px; }
* { font-family: var(--fb); color: var(--white); }
h1,h2,h3,h4 { font-family: var(--fa) !important; letter-spacing: 0.04em; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: var(--s1) !important;
  border-right: 1px solid var(--rule) !important;
}
[data-testid="stSidebar"] .block-container { padding: 1.4rem 1.2rem 2rem; }

/* ── Inputs ── */
.stTextInput input {
  background: var(--s2) !important;
  border: 1px solid var(--rule2) !important;
  border-radius: 0 !important;
  color: var(--white) !important;
  font-family: var(--fm) !important;
  font-size: 0.82rem !important;
}
.stSelectbox > div > div {
  background: var(--s2) !important;
  border: 1px solid var(--rule2) !important;
  border-radius: 0 !important;
  color: var(--white) !important;
}
.stCheckbox > label > div { border-color: var(--rule2) !important; }
label, .stCheckbox label {
  font-family: var(--fa) !important;
  font-size: 0.65rem !important;
  letter-spacing: 0.22em !important;
  text-transform: uppercase !important;
  color: var(--mute) !important;
  font-weight: 400 !important;
}

/* ── Button ── */
.stButton > button {
  background: var(--gold) !important;
  color: #0d0d0d !important;
  font-family: var(--fa) !important;
  font-size: 1rem !important;
  font-weight: 400 !important;
  letter-spacing: 0.22em !important;
  text-transform: uppercase !important;
  border: none !important;
  border-radius: 0 !important;
  padding: 0.6rem 3rem !important;
  transition: background 0.15s;
}
.stButton > button:hover { background: var(--goldb) !important; }

/* ── Metrics ── */
.stMetric {
  background: var(--s1) !important;
  border: 1px solid var(--rule) !important;
  border-radius: 0 !important;
  padding: 0.9rem 1rem !important;
}
.stMetric label { color: var(--mute) !important; }
[data-testid="stMetricValue"] {
  font-family: var(--fa) !important;
  font-size: 2rem !important;
  color: var(--white) !important;
}

/* ── Expander ── */
.stExpander {
  background: var(--s1) !important;
  border: 1px solid var(--rule) !important;
  border-radius: 0 !important;
}
summary, [data-testid="stExpanderToggleIcon"] { color: var(--dim) !important; }

/* ── Misc ── */
hr { border: none; border-top: 1px solid var(--rule) !important; margin: 0.5rem 0; }
[data-testid="stSlider"] > div > div > div { background: var(--gold) !important; }
.stAlert { border-radius: 0 !important; }
[data-testid="stDataFrameResizable"] { background: var(--s1) !important; }

/* ═══════════════════════════════════════════════════════════
   COMPONENTS
   ═══════════════════════════════════════════════════════════ */

/* ── Masthead ── */
.masthead {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  padding: 1.5rem 0 1rem;
  border-bottom: 1px solid var(--rule);
  margin-bottom: 0;
}
.mast-word {
  font-family: var(--fa);
  font-size: 1.5rem;
  letter-spacing: 0.35em;
  font-weight: 700;
  text-transform: uppercase;
  color: var(--white);
}
.mast-word em { color: var(--gold); font-style: normal; }
.mast-tag {
  font-family: var(--fa);
  font-size: 0.6rem;
  letter-spacing: 0.28em;
  text-transform: uppercase;
  color: var(--mute);
}

/* ── Matchup hero ── */
.matchup {
  padding: 2.8rem 0 0;
}
.matchup-names {
  display: grid;
  grid-template-columns: 1fr 64px 1fr;
  align-items: end;
  gap: 1rem;
  margin-bottom: 1.2rem;
}
.t-name {
  font-family: var(--fa);
  font-size: 3.8rem;
  line-height: 0.9;
  letter-spacing: 0.03em;
  font-weight: 700;
}
.t-name.away { text-align: right; }
.t-role {
  font-family: var(--fa);
  font-size: 0.6rem;
  letter-spacing: 0.28em;
  color: var(--mute);
  text-transform: uppercase;
  margin-top: 0.5rem;
}
.t-role.away { text-align: right; }
.vs-col { text-align: center; padding-bottom: 0.6rem; }
.vs-word {
  font-family: var(--fa);
  font-size: 0.85rem;
  letter-spacing: 0.22em;
  color: var(--mute);
}

/* ── Probability strip ── */
.pstrip-wrap { margin: 0 0 2.2rem; }
.pstrip-bar {
  height: 3px;
  display: flex;
  background: var(--rule);
}
.ps-h { background: var(--gold); }
.ps-d { background: var(--rule2); }
.ps-a { background: var(--fire); }
.pstrip-labels {
  display: flex;
  justify-content: space-between;
  margin-top: 0.55rem;
  font-family: var(--fm);
  font-size: 0.68rem;
  color: var(--dim);
}
.pstrip-labels .leader { color: var(--white); }
.pstrip-labels .draw-block { text-align: center; }

/* ── Section rule ── */
.sec-rule {
  display: flex;
  align-items: baseline;
  gap: 0.9rem;
  padding: 1.5rem 0 0.7rem;
  border-bottom: 1px solid var(--rule);
  margin-bottom: 0;
}
.sec-n {
  font-family: var(--fa);
  font-size: 0.62rem;
  color: var(--mute);
  letter-spacing: 0.08em;
  flex-shrink: 0;
}
.sec-t {
  font-family: var(--fa);
  font-size: 0.72rem;
  letter-spacing: 0.26em;
  text-transform: uppercase;
  color: var(--dim);
}

/* ── Prediction table ── */
.pred-table {
  width: 100%;
  border-collapse: collapse;
  margin-top: 0.1rem;
}
.pred-table td { padding: 0; vertical-align: middle; }
.pred-row {
  display: grid;
  grid-template-columns: 2.2rem 5.5rem 1px 1fr 6.5rem;
  align-items: center;
  gap: 1rem;
  padding: 0.95rem 1rem 0.95rem 0;
  border-bottom: 1px solid var(--rule);
  transition: background 0.1s;
  cursor: default;
}
.pred-row:hover { background: var(--s1); }
.pred-row.first { border-left: 2px solid var(--gold); padding-left: 0.9rem; }
.pred-row.second { border-left: 2px solid var(--rule2); padding-left: 0.9rem; }
.pred-row.third  { border-left: 2px solid var(--mute); padding-left: 0.9rem; }

.pr-rank {
  font-family: var(--fa);
  font-size: 0.62rem;
  letter-spacing: 0.06em;
  color: var(--mute);
  text-align: center;
}
.pred-row.first  .pr-rank { color: var(--gold); font-size: 0.75rem; }
.pred-row.second .pr-rank { color: var(--dim); }

.pr-score {
  font-family: var(--fa);
  font-size: 2.4rem;
  letter-spacing: 0.04em;
  text-align: center;
}
.pr-sep { background: var(--rule); height: 2rem; width: 1px; flex-shrink: 0; }
.pr-bars { display: flex; flex-direction: column; gap: 0.28rem; }
.pr-bar-row {
  display: flex; align-items: center; gap: 0.5rem;
  font-family: var(--fm); font-size: 0.64rem; color: var(--dim);
}
.pr-track { flex: 1; height: 2px; background: var(--rule); }
.pr-fill  { height: 2px; }
.f-gold  { background: var(--gold); }
.f-teal  { background: var(--teal); }
.f-gray  { background: #555; }
.f-red   { background: var(--red); }

.pr-ep {
  font-family: var(--fa);
  font-size: 1.6rem;
  text-align: right;
  color: var(--gold);
  line-height: 1;
}
.pr-ep span {
  display: block;
  font-family: var(--fm);
  font-size: 0.58rem;
  color: var(--mute);
  letter-spacing: 0.04em;
  margin-top: 3px;
}

/* ── Conservative / Aggressive ── */
.picks-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0;
  margin-top: 0;
}
.pick-block {
  padding: 1.1rem 1.2rem;
  border: 1px solid var(--rule);
}
.pick-block:first-child { border-right: none; }
.pick-block.cons { border-top: 2px solid var(--teal); }
.pick-block.aggr { border-top: 2px solid var(--fire); }
.pick-ttl {
  font-family: var(--fa);
  font-size: 0.6rem;
  letter-spacing: 0.24em;
  text-transform: uppercase;
  color: var(--mute);
  margin-bottom: 0.55rem;
  display: flex; align-items: center; gap: 0.4rem;
}
.pick-block.cons .pick-ttl i { color: var(--teal); }
.pick-block.aggr .pick-ttl i { color: var(--fire); }
.pick-scr {
  font-family: var(--fa);
  font-size: 1.8rem;
  line-height: 1.1;
  letter-spacing: 0.03em;
}
.pick-stat {
  font-family: var(--fm);
  font-size: 0.62rem;
  color: var(--dim);
  margin-top: 0.3rem;
}

/* ── Squad sheets ── */
.sheets {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0;
  margin-top: 0.1rem;
}
.sheet { border: 1px solid var(--rule); }
.sheet:last-child { border-left: none; }

.sheet-head {
  padding: 0.7rem 1rem;
  border-bottom: 2px solid var(--gold);
  background: var(--s1);
  display: flex; align-items: center; justify-content: space-between;
}
.sh-name { font-family: var(--fa); font-size: 1.25rem; letter-spacing: 0.06em; }
.sh-right { display: flex; align-items: center; gap: 0.6rem; }
.sh-status-ok  { font-family: var(--fa); font-size: 0.6rem; letter-spacing: 0.1em; color: var(--teal); }
.sh-status-inj { font-family: var(--fa); font-size: 0.6rem; letter-spacing: 0.1em; color: var(--red); }
.form-row { display: flex; gap: 2px; }
.f-pip {
  width: 16px; height: 16px;
  display: inline-flex; align-items: center; justify-content: center;
  font-family: var(--fa); font-size: 0.58rem; border-radius: 0;
}
.fp-w { background: var(--teal); color: #000; }
.fp-d { background: #363636; color: var(--dim); }
.fp-l { background: var(--red); color: #fff; }

.prow {
  display: grid;
  grid-template-columns: 1.6rem 2.6rem 1fr auto;
  align-items: center;
  gap: 0.5rem;
  padding: 0.33rem 1rem;
  border-bottom: 1px solid #1c1c1c;
  transition: background 0.09s;
}
.prow:last-child { border-bottom: none; }
.prow:hover { background: var(--s1); }
.prow.inj { background: #1a0f0f; }
.pn { font-family: var(--fm); font-size: 0.62rem; color: var(--mute); text-align: right; }
.pp {
  font-family: var(--fa); font-size: 0.58rem; letter-spacing: 0.05em;
  padding: 1px 3px; border-radius: 0;
}
.pp-gk  { background: #0d1e3e; color: #7eb0ff; }
.pp-def { background: #0c2217; color: #4ade80; }
.pp-mid { background: #1c1800; color: #facc15; }
.pp-fwd { background: #1e0b00; color: #fb923c; }
.pname { font-size: 0.79rem; font-weight: 300; }
.pok  { color: var(--teal); font-size: 0.7rem; }
.pout { font-family: var(--fa); font-size: 0.58rem; letter-spacing: 0.08em; color: var(--red); }

/* ── No-squad ── */
.no-squad {
  padding: 3rem 1.5rem;
  text-align: center;
  border: 1px solid var(--rule);
}
.no-squad i { font-size: 1.4rem; color: var(--mute); display: block; margin-bottom: 0.8rem; }
.ns-name { font-family: var(--fa); font-size: 1.1rem; letter-spacing: 0.06em; margin-bottom: 0.5rem; }
.ns-msg { font-size: 0.77rem; color: var(--dim); line-height: 1.7; font-weight: 300; }

/* ── Sidebar branding ── */
.sb-word {
  font-family: var(--fa);
  font-size: 1.3rem;
  letter-spacing: 0.32em;
  text-transform: uppercase;
}
.sb-word em { color: var(--gold) !important; font-style: normal; }
.sb-sub {
  font-family: var(--fa);
  font-size: 0.58rem;
  letter-spacing: 0.28em;
  text-transform: uppercase;
  color: var(--mute) !important;
  margin-bottom: 0.2rem;
}
.pts-ref { width: 100%; border-collapse: collapse; }
.pts-ref td {
  padding: 0.28rem 0;
  font-size: 0.72rem;
  color: var(--dim) !important;
  border-bottom: 1px solid var(--rule);
}
.pts-ref tr:last-child td { border-bottom: none; }
.pts-ref td:last-child {
  text-align: right;
  font-family: var(--fm);
  font-size: 0.68rem;
  color: var(--dim) !important;
}
.pts-ref tr.hi td { color: var(--white) !important; }
.pts-ref tr.hi td:last-child { color: var(--gold) !important; }
.pts-ref .ico { width: 1.2rem; color: var(--mute) !important; display: inline-block; text-align: center; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
WC2026_TEAMS = sorted([
    "Mexico","South Africa","South Korea","Czechia",
    "Canada","Bosnia and Herzegovina","Qatar","Switzerland",
    "Brazil","Morocco","Haiti","Scotland",
    "United States","Paraguay","Australia","Turkey",
    "Germany","Curaçao","Ivory Coast","Ecuador",
    "Netherlands","Japan","Sweden","Tunisia",
    "Belgium","Egypt","Iran","New Zealand",
    "Spain","Cape Verde","Saudi Arabia","Uruguay",
    "France","Senegal","Iraq","Norway",
    "Argentina","Algeria","Austria","Jordan",
    "Portugal","DR Congo","Uzbekistan","Colombia",
    "England","Croatia","Ghana","Panama",
])

POS_MAP = {"GK":"pp-gk","DEF":"pp-def","MID":"pp-mid","FWD":"pp-fwd"}

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# ADMIN SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
if "is_admin" not in st.session_state:
    st.session_state.is_admin = False

def _check_admin(pwd: str) -> bool:
    try:
        correct = st.secrets.get("ADMIN_PASSWORD", "")
    except Exception:
        correct = ""
    return bool(correct) and pwd == correct

# Load API key if admin
if st.session_state.is_admin:
    try:
        _k = st.secrets.get("APIFOOTBALL_KEY", "")
        if _k:
            os.environ["APIFOOTBALL_KEY"] = _k
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="sb-word">MERI<em>DIAN</em></div>'
        '<div class="sb-sub">Match Prediction Engine</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    neutral = st.checkbox("Neutral venue", value=True,
                          help="WC2026 matches at US / CA / MX stadiums")
    st.divider()

    st.markdown('<p style="font-family:var(--fa);font-size:0.62rem;letter-spacing:0.24em;color:var(--mute);text-transform:uppercase;margin-bottom:0.6rem">Model Parameters</p>', unsafe_allow_html=True)
    phi = st.slider("Time decay (PHI)", 0.001, 0.006, 0.002, 0.001,
                    help="Higher = recent results weighted more")
    min_year = st.slider("Data from year", 2016, 2023, 2018, 1,
                         help="Training window start year")
    force_refresh = st.button("Refresh Data")

    st.divider()
    st.markdown('<p style="font-family:var(--fa);font-size:0.62rem;letter-spacing:0.24em;color:var(--mute);text-transform:uppercase;margin-bottom:0.6rem">Scoring System</p>', unsafe_allow_html=True)
    st.markdown("""
<table class="pts-ref">
<tr class="hi">
  <td><i class="fa-solid fa-crosshairs ico"></i>Exact score</td><td>5 pts</td>
</tr>
<tr class="hi">
  <td><i class="fa-solid fa-crosshairs ico"></i>Correct draw</td><td>5 pts</td>
</tr>
<tr>
  <td><i class="fa-solid fa-check ico"></i>Tendency + GD</td><td>3 pts</td>
</tr>
<tr>
  <td><i class="fa-solid fa-check ico"></i>Tendency draw</td><td>3 pts</td>
</tr>
<tr>
  <td><i class="fa-solid fa-angle-right ico"></i>Tendency only</td><td>2 pts</td>
</tr>
<tr>
  <td><i class="fa-solid fa-xmark ico"></i>Wrong</td><td>0 pts</td>
</tr>
</table>
<p style="font-family:var(--fm);font-size:0.6rem;color:var(--mute);margin-top:0.6rem">Tiebreaker: matchday wins</p>
""", unsafe_allow_html=True)

    st.divider()
    if st.session_state.is_admin:
        st.markdown(
            '<p style="font-family:var(--fa);font-size:0.62rem;letter-spacing:0.18em;'
            'color:var(--teal);text-transform:uppercase">'
            '<i class="fa-solid fa-circle-check" style="margin-right:0.4rem"></i>'
            'Admin · Live data active</p>',
            unsafe_allow_html=True,
        )
        if st.button("Sign out", key="admin_signout"):
            st.session_state.is_admin = False
            os.environ.pop("APIFOOTBALL_KEY", None)
            st.rerun()
    else:
        with st.expander("Admin"):
            pwd_input = st.text_input("Password", type="password", key="admin_pwd",
                                      label_visibility="collapsed",
                                      placeholder="Password")
            if st.button("Sign in", key="admin_signin"):
                if _check_admin(pwd_input):
                    st.session_state.is_admin = True
                    st.rerun()
                else:
                    st.error("Incorrect password")

# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=86400, show_spinner=False)
def _load_model(phi_val: float, min_yr: int, force: bool = False):
    import dixon_coles as _dc
    _dc.PHI = phi_val
    df    = load_results(min_year=min_yr, force_refresh=force)
    elo   = calibrate_elo(df)
    model = fit(df)
    return df, elo, model

with st.spinner(""):
    try:
        df, elo, model = _load_model(phi, min_year, force_refresh)
    except Exception as e:
        st.error(f"Model error: {e}")
        st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# MASTHEAD
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="masthead">
  <div class="mast-word">MERI<em>DIAN</em></div>
  <div class="mast-tag">World Cup 2026 &nbsp;·&nbsp; Dixon-Coles Model &nbsp;·&nbsp; {len(df):,} matches</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TEAM SELECTION  (compact, below masthead)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div style="padding: 1.2rem 0 0.4rem;">', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns([6, 6, 3, 2])
with c1:
    home_team = st.selectbox("Home / First listed", WC2026_TEAMS,
                              index=WC2026_TEAMS.index("Spain"), key="home_sel")
with c2:
    away_team = st.selectbox("Away / Second listed", WC2026_TEAMS,
                              index=WC2026_TEAMS.index("France"), key="away_sel")
with c3:
    st.markdown("<br>", unsafe_allow_html=True)
    run = st.button("Analyse Match", type="primary", use_container_width=True)
with c4:
    pass
st.markdown('</div>', unsafe_allow_html=True)

if home_team == away_team:
    st.warning("Select two different teams.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# RUN MODEL
# ─────────────────────────────────────────────────────────────────────────────
home_ds = to_dataset_name(home_team)
away_ds = to_dataset_name(away_team)
matrix  = score_matrix(model, home_ds, away_ds, neutral=neutral)
pw, pd_, pa = win_draw_loss(matrix)

with st.spinner(""):
    live = get_live_context(home_team, away_team)

if live.available and (live.home_strength_adj != 1.0 or live.away_strength_adj != 1.0):
    from dixon_coles import _get as _dcget, _tau
    from scipy.stats import poisson as _poi
    ma = np.mean(list(model["alpha"].values()))
    mb = np.mean(list(model["beta"].values()))
    ah = _dcget(model["alpha"], home_ds, ma) * live.home_strength_adj
    bh = _dcget(model["beta"],  home_ds, mb)
    aa = _dcget(model["alpha"], away_ds, ma) * live.away_strength_adj
    ba = _dcget(model["beta"],  away_ds, mb)
    lam = ah * ba * (1.0 if neutral else model["gamma"])
    mu  = aa * bh
    sz  = matrix.shape[0]
    adj = np.array([[max(0., _tau(i,j,lam,mu,model["rho"])) * _poi.pmf(i,lam) * _poi.pmf(j,mu)
                     for j in range(sz)] for i in range(sz)])
    s = adj.sum()
    if s > 0:
        matrix = adj / s
    pw, pd_, pa = win_draw_loss(matrix)

options = rank_predictions(matrix, top_n=15)
top3    = options[:3]
safe    = best_safe(options)
aggr    = best_aggressive(options)

# ─────────────────────────────────────────────────────────────────────────────
# MATCHUP HERO + PROBABILITY STRIP
# ─────────────────────────────────────────────────────────────────────────────
h_pct = int(pw * 100)
d_pct = int(pd_ * 100)
a_pct = int(pa * 100)

lead_h = pw > pa and pw > pd_
lead_a = pa > pw and pa > pd_

h_style = "color:var(--goldb)" if lead_h else ""
a_style = "color:var(--fire)"  if lead_a else ""
d_style = ""

h_label_cls = "leader" if lead_h else ""
a_label_cls = "leader" if lead_a else ""

st.markdown(f"""
<div class="matchup">
  <div class="matchup-names">
    <div>
      <div class="t-name" style="{h_style}">{home_team.upper()}</div>
      <div class="t-role">Home · First listed</div>
    </div>
    <div class="vs-col"><div class="vs-word">VS</div></div>
    <div>
      <div class="t-name away" style="{a_style}">{away_team.upper()}</div>
      <div class="t-role away">Away · Second listed</div>
    </div>
  </div>

  <div class="pstrip-wrap">
    <div class="pstrip-bar">
      <div class="ps-h" style="width:{h_pct}%"></div>
      <div class="ps-d" style="width:{d_pct}%"></div>
      <div class="ps-a" style="width:{a_pct}%"></div>
    </div>
    <div class="pstrip-labels">
      <div class="{h_label_cls}">
        <span style="font-size:1.1rem;font-family:var(--fa);font-weight:700">{pw*100:.1f}%</span><br>
        <span style="font-size:0.6rem;letter-spacing:0.1em;text-transform:uppercase">{home_team} win</span>
      </div>
      <div class="draw-block">
        <span style="font-size:1.1rem;font-family:var(--fa);font-weight:700">{pd_*100:.1f}%</span><br>
        <span style="font-size:0.6rem;letter-spacing:0.1em;text-transform:uppercase">Draw</span>
      </div>
      <div style="text-align:right" class="{a_label_cls}">
        <span style="font-size:1.1rem;font-family:var(--fa);font-weight:700">{pa*100:.1f}%</span><br>
        <span style="font-size:0.6rem;letter-spacing:0.1em;text-transform:uppercase">{away_team} win</span>
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="sec-rule">
  <span class="sec-n">01</span>
  <span class="sec-t">Optimised Predictions</span>
</div>
""", unsafe_allow_html=True)
st.caption("Ranked by expected points under the tournament scoring system — not probability of occurring")

rank_cls = ["first","second","third"]
rows_html = ""
for i, opt in enumerate(top3):
    p5 = opt.p_five * 100
    p3 = (opt.p_three_draw + opt.p_three_gd) * 100
    p2 = opt.p_two * 100
    p0 = opt.p_zero * 100
    w5 = min(100, int(p5))
    w3 = min(100, int(p3))
    w2 = min(100, int(p2))
    w0 = min(100, int(p0))
    rn = f"0{i+1}"
    rows_html += f"""
<div class="pred-row {rank_cls[i]}">
  <div class="pr-rank">{rn}</div>
  <div class="pr-score">{opt.home}&ndash;{opt.away}</div>
  <div class="pr-sep"></div>
  <div class="pr-bars">
    <div class="pr-bar-row">
      <span style="width:2.8rem">5 pts</span>
      <div class="pr-track"><div class="pr-fill f-gold" style="width:{w5}%"></div></div>
      <span style="width:3rem;text-align:right">{p5:.1f}%</span>
    </div>
    <div class="pr-bar-row">
      <span style="width:2.8rem">3 pts</span>
      <div class="pr-track"><div class="pr-fill f-teal" style="width:{w3}%"></div></div>
      <span style="width:3rem;text-align:right">{p3:.1f}%</span>
    </div>
    <div class="pr-bar-row">
      <span style="width:2.8rem">2 pts</span>
      <div class="pr-track"><div class="pr-fill f-gray" style="width:{w2}%"></div></div>
      <span style="width:3rem;text-align:right">{p2:.1f}%</span>
    </div>
    <div class="pr-bar-row">
      <span style="width:2.8rem">0 pts</span>
      <div class="pr-track"><div class="pr-fill f-red"  style="width:{w0}%"></div></div>
      <span style="width:3rem;text-align:right">{p0:.1f}%</span>
    </div>
  </div>
  <div class="pr-ep">{opt.expected_oj_pts:.3f}<span>expected pts</span></div>
</div>"""

st.markdown(rows_html, unsafe_allow_html=True)

# Conservative / Aggressive
p_safe_nz = safe.p_nonzero * 100
p_aggr_5  = aggr.p_five   * 100
st.markdown(f"""
<div class="picks-row">
  <div class="pick-block cons">
    <div class="pick-ttl">
      <i class="fa-solid fa-shield-halved"></i> Conservative &nbsp;&middot;&nbsp; Highest floor
    </div>
    <div class="pick-scr">{home_team}&nbsp; {safe.home}&ndash;{safe.away} &nbsp;{away_team}</div>
    <div class="pick-stat">P(score &ge; 2 pts) = {p_safe_nz:.1f}%</div>
  </div>
  <div class="pick-block aggr">
    <div class="pick-ttl">
      <i class="fa-solid fa-crosshairs"></i> Aggressive &nbsp;&middot;&nbsp; Maximum upside
    </div>
    <div class="pick-scr">{home_team}&nbsp; {aggr.home}&ndash;{aggr.away} &nbsp;{away_team}</div>
    <div class="pick-stat">P(exact / correct draw) = {p_aggr_5:.1f}%</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# HEATMAP
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="sec-rule">
  <span class="sec-n">02</span>
  <span class="sec-t">Score Probability Matrix</span>
</div>
""", unsafe_allow_html=True)

sz    = matrix.shape[0]
goals = [str(i) for i in range(sz)]
z     = [[matrix[i,j]*100 for j in range(sz)] for i in range(sz)]
text  = [[f"{matrix[i,j]*100:.1f}%" for j in range(sz)] for i in range(sz)]

fig = go.Figure(data=go.Heatmap(
    z=z, x=goals, y=goals,
    colorscale=[
        [0.0,  "#101010"],
        [0.15, "#1a1508"],
        [0.45, "#5a3d0a"],
        [0.75, "#a07020"],
        [1.0,  "#d4a53a"],
    ],
    text=text, texttemplate="%{text}",
    textfont={"size": 10, "color": "#c8c8c8"},
    hovertemplate=f"{home_team} %{{y}}–%{{x}} {away_team}: %{{z:.2f}}%<extra></extra>",
    showscale=True,
    colorbar=dict(
        bgcolor="#101010",
        tickcolor="#404040",
        outlinecolor="#2a2a2a",
        tickfont=dict(color="#555555", size=9),
        thickness=10,
    ),
))
ml_h, ml_a, _ = most_likely_score(matrix)
fig.add_annotation(
    x=str(ml_a), y=str(ml_h), text="◆", showarrow=False,
    font=dict(size=12, color="#d4a53a")
)
fig.update_layout(
    paper_bgcolor="#101010", plot_bgcolor="#101010",
    xaxis=dict(
        title=dict(text=f"{away_team} goals →", font=dict(color="#555", size=10)),
        tickfont=dict(color="#555", size=10),
        gridcolor="#1e1e1e", linecolor="#2a2a2a",
    ),
    yaxis=dict(
        title=dict(text=f"← {home_team} goals", font=dict(color="#555", size=10)),
        tickfont=dict(color="#555", size=10),
        gridcolor="#1e1e1e", linecolor="#2a2a2a",
    ),
    height=390,
    margin=dict(l=60, r=20, t=10, b=60),
    font=dict(family="Libre Franklin", color="#555"),
)
st.plotly_chart(fig, use_container_width=True)
ml_p = matrix[ml_h, ml_a]
st.caption(
    f"◆ Most likely: **{home_team} {ml_h}–{ml_a} {away_team}** "
    f"({ml_p*100:.1f}%)  ·  γ={model['gamma']:.3f}  ·  ρ={model['rho']:.4f}"
)

# ─────────────────────────────────────────────────────────────────────────────
# SQUAD SHEETS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="sec-rule">
  <span class="sec-n">03</span>
  <span class="sec-t">Squad &amp; Player Status</span>
</div>
""", unsafe_allow_html=True)


def _form_pips(form: str) -> str:
    if not form:
        return ""
    out = '<div class="form-row">'
    for ch in form:
        if ch == "W":   out += '<div class="f-pip fp-w">W</div>'
        elif ch == "D": out += '<div class="f-pip fp-d">D</div>'
        elif ch == "L": out += '<div class="f-pip fp-l">L</div>'
    return out + "</div>"


def _player_list(players: list[Player], inj_names: set[str]) -> str:
    if not players:
        return "<p style='padding:0.8rem 1rem;font-size:0.78rem;color:var(--mute)'>No data</p>"
    html = ""
    for p in players[:23]:
        inj = p.injured or p.name in inj_names
        cls = "prow inj" if inj else "prow"
        pcls = POS_MAP.get(p.position, "pp-mid")
        num  = str(p.number) if p.number else "·"
        stat = '<span class="pout"><i class="fa-solid fa-triangle-exclamation"></i> OUT</span>' \
               if inj else '<i class="fa-solid fa-circle pok" style="font-size:0.5rem"></i>'
        html += f'<div class="{cls}"><span class="pn">{num}</span><span class="pp {pcls}">{p.position}</span><span class="pname">{p.name}</span>{stat}</div>'
    return html


h_inj = {p.name for p in live.home_injured}
a_inj = {p.name for p in live.away_injured}

sheets_html = '<div class="sheets">'

for team_name, squad, inj_names, form_str, inj_list in [
    (home_team, live.home_squad, h_inj, live.home_form, live.home_injured),
    (away_team, live.away_squad, a_inj, live.away_form, live.away_injured),
]:
    if live.available and squad:
        n_inj = len([p for p in squad if p.injured])
        if n_inj:
            stat_badge = f'<span class="sh-status-inj"><i class="fa-solid fa-triangle-exclamation"></i>&nbsp;{n_inj} out</span>'
        else:
            stat_badge = '<span class="sh-status-ok"><i class="fa-solid fa-circle-check"></i>&nbsp;All fit</span>'

        sheets_html += f"""
<div class="sheet">
  <div class="sheet-head">
    <span class="sh-name">{team_name}</span>
    <div class="sh-right">{stat_badge}&nbsp;&nbsp;{_form_pips(form_str)}</div>
  </div>
  {_player_list(squad, inj_names)}
</div>"""
    else:
        sheets_html += f"""
<div class="no-squad">
  <i class="fa-solid fa-user-group"></i>
  <div class="ns-name">{team_name}</div>
  <div class="ns-msg">Squad &amp; injury data available<br>in admin mode.</div>
</div>"""

sheets_html += '</div>'
st.markdown(sheets_html, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL DETAILS + RANKINGS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="sec-rule" style="margin-bottom:0.8rem">
  <span class="sec-n">04</span>
  <span class="sec-t">Model &amp; Full Rankings</span>
</div>
""", unsafe_allow_html=True)

col_a, col_b = st.columns(2)
with col_a:
    with st.expander("Elo Ratings & Model Parameters"):
        r_home = elo.get(home_ds, elo.get(home_team, 1500))
        r_away = elo.get(away_ds, elo.get(away_team, 1500))
        m1, m2, m3 = st.columns(3)
        m1.metric(f"{home_team}", f"{r_home:.0f}", "Elo")
        m2.metric(f"{away_team}", f"{r_away:.0f}", "Elo")
        m3.metric("Delta", f"{r_home-r_away:+.0f}")
        st.caption(
            f"γ={model['gamma']:.3f} · ρ={model['rho']:.4f} · "
            f"PHI={phi} · from {min_year} · {len(df):,} matches"
        )

with col_b:
    with st.expander("All Predictions — top 15"):
        rows = [
            {
                "#": i + 1,
                "Score": f"{o.home}–{o.away}",
                "Exp pts": round(o.expected_oj_pts, 3),
                "P(5)":  f"{o.p_five*100:.1f}%",
                "P(3)":  f"{(o.p_three_draw+o.p_three_gd)*100:.1f}%",
                "P(0)":  f"{o.p_zero*100:.1f}%",
            }
            for i, o in enumerate(options)
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<div style="margin-top:3rem;padding-top:1rem;border-top:1px solid var(--rule);'
    'font-family:var(--fa);font-size:0.6rem;letter-spacing:0.2em;color:var(--mute);'
    'text-align:center;text-transform:uppercase">'
    'Dixon &ndash; Coles Bivariate Poisson &nbsp;&middot;&nbsp; '
    f'{len(df):,} International Matches &nbsp;&middot;&nbsp; WC2026'
    '</div>',
    unsafe_allow_html=True,
)
