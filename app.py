"""Interactive Animated Texas Hold'em Hand Strength & EV Predictor (Streamlit App)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ev_engine import EVDecision, recommend_action
from features import ALL_CARDS, describe_hand, extract_features
from simulate_data import run_detailed_rollout
from train_model import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH, predict_equity

SUIT_SYMBOL = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
CARD_TO_LABEL = {c: f"{c[0]}{SUIT_SYMBOL[c[1]]}" for c in ALL_CARDS}
LABEL_TO_CARD = {v: k for k, v in CARD_TO_LABEL.items()}
ALL_CARD_LABELS = [CARD_TO_LABEL[c] for c in ALL_CARDS]

PRESETS: dict[str, dict[str, Any]] = {
    "Pocket Aces (Preflop)": {
        "hero1": "As",
        "hero2": "Ah",
        "street": "Preflop (0 cards)",
        "flop": ("Qs", "7s", "2d"),
        "turn": "Kc",
        "opps": 1,
        "pot": 100.0,
        "call": 40.0,
    },
    "Nut Flush Draw + Overcards (Flop)": {
        "hero1": "As",
        "hero2": "Ks",
        "street": "Flop (3 cards)",
        "flop": ("Qs", "7s", "2d"),
        "turn": "4c",
        "opps": 1,
        "pot": 120.0,
        "call": 50.0,
    },
    "Open-Ended Straight Draw (Turn)": {
        "hero1": "9h",
        "hero2": "8d",
        "street": "Turn (4 cards)",
        "flop": ("7c", "6s", "2h"),
        "turn": "Kd",
        "opps": 2,
        "pot": 180.0,
        "call": 60.0,
    },
    "Top Pair Top Kicker (Flop)": {
        "hero1": "Ah",
        "hero2": "Kd",
        "street": "Flop (3 cards)",
        "flop": ("Kc", "8s", "4d"),
        "turn": "2s",
        "opps": 2,
        "pot": 150.0,
        "call": 45.0,
    },
    "72 Offsuit Bluff Catch (Preflop)": {
        "hero1": "7s",
        "hero2": "2d",
        "street": "Preflop (0 cards)",
        "flop": ("Ac", "Kh", "Qd"),
        "turn": "Js",
        "opps": 3,
        "pot": 100.0,
        "call": 50.0,
    },
}


@st.cache_resource
def load_equity_model() -> Any:
    return joblib.load(DEFAULT_MODEL_PATH)


@st.cache_data
def load_metadata() -> dict[str, Any]:
    return json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))


def generate_animation_frames(
    hole_cards: list[str],
    board_cards: list[str],
    num_opponents: int,
    num_frames: int = 24,
    seed: int = 101,
) -> list[dict[str, Any]]:
    """Precompute real treys Monte Carlo showdown frames for smooth 60fps JS playback."""
    frames: list[dict[str, Any]] = []
    wins = 0
    ties = 0
    losses = 0
    eq_sum = 0.0

    for idx in range(num_frames):
        r = run_detailed_rollout(
            hole_cards=hole_cards,
            board_cards=board_cards,
            num_opponents=num_opponents,
            seed=seed + idx * 31,
        )
        if r["outcome"] == "WIN":
            wins += 1
        elif r["outcome"] == "TIE":
            ties += 1
        else:
            losses += 1
        eq_sum += float(r["equity_share"])
        r["step"] = idx + 1
        r["wins"] = wins
        r["ties"] = ties
        r["losses"] = losses
        r["running_equity"] = round(eq_sum / (idx + 1), 4)
        frames.append(r)

    return frames


def build_animated_table_html(
    hole_cards: list[str],
    board_cards: list[str],
    num_opponents: int,
    pot_size: float,
    call_amount: float,
    predicted_equity: float,
    hand_desc: str,
    decision: EVDecision,
    rollout_frames: list[dict[str, Any]],
) -> str:
    """Build an interactive HTML/CSS/JS animated poker felt table + live rollout player."""
    payload = {
        "heroCards": hole_cards,
        "boardCards": board_cards,
        "numOpponents": num_opponents,
        "potSize": pot_size,
        "callAmount": call_amount,
        "predictedEquity": round(predicted_equity, 4),
        "handDesc": hand_desc,
        "action": decision.action,
        "badgeColor": decision.badge_color,
        "frames": rollout_frames,
    }
    data_json = json.dumps(payload)

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }}
  body {{
    margin: 0;
    padding: 4px;
    background: transparent;
    color: #f8fafc;
    overflow: hidden;
  }}
  .stage {{
    background: radial-gradient(circle at 50% 35%, #134e4a 0%, #064e3b 48%, #022c22 100%);
    border: 8px solid #5c3a21;
    box-shadow:
      inset 0 0 42px rgba(0, 0, 0, 0.65),
      0 0 0 3px #d97706,
      0 14px 32px rgba(0, 0, 0, 0.55);
    border-radius: 150px;
    padding: 18px 26px 20px;
    position: relative;
    min-height: 365px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .felt-ring {{
    position: absolute;
    inset: 12px;
    border: 1.5px dashed rgba(251, 191, 36, 0.25);
    border-radius: 138px;
    pointer-events: none;
  }}
  .opponents-row {{
    display: flex;
    justify-content: center;
    gap: 14px;
    flex-wrap: wrap;
    z-index: 2;
  }}
  .seat {{
    background: rgba(15, 23, 42, 0.78);
    border: 1.5px solid rgba(148, 163, 184, 0.35);
    border-radius: 12px;
    padding: 6px 10px;
    min-width: 108px;
    text-align: center;
    transition: transform 0.28s ease, border-color 0.28s ease, box-shadow 0.28s ease;
  }}
  .seat.winner {{
    border-color: #ef4444;
    box-shadow: 0 0 18px rgba(239, 68, 68, 0.55);
    transform: translateY(-2px);
  }}
  .seat-label {{
    font-size: 11px;
    color: #94a3b8;
    font-weight: 600;
    margin-bottom: 4px;
    letter-spacing: 0.04em;
  }}
  .seat-hand-name {{
    font-size: 10.5px;
    color: #fde68a;
    margin-top: 3px;
    min-height: 14px;
    font-weight: 600;
  }}
  .mini-cards {{
    display: flex;
    justify-content: center;
    gap: 5px;
  }}
  .center-zone {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    z-index: 2;
    margin: 6px 0;
  }}
  .pot-pill {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: rgba(15, 23, 42, 0.85);
    border: 1.5px solid #f59e0b;
    border-radius: 999px;
    padding: 5px 16px;
    font-size: 13px;
    font-weight: 700;
    color: #fef3c7;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
    animation: chipBounce 0.55s ease;
  }}
  .chip-dot {{
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, #fde047, #d97706);
    border: 2px dashed #fffbeb;
    display: inline-block;
  }}
  .board-row {{
    display: flex;
    gap: 10px;
    justify-content: center;
    align-items: center;
  }}
  .card {{
    width: 58px;
    height: 82px;
    border-radius: 9px;
    background: linear-gradient(160deg, #ffffff 0%, #f1f5f9 100%);
    color: #0f172a;
    border: 1.5px solid #cbd5e1;
    box-shadow: 0 6px 14px rgba(0, 0, 0, 0.42);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 5px 6px;
    font-weight: 800;
    position: relative;
    animation: dealFlip 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
    transform-style: preserve-3d;
  }}
  .card.red {{ color: #dc2626; }}
  .card.black {{ color: #0f172a; }}
  .card.runout {{
    border: 2.5px solid #fbbf24;
    box-shadow: 0 0 18px rgba(251, 191, 36, 0.7);
  }}
  .card.hero-card {{
    width: 64px;
    height: 90px;
    border: 2px solid #38bdf8;
    box-shadow: 0 8px 20px rgba(56, 189, 248, 0.35);
  }}
  .card.mini {{
    width: 36px;
    height: 50px;
    border-radius: 6px;
    padding: 3px 4px;
    font-size: 12px;
  }}
  .card.back {{
    background: repeating-linear-gradient(
      45deg,
      #1e3a8a,
      #1e3a8a 5px,
      #1d4ed8 5px,
      #1d4ed8 10px
    );
    border: 1.5px solid #93c5fd;
  }}
  .card.slot {{
    background: rgba(15, 23, 42, 0.32);
    border: 1.5px dashed rgba(148, 163, 184, 0.42);
    box-shadow: none;
    color: rgba(148, 163, 184, 0.5);
    align-items: center;
    justify-content: center;
    font-size: 11px;
    font-weight: 600;
    animation: none;
  }}
  .card-top {{ font-size: 15px; line-height: 1; text-align: left; }}
  .card-center {{ font-size: 24px; line-height: 1; text-align: center; }}
  .card.mini .card-top {{ font-size: 11px; }}
  .card.mini .card-center {{ font-size: 15px; }}
  .hero-row {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 18px;
    z-index: 2;
  }}
  .hero-cards {{
    display: flex;
    gap: 8px;
  }}
  .hero-meta {{
    background: rgba(15, 23, 42, 0.85);
    border: 1.5px solid rgba(56, 189, 248, 0.45);
    border-radius: 14px;
    padding: 8px 16px;
    min-width: 215px;
    transition: border-color 0.25s ease, box-shadow 0.25s ease;
  }}
  .hero-meta.win {{
    border-color: #22c55e;
    box-shadow: 0 0 22px rgba(34, 197, 94, 0.55);
  }}
  .hero-meta.loss {{
    border-color: #ef4444;
    box-shadow: 0 0 22px rgba(239, 68, 68, 0.45);
  }}
  .hero-meta.tie {{
    border-color: #38bdf8;
    box-shadow: 0 0 22px rgba(56, 189, 248, 0.5);
  }}
  .action-badge {{
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.06em;
    color: #ffffff;
    animation: pulseGlow 1.8s infinite;
  }}
  .outcome-banner {{
    font-size: 12px;
    font-weight: 800;
    padding: 3px 10px;
    border-radius: 999px;
    margin-left: 6px;
    display: inline-block;
  }}
  .sim-bar {{
    margin-top: 10px;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 10px 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  button.ctrl-btn {{
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12.5px;
    font-weight: 700;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s, transform 0.1s;
  }}
  button.ctrl-btn:hover {{
    background: #334155;
    border-color: #fbbf24;
  }}
  button.ctrl-btn.primary {{
    background: linear-gradient(135deg, #2563eb, #0284c7);
    border-color: #38bdf8;
  }}
  button.ctrl-btn:active {{ transform: scale(0.97); }}
  select.speed-sel {{
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 8px;
    padding: 5px 8px;
    font-size: 12px;
  }}
  .sim-stats {{
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 12.5px;
    color: #cbd5e1;
  }}
  .sim-stats b {{ color: #fbbf24; }}
  .spark-wrap {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  canvas#spark {{
    background: #111827;
    border: 1px solid #334155;
    border-radius: 6px;
  }}
  @keyframes dealFlip {{
    0% {{ opacity: 0; transform: translateY(-28px) scale(0.82) rotateY(90deg); }}
    60% {{ opacity: 1; transform: translateY(2px) scale(1.03) rotateY(-8deg); }}
    100% {{ opacity: 1; transform: translateY(0) scale(1) rotateY(0deg); }}
  }}
  @keyframes chipBounce {{
    0% {{ transform: scale(0.88); opacity: 0.4; }}
    60% {{ transform: scale(1.06); opacity: 1; }}
    100% {{ transform: scale(1); }}
  }}
  @keyframes pulseGlow {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(251, 191, 36, 0.35); }}
    50% {{ box-shadow: 0 0 14px 2px rgba(251, 191, 36, 0.65); }}
  }}
</style>
</head>
<body>
  <div class="stage">
    <div class="felt-ring"></div>
    <div id="opponents" class="opponents-row"></div>

    <div class="center-zone">
      <div class="pot-pill">
        <span class="chip-dot"></span>
        <span>POT: $<span id="potVal"></span></span>
        <span style="color:#94a3b8;">|</span>
        <span>TO CALL: $<span id="callVal"></span></span>
      </div>
      <div id="board" class="board-row"></div>
    </div>

    <div class="hero-row">
      <div id="heroCards" class="hero-cards"></div>
      <div id="heroMeta" class="hero-meta">
        <div style="font-size:11px;color:#94a3b8;font-weight:700;letter-spacing:0.05em;">
          HERO SEAT · <span id="heroHandDesc"></span>
        </div>
        <div style="margin-top:6px;display:flex;align-items:center;flex-wrap:wrap;gap:4px;">
          <span id="actionBadge" class="action-badge"></span>
          <span id="outcomeBadge" class="outcome-banner" style="display:none;"></span>
        </div>
        <div style="margin-top:5px;font-size:11.5px;color:#cbd5e1;">
          ML Equity: <b style="color:#38bdf8;" id="mlEqLabel"></b>
          <span id="mcEqWrap" style="display:none;"> · Live MC: <b style="color:#fbbf24;" id="mcEqLabel"></b></span>
        </div>
      </div>
    </div>
  </div>

  <div class="sim-bar">
    <div class="controls">
      <button id="btnPlay" class="ctrl-btn primary">▶ Animate Rollouts</button>
      <button id="btnStep" class="ctrl-btn">⏭ Step</button>
      <button id="btnReset" class="ctrl-btn">↺ Reset</button>
      <select id="speedSel" class="speed-sel" title="Animation speed">
        <option value="950">Slow</option>
        <option value="520" selected>Normal</option>
        <option value="220">Fast</option>
      </select>
    </div>
    <div class="sim-stats">
      <span id="stepText">Ready (click <b>Animate Rollouts</b> to watch live runouts)</span>
    </div>
    <div class="spark-wrap">
      <canvas id="spark" width="170" height="38"></canvas>
    </div>
  </div>

<script>
  const DATA = {data_json};
  const SUITS = {{ s: "♠", h: "♥", d: "♦", c: "♣" }};
  const RED_SUITS = new Set(["h", "d"]);

  let frameIdx = -1;
  let timer = null;
  let eqHistory = [];

  function cardHtml(code, extraClass = "", delayMs = 0) {{
    const rank = code[0] === "T" ? "10" : code[0];
    const suit = code[1];
    const colorCls = RED_SUITS.has(suit) ? "red" : "black";
    return `
      <div class="card ${{colorCls}} ${{extraClass}}" style="animation-delay:${{delayMs}}ms">
        <div class="card-top">${{rank}}${{SUITS[suit]}}</div>
        <div class="card-center">${{SUITS[suit]}}</div>
      </div>
    `;
  }}

  function cardBackHtml(delayMs = 0) {{
    return `<div class="card mini back" style="animation-delay:${{delayMs}}ms"></div>`;
  }}

  function slotHtml(label) {{
    return `<div class="card slot">${{label}}</div>`;
  }}

  function drawSparkline() {{
    const canvas = document.getElementById("spark");
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Dashed cyan reference line for ML predicted equity
    const mlY = h - 4 - DATA.predictedEquity * (h - 8);
    ctx.strokeStyle = "#38bdf8";
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(0, mlY);
    ctx.lineTo(w, mlY);
    ctx.stroke();
    ctx.setLineDash([]);

    if (eqHistory.length === 0) return;

    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 2;
    ctx.beginPath();
    eqHistory.forEach((eq, i) => {{
      const x = (i / Math.max(1, DATA.frames.length - 1)) * (w - 10) + 5;
      const y = h - 4 - eq * (h - 8);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }});
    ctx.stroke();
  }}

  function renderInitial() {{
    document.getElementById("potVal").textContent = DATA.potSize.toFixed(0);
    document.getElementById("callVal").textContent = DATA.callAmount.toFixed(0);
    document.getElementById("heroHandDesc").textContent = DATA.handDesc;
    document.getElementById("mlEqLabel").textContent = (DATA.predictedEquity * 100).toFixed(1) + "%";
    document.getElementById("mcEqWrap").style.display = "none";

    const badge = document.getElementById("actionBadge");
    badge.textContent = DATA.action;
    badge.style.background = DATA.badgeColor;

    const outcomeBadge = document.getElementById("outcomeBadge");
    outcomeBadge.style.display = "none";
    document.getElementById("heroMeta").className = "hero-meta";

    // Hero hole cards
    document.getElementById("heroCards").innerHTML = DATA.heroCards
      .map((c, i) => cardHtml(c, "hero-card", i * 110))
      .join("");

    // Community cards
    const slotNames = ["FLOP 1", "FLOP 2", "FLOP 3", "TURN", "RIVER"];
    let boardHtml = "";
    for (let i = 0; i < 5; i++) {{
      if (i < DATA.boardCards.length) {{
        boardHtml += cardHtml(DATA.boardCards[i], "", 120 + i * 110);
      }} else {{
        boardHtml += slotHtml(slotNames[i]);
      }}
    }}
    document.getElementById("board").innerHTML = boardHtml;

    // Face-down opponents
    let oppHtml = "";
    for (let i = 0; i < DATA.numOpponents; i++) {{
      oppHtml += `
        <div class="seat">
          <div class="seat-label">OPPONENT ${{i + 1}}</div>
          <div class="mini-cards">${{cardBackHtml(i * 60)}}${{cardBackHtml(i * 60 + 50)}}</div>
          <div class="seat-hand-name">Hidden range</div>
        </div>
      `;
    }}
    document.getElementById("opponents").innerHTML = oppHtml;
    document.getElementById("stepText").innerHTML =
      "Ready · Cyan line = <b>ML Equity (" + (DATA.predictedEquity * 100).toFixed(1) + "%)</b>";
    eqHistory = [];
    drawSparkline();
  }}

  function renderFrame(idx) {{
    const f = DATA.frames[idx];
    const initialCount = DATA.boardCards.length;

    // Board with animated golden runout cards
    let boardHtml = "";
    for (let i = 0; i < 5; i++) {{
      const isRunout = i >= initialCount;
      boardHtml += cardHtml(
        f.full_board[i],
        isRunout ? "runout" : "",
        isRunout ? (i - initialCount) * 110 : 0
      );
    }}
    document.getElementById("board").innerHTML = boardHtml;

    // Opponents revealed
    const bestOppScore = Math.min(...f.opponents.map(o => o.score));
    let oppHtml = "";
    f.opponents.forEach((opp, i) => {{
      const oppWon = opp.score === bestOppScore && f.outcome === "LOSS";
      oppHtml += `
        <div class="seat ${{oppWon ? "winner" : ""}}">
          <div class="seat-label">OPP ${{opp.seat}} ${{oppWon ? "👑" : ""}}</div>
          <div class="mini-cards">
            ${{cardHtml(opp.cards[0], "mini", i * 45)}}
            ${{cardHtml(opp.cards[1], "mini", i * 45 + 45)}}
          </div>
          <div class="seat-hand-name">${{opp.hand_name}}</div>
        </div>
      `;
    }});
    document.getElementById("opponents").innerHTML = oppHtml;

    // Hero status & outcome glow
    document.getElementById("heroHandDesc").textContent = f.hero_hand_name;
    const heroMeta = document.getElementById("heroMeta");
    const outcomeBadge = document.getElementById("outcomeBadge");
    outcomeBadge.style.display = "inline-block";

    if (f.outcome === "WIN") {{
      heroMeta.className = "hero-meta win";
      outcomeBadge.style.background = "#16a34a";
      outcomeBadge.textContent = "✓ HERO WINS";
    }} else if (f.outcome === "TIE") {{
      heroMeta.className = "hero-meta tie";
      outcomeBadge.style.background = "#0284c7";
      outcomeBadge.textContent = "= SPLIT POT";
    }} else {{
      heroMeta.className = "hero-meta loss";
      outcomeBadge.style.background = "#dc2626";
      outcomeBadge.textContent = "✕ BEATEN";
    }}

    document.getElementById("mcEqWrap").style.display = "inline";
    document.getElementById("mcEqLabel").textContent = (f.running_equity * 100).toFixed(1) + "%";
    document.getElementById("stepText").innerHTML =
      `Rollout <b>${{f.step}}/${{DATA.frames.length}}</b> · ` +
      `<span style="color:#4ade80;">W:${{f.wins}}</span> ` +
      `<span style="color:#38bdf8;">T:${{f.ties}}</span> ` +
      `<span style="color:#f87171;">L:${{f.losses}}</span> · ` +
      `MC <b>${{(f.running_equity * 100).toFixed(1)}}%</b>`;

    eqHistory = DATA.frames.slice(0, idx + 1).map(item => item.running_equity);
    drawSparkline();
  }}

  function stopPlayback() {{
    if (timer !== null) {{
      clearInterval(timer);
      timer = null;
    }}
    document.getElementById("btnPlay").textContent = "▶ Animate Rollouts";
  }}

  function stepOnce() {{
    if (frameIdx + 1 >= DATA.frames.length) {{
      stopPlayback();
      return false;
    }}
    frameIdx += 1;
    renderFrame(frameIdx);
    return true;
  }}

  document.getElementById("btnPlay").addEventListener("click", () => {{
    if (timer !== null) {{
      stopPlayback();
      return;
    }}
    if (frameIdx + 1 >= DATA.frames.length) {{
      frameIdx = -1;
    }}
    const delay = parseInt(document.getElementById("speedSel").value, 10);
    document.getElementById("btnPlay").textContent = "⏸ Pause";
    stepOnce();
    timer = setInterval(() => {{
      if (!stepOnce()) stopPlayback();
    }}, delay);
  }});

  document.getElementById("btnStep").addEventListener("click", () => {{
    stopPlayback();
    if (frameIdx + 1 >= DATA.frames.length) frameIdx = -1;
    stepOnce();
  }});

  document.getElementById("btnReset").addEventListener("click", () => {{
    stopPlayback();
    frameIdx = -1;
    renderInitial();
  }});

  document.getElementById("speedSel").addEventListener("change", () => {{
    if (timer !== null) {{
      stopPlayback();
      document.getElementById("btnPlay").click();
    }}
  }});

  renderInitial();
</script>
</body>
</html>
"""


def build_equity_gauge_html(decision: EVDecision) -> str:
    """Render an animated Equity vs. Pot Odds visual bar with break-even threshold."""
    eq_pct = decision.equity * 100.0
    po_pct = decision.pot_odds * 100.0
    bar_color = "#22c55e" if decision.equity >= decision.pot_odds else "#ef4444"
    marker_html = (
        f"""
        <div style="
            position:absolute;
            left:{po_pct:.1f}%;
            top:-6px;
            bottom:-6px;
            width:3px;
            background:#fbbf24;
            box-shadow:0 0 8px #fbbf24;
        "></div>
        <div style="
            position:absolute;
            left:min(max({po_pct:.1f}%, 8%), 82%);
            top:-24px;
            transform:translateX(-50%);
            font-size:11px;
            font-weight:700;
            color:#fbbf24;
            white-space:nowrap;
        ">Pot Odds {po_pct:.1f}%</div>
        """
        if decision.call_amount > 0
        else ""
    )

    return f"""
    <div style="background:#0f172a;border:1px solid #334155;border-radius:12px;padding:28px 16px 14px;margin:6px 0 12px;">
      <div style="position:relative;height:22px;background:#1e293b;border-radius:999px;overflow:visible;">
        <div style="
            width:{eq_pct:.1f}%;
            height:100%;
            border-radius:999px;
            background:linear-gradient(90deg, {bar_color}, #38bdf8);
            transition:width 0.45s cubic-bezier(0.22, 1, 0.36, 1);
            box-shadow:0 0 14px rgba(56, 189, 248, 0.45);
        "></div>
        {marker_html}
      </div>
      <div style="display:flex;justify-content:space-between;margin-top:8px;font-size:12px;color:#94a3b8;">
        <span>0%</span>
        <span>Win Equity: <b style="color:#f8fafc;">{eq_pct:.1f}%</b> · Edge: <b style="color:{bar_color};">{decision.equity_edge * 100:+.1f}%</b></span>
        <span>100%</span>
      </div>
    </div>
    """


def build_calibration_chart(cal_bins: list[dict[str, float]]) -> plt.Figure:
    """Plot reliability diagram comparing predicted vs. observed Monte Carlo equity."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#111827")

    preds = [b["mean_predicted"] for b in cal_bins]
    actuals = [b["mean_actual"] for b in cal_bins]

    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect calibration")
    ax.plot(preds, actuals, marker="o", linewidth=2.2, color="#38bdf8", label="Trained ML model")
    ax.set_xlabel("Predicted Win Equity", color="#e2e8f0")
    ax.set_ylabel("Observed Monte Carlo Equity", color="#e2e8f0")
    ax.set_title("Test-Set Equity Calibration Curve", color="#f8fafc", fontweight="bold")
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(color="#334155", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    fig.tight_layout()
    return fig


def _init_session_defaults() -> None:
    defaults = PRESETS["Nut Flush Draw + Overcards (Flop)"]
    if "hero1" not in st.session_state:
        st.session_state.hero1 = CARD_TO_LABEL[defaults["hero1"]]
        st.session_state.hero2 = CARD_TO_LABEL[defaults["hero2"]]
        st.session_state.street = defaults["street"]
        st.session_state.flop1 = CARD_TO_LABEL[defaults["flop"][0]]
        st.session_state.flop2 = CARD_TO_LABEL[defaults["flop"][1]]
        st.session_state.flop3 = CARD_TO_LABEL[defaults["flop"][2]]
        st.session_state.turn = CARD_TO_LABEL[defaults["turn"]]
        st.session_state.opps = defaults["opps"]
        st.session_state.pot = defaults["pot"]
        st.session_state.call = defaults["call"]
        st.session_state.rollout_seed = 101


def _apply_preset(preset_name: str) -> None:
    p = PRESETS[preset_name]
    st.session_state.hero1 = CARD_TO_LABEL[p["hero1"]]
    st.session_state.hero2 = CARD_TO_LABEL[p["hero2"]]
    st.session_state.street = p["street"]
    st.session_state.flop1 = CARD_TO_LABEL[p["flop"][0]]
    st.session_state.flop2 = CARD_TO_LABEL[p["flop"][1]]
    st.session_state.flop3 = CARD_TO_LABEL[p["flop"][2]]
    st.session_state.turn = CARD_TO_LABEL[p["turn"]]
    st.session_state.opps = p["opps"]
    st.session_state.pot = p["pot"]
    st.session_state.call = p["call"]
    st.session_state.rollout_seed = st.session_state.get("rollout_seed", 101) + 7


def main() -> None:
    st.set_page_config(
        page_title="Poker Hand Strength & EV Predictor",
        page_icon="🃏",
        layout="wide",
    )
    _init_session_defaults()

    model = load_equity_model()
    metadata = load_metadata()

    st.title("🃏 Texas Hold'em Hand Strength & EV Advisor")
    st.caption(
        "Sub-millisecond ML Win Equity (`StreetSpecialized HistGradientBoostingRegressor`) · "
        "EV Decision Engine · Live Animated Monte Carlo Table"
    )

    with st.sidebar:
        st.header("Quick Presets")
        preset_choice = st.selectbox("Load example scenario", list(PRESETS.keys()))
        if st.button("Apply Preset", width="stretch"):
            _apply_preset(preset_choice)
            st.rerun()

        st.divider()
        st.header("Your Hole Cards")
        c1_col, c2_col = st.columns(2)
        with c1_col:
            hero1_label = st.selectbox("Hero Card 1", ALL_CARD_LABELS, key="hero1")
        with c2_col:
            hero2_label = st.selectbox("Hero Card 2", ALL_CARD_LABELS, key="hero2")

        st.header("Community Board")
        street_label = st.radio(
            "Current Street",
            ["Preflop (0 cards)", "Flop (3 cards)", "Turn (4 cards)"],
            key="street",
        )

        board_labels: list[str] = []
        if street_label != "Preflop (0 cards)":
            f1, f2, f3 = st.columns(3)
            with f1:
                fl1 = st.selectbox("Flop 1", ALL_CARD_LABELS, key="flop1")
            with f2:
                fl2 = st.selectbox("Flop 2", ALL_CARD_LABELS, key="flop2")
            with f3:
                fl3 = st.selectbox("Flop 3", ALL_CARD_LABELS, key="flop3")
            board_labels = [fl1, fl2, fl3]

            if street_label == "Turn (4 cards)":
                t1 = st.selectbox("Turn Card", ALL_CARD_LABELS, key="turn")
                board_labels.append(t1)

        st.divider()
        st.header("Table & Pot State")
        num_opponents = st.slider("Active Opponents", min_value=1, max_value=5, key="opps")
        pot_size = st.number_input("Current Pot Size ($)", min_value=0.0, step=10.0, key="pot")
        call_amount = st.number_input("Bet Amount to Call ($)", min_value=0.0, step=5.0, key="call")

        if st.button("🎲 Reshuffle Animation Rollouts", width="stretch"):
            st.session_state.rollout_seed += 13

    hole_cards = [LABEL_TO_CARD[hero1_label], LABEL_TO_CARD[hero2_label]]
    board_cards = [LABEL_TO_CARD[lbl] for lbl in board_labels]
    all_selected = hole_cards + board_cards

    # Duplicate card validation (Section 2.9)
    if len(set(all_selected)) != len(all_selected):
        dupes = sorted(
            {CARD_TO_LABEL[c] for c in all_selected if all_selected.count(c) > 1}
        )
        st.warning(
            f"⚠️ Duplicate card(s) selected: **{', '.join(dupes)}**. "
            "Every card on the table must be unique — please pick different cards in the sidebar."
        )
        st.stop()

    # Sub-millisecond ML prediction
    t0 = time.perf_counter()
    predicted_equity = predict_equity(model, hole_cards, board_cards, num_opponents)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    hand_desc = describe_hand(hole_cards, board_cards)
    decision = recommend_action(
        equity=predicted_equity,
        pot_size=float(pot_size),
        call_amount=float(call_amount),
    )
    rollout_frames = generate_animation_frames(
        hole_cards=hole_cards,
        board_cards=board_cards,
        num_opponents=int(num_opponents),
        num_frames=24,
        seed=int(st.session_state.rollout_seed),
    )

    # Interactive Animated Poker Table + Live Monte Carlo Playback
    table_html = build_animated_table_html(
        hole_cards=hole_cards,
        board_cards=board_cards,
        num_opponents=int(num_opponents),
        pot_size=float(pot_size),
        call_amount=float(call_amount),
        predicted_equity=predicted_equity,
        hand_desc=hand_desc,
        decision=decision,
        rollout_frames=rollout_frames,
    )
    components.html(table_html, height=455, scrolling=False)

    # Live Output Dashboard (Section 2.9)
    k1, k2, k3, k4 = st.columns([1.2, 1.1, 1.1, 1.3])
    with k1:
        st.metric(
            label="Predicted Win Equity",
            value=f"{predicted_equity * 100:.1f}%",
            delta=f"{infer_ms:.2f} ms inference",
            delta_color="off",
        )
    with k2:
        st.metric(
            label="Required Pot Odds",
            value=f"{decision.pot_odds * 100:.1f}%",
            delta=f"{decision.equity_edge * 100:+.1f}% edge",
        )
    with k3:
        st.metric(
            label="Expected Value (EV Call)",
            value=f"${decision.ev_call:+.2f}",
            delta="Profitable" if decision.ev_call >= 0 else "Negative EV",
            delta_color="normal" if decision.ev_call >= 0 else "inverse",
        )
    with k4:
        st.markdown(
            f"""
            <div style="
                background:{decision.badge_color};
                color:#ffffff;
                border-radius:12px;
                padding:12px 16px;
                text-align:center;
                box-shadow:0 6px 18px rgba(0,0,0,0.3);
            ">
              <div style="font-size:11px;opacity:0.9;letter-spacing:0.08em;font-weight:700;">
                RECOMMENDED ACTION
              </div>
              <div style="font-size:24px;font-weight:900;letter-spacing:0.05em;">
                {decision.action}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(build_equity_gauge_html(decision), unsafe_allow_html=True)
    st.info(f"**Decision Math:** {decision.rationale}")

    # Debug & Model Diagnostics Expanders
    with st.expander("🔍 Debug: Extracted Feature Vector Passed to ML Model"):
        feats = extract_features(hole_cards, board_cards, int(num_opponents))
        feat_df = pd.DataFrame(
            [{"Feature": k, "Value": v} for k, v in feats.items()]
        )
        st.dataframe(feat_df, width="stretch", hide_index=True)

    with st.expander("📊 Model Accuracy, Calibration & Poker Math Benchmarks"):
        m_col1, m_col2 = st.columns([1.1, 1.0])
        with m_col1:
            st.markdown(
                f"**Architecture:** `{metadata['best_model']}`  \n"
                f"**Overall Held-Out Test MAE:** `{metadata['test_metrics']['mae']:.4f}` "
                f"(target `< 0.04`)  \n"
                f"**Test RMSE:** `{metadata['test_metrics']['rmse']:.4f}` · "
                f"**Test R²:** `{metadata['test_metrics']['r2']:.4f}` · "
                f"**Calibration ECE:** `{metadata['test_metrics']['ece']:.4f}`  \n"
                f"**Benchmark Latency:** `{metadata['inference_latency_ms']:.3f} ms/hand`"
            )
            st.subheader("Per-Street Test Metrics")
            st.dataframe(pd.DataFrame(metadata["per_street_metrics"]).T, width="stretch")

            st.subheader("Poker Math Benchmarks")
            st.dataframe(pd.DataFrame(metadata["benchmarks"]), width="stretch", hide_index=True)
        with m_col2:
            cal_fig = build_calibration_chart(metadata["calibration_bins"])
            st.pyplot(cal_fig, width="stretch")
            plt.close(cal_fig)


if __name__ == "__main__":
    main()
