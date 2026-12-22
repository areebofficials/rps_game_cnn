import time
import random
import pickle
import numpy as np
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf

st.set_page_config(page_title="RPS AI Arcade", page_icon="🎮", layout="wide")

# ---------------- AESTHETIC NEON CSS ----------------
css_code = (
    "<style>"
    "@import url('https://googleapis.com');"
    ".stApp { background: radial-gradient(circle at top, #141830 0%, #090b16 100%); color: #ffffff; font-family: 'Poppins', sans-serif; }"
    ".main-title { font-family: 'Orbitron', sans-serif; text-align: center; font-size: 2.5rem; font-weight: 800; "
    "background: linear-gradient(90deg, #00f5d4, #00bbf9, #f15bb5); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.2rem; }"
    ".sub-title { text-align: center; color: #94a3b8; font-size: 1rem; margin-bottom: 1.5rem; }"
    ".score-card { background: rgba(255, 255, 255, 0.05); border-radius: 16px; padding: 16px; text-align: center; backdrop-filter: blur(10px); transition: transform 0.25s ease; }"
    ".score-card:hover { transform: translateY(-4px); }"
    ".win-box { border: 2px solid #00f5d4; box-shadow: 0 0 20px rgba(0, 245, 212, 0.25); }"
    ".draw-box { border: 2px solid #fee440; box-shadow: 0 0 20px rgba(254, 228, 64, 0.2); }"
    ".loss-box { border: 2px solid #f15bb5; box-shadow: 0 0 20px rgba(241, 91, 181, 0.25); }"
    ".score-label { font-family: 'Orbitron', sans-serif; font-size: 0.9rem; letter-spacing: 2px; opacity: 0.85; }"
    ".score-num { font-family: 'Orbitron', sans-serif; font-size: 2.3rem; font-weight: 800; margin-top: 4px; }"
    ".arena-box { background: rgba(255, 255, 255, 0.04); border: 2px solid rgba(0, 187, 249, 0.45); border-radius: 20px; "
    "padding: 25px; min-height: 360px; display: flex; flex-direction: column; align-items: center; justify-content: center; "
    "box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45); text-align: center; }"
    ".ai-emoji { font-size: 7.5rem; animation: pulse 0.45s infinite alternate; }"
    "@keyframes pulse { from { transform: scale(0.92); } to { transform: scale(1.08); } }"
    ".banner-win { background: linear-gradient(90deg, rgba(0,245,212,0.2), rgba(0,187,249,0.2)); border: 2px solid #00f5d4; "
    "border-radius: 14px; padding: 15px; text-align: center; font-family: 'Orbitron', sans-serif; font-size: 1.3rem; color: #00f5d4; margin-top: 15px; }"
    ".banner-loss { background: linear-gradient(90deg, rgba(241,91,181,0.2), rgba(155,93,229,0.2)); border: 2px solid #f15bb5; "
    "border-radius: 14px; padding: 15px; text-align: center; font-family: 'Orbitron', sans-serif; font-size: 1.3rem; color: #f15bb5; margin-top: 15px; }"
    ".banner-draw { background: rgba(254,228,64,0.15); border: 2px solid #fee440; "
    "border-radius: 14px; padding: 15px; text-align: center; font-family: 'Orbitron', sans-serif; font-size: 1.3rem; color: #fee440; margin-top: 15px; }"
    "</style>"
)
st.markdown(css_code, unsafe_allow_html=True)

# ---------------- LOAD .PKL MODEL ----------------
@st.cache_resource
def load_rps_model():
    with open("rps_cnn_model.pkl", "rb") as f:
        bundle = pickle.load(f)
    model = tf.keras.models.model_from_json(bundle["architecture"])
    model.set_weights(bundle["weights"])
    return model, bundle["img_size"], bundle["classes"]

model, IMG_SIZE, CLASSES = load_rps_model()

EMOJI_MAP = {
    "rock": "✊",
    "paper": "✋",
    "scissors": "✌️"
}

# ---------------- SESSION STATE ----------------
defaults = {
    "wins": 0,
    "draws": 0,
    "losses": 0,
    "last_result": None,
    "last_user_move": None,
    "last_ai_move": None,
    "last_source": "",
    "trigger_fx": None,
    "last_cam_bytes": None
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------------- SOUND & SPRINKLES JS ----------------
def play_effects(outcome):
    if outcome == "win":
        js = (
            '<script src="https://jsdelivr.net"></script>'
            '<script>'
            'confetti({ particleCount: 140, spread: 90, origin: { y: 0.6 } });'
            'setTimeout(() => confetti({ particleCount: 90, spread: 110, origin: { y: 0.5 } }), 250);'
            'const ctx = new (window.AudioContext || window.webkitAudioContext)();'
            'const notes = [523.25, 659.25, 783.99, 1046.50];'
            'notes.forEach((freq, i) => {'
            '  const osc = ctx.createOscillator(); const gain = ctx.createGain();'
            '  osc.type = "triangle"; osc.frequency.setValueAtTime(freq, ctx.currentTime + i * 0.11);'
            '  gain.gain.setValueAtTime(0.25, ctx.currentTime + i * 0.11);'
            '  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + i * 0.11 + 0.35);'
            '  osc.connect(gain); gain.connect(ctx.destination);'
            '  osc.start(ctx.currentTime + i * 0.11); osc.stop(ctx.currentTime + i * 0.11 + 0.35);'
            '});'
            '</script>'
        )
        components.html(js, height=0)
    elif outcome == "loss":
        js = (
            '<script src="https://jsdelivr.net"></script>'
            '<script>'
            'confetti({ particleCount: 65, spread: 65, colors: ["#f15bb5", "#9b5de5", "#3a0ca3"], origin: { y: 0.6 } });'
            'const ctx = new (window.AudioContext || window.webkitAudioContext)();'
            'const notes = [392.00, 369.99, 349.23, 311.13];'
            'notes.forEach((freq, i) => {'
            '  const osc = ctx.createOscillator(); const gain = ctx.createGain();'
            '  osc.type = "sawtooth"; osc.frequency.setValueAtTime(freq, ctx.currentTime + i * 0.22);'
            '  gain.gain.setValueAtTime(0.18, ctx.currentTime + i * 0.22);'
            '  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + i * 0.22 + 0.45);'
            '  osc.connect(gain); gain.connect(ctx.destination);'
            '  osc.start(ctx.currentTime + i * 0.22); osc.stop(ctx.currentTime + i * 0.22 + 0.45);'
            '});'
            '</script>'
        )
        components.html(js, height=0)

# ---------------- PLAY ROUND FUNCTION ----------------
def play_round(user_move, source_label, ai_placeholder):
    spin_choices = ["rock", "paper", "scissors"]
    steps = 15  # 15 * 0.2s = 3.0 seconds spin
    for step in range(steps):
        remaining = 3 - int(step * 0.2)
        current_spin = spin_choices[step % 3]
        ai_placeholder.markdown(
            f'<div class="arena-box" style="border-color:#f15bb5;">'
            f'<div class="ai-emoji">{EMOJI_MAP[current_spin]}</div>'
            f'<h2 style="font-family:Orbitron,sans-serif; color:#f15bb5; margin-top:15px;">SPINNING... {remaining}s</h2>'
            f'<p style="color:#94a3b8;">You chose {EMOJI_MAP[user_move]} {user_move.upper()}</p></div>',
            unsafe_allow_html=True
        )
        time.sleep(0.2)

    ai_move = random.SystemRandom().choice(spin_choices)

    if user_move == ai_move:
        outcome = "draw"
        st.session_state.draws += 1
    elif (
        (user_move == "rock" and ai_move == "scissors") or
        (user_move == "paper" and ai_move == "rock") or
        (user_move == "scissors" and ai_move == "paper")
    ):
        outcome = "win"
        st.session_state.wins += 1
    else:
        outcome = "loss"
        st.session_state.losses += 1

    st.session_state.last_result = outcome
    st.session_state.last_user_move = user_move
    st.session_state.last_ai_move = ai_move
    st.session_state.last_source = source_label
    st.session_state.trigger_fx = outcome
    st.rerun()

# ---------------- HEADER & 3 SCOREBOARD BOXES ----------------
st.markdown('<div class="main-title">⚡ ROCK · PAPER · SCISSORS AI ⚡</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Click a photo with your camera OR pick Rock, Paper, Scissors directly below!</div>', unsafe_allow_html=True)

s1, s2, s3 = st.columns(3)
with s1:
    st.markdown(
        f'<div class="score-card win-box"><div class="score-label" style="color:#00f5d4;">🏆 YOUR WINS</div>'
        f'<div class="score-num">{st.session_state.wins}</div></div>',
        unsafe_allow_html=True
    )
with s2:
    st.markdown(
        f'<div class="score-card draw-box"><div class="score-label" style="color:#fee440;">🤝 DRAWS</div>'
        f'<div class="score-num">{st.session_state.draws}</div></div>',
        unsafe_allow_html=True
    )
with s3:
    st.markdown(
        f'<div class="score-card loss-box"><div class="score-label" style="color:#f15bb5;">🤖 AI WINS</div>'
        f'<div class="score-num">{st.session_state.losses}</div></div>',
        unsafe_allow_html=True
    )

st.write("")

# ---------------- TWO ARENA BOXES ----------------
col_left, col_right = st.columns(2, gap="large")

with col_left:
    st.markdown("#### 📷 YOUR MOVE (CAMERA OR QUICK PICK)")
    cam_photo = st.camera_input("Take a photo of your hand", label_visibility="collapsed")
    
    st.markdown("**Or select directly without camera:**")
    b1, b2, b3 = st.columns(3)
    with b1:
        pick_rock = st.button("✊ ROCK", use_container_width=True)
    with b2:
        pick_paper = st.button("✋ PAPER", use_container_width=True)
    with b3:
        pick_scissors = st.button("✌️ SCISSORS", use_container_width=True)

with col_right:
    st.markdown("#### 🎰 AI RANDOM SPINNER")
    ai_display = st.empty()
    idle_emoji = EMOJI_MAP[st.session_state.last_ai_move] if st.session_state.last_ai_move else "🎲"
    idle_label = st.session_state.last_ai_move.upper() if st.session_state.last_ai_move else "READY TO SPIN"
    ai_display.markdown(
        f'<div class="arena-box"><div class="ai-emoji">{idle_emoji}</div>'
        f'<h2 style="font-family:Orbitron,sans-serif; color:#00bbf9; margin-top:15px;">{idle_label}</h2>'
