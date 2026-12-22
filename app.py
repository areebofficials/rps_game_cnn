import time
import random
import pickle
import threading
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="RPS AI Arcade",
    page_icon="🎮",
    layout="wide"
)

# ---------------- AESTHETIC NEON CSS ----------------
st.markdown("""
<style>
@import url('https://googleapis.com');

.stApp {
    background: radial-gradient(circle at top, #141830 0%, #090b16 100%);
    color: #ffffff;
    font-family: 'Poppins', sans-serif;
}

.main-title {
    font-family: 'Orbitron', sans-serif;
    text-align: center;
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #00f5d4, #00bbf9, #f15bb5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}

.sub-title {
    text-align: center;
    color: #94a3b8;
    font-size: 1rem;
    margin-bottom: 1.5rem;
}

.score-card {
    background: rgba(255, 255, 255, 0.05);
    border-radius: 16px;
    padding: 16px;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.3s ease;
}
.score-card:hover { transform: translateY(-4px); }

.win-box { border: 2px solid #00f5d4; box-shadow: 0 0 20px rgba(0, 245, 212, 0.25); }
.draw-box { border: 2px solid #fee440; box-shadow: 0 0 20px rgba(254, 228, 64, 0.2); }
.loss-box { border: 2px solid #f15bb5; box-shadow: 0 0 20px rgba(241, 91, 181, 0.25); }

.score-label {
    font-family: 'Orbitron', sans-serif;
    font-size: 0.9rem;
    letter-spacing: 2px;
    opacity: 0.85;
}
.score-num {
    font-family: 'Orbitron', sans-serif;
    font-size: 2.3rem;
    font-weight: 800;
    margin-top: 4px;
}

.arena-box {
    background: rgba(255, 255, 255, 0.04);
    border: 2px solid rgba(0, 187, 249, 0.4);
    border-radius: 20px;
    padding: 20px;
    min-height: 360px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
}

.ai-emoji {
    font-size: 7.5rem;
    animation: pulse 0.6s infinite alternate;
}

@keyframes pulse {
    from { transform: scale(0.95); }
    to { transform: scale(1.06); }
}

.banner-win {
    background: linear-gradient(90deg, rgba(0,245,212,0.2), rgba(0,187,249,0.2));
    border: 2px solid #00f5d4;
    border-radius: 14px;
    padding: 15px;
    text-align: center;
    font-family: 'Orbitron', sans-serif;
    font-size: 1.5rem;
    color: #00f5d4;
    margin-top: 15px;
}

.banner-loss {
    background: linear-gradient(90deg, rgba(241,91,181,0.2), rgba(155,93,229,0.2));
    border: 2px solid #f15bb5;
    border-radius: 14px;
    padding: 15px;
    text-align: center;
    font-family: 'Orbitron', sans-serif;
    font-size: 1.5rem;
    color: #f15bb5;
    margin-top: 15px;
}

.banner-draw {
    background: rgba(254,228,64,0.15);
    border: 2px solid #fee440;
    border-radius: 14px;
    padding: 15px;
    text-align: center;
    font-family: 'Orbitron', sans-serif;
    font-size: 1.5rem;
    color: #fee440;
    margin-top: 15px;
}
</style>
""", unsafe_allow_html=True)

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
if "wins" not in st.session_state:
    st.session_state.wins = 0
if "draws" not in st.session_state:
    st.session_state.draws = 0
if "losses" not in st.session_state:
    st.session_state.losses = 0
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_user_move" not in st.session_state:
    st.session_state.last_user_move = None
if "last_ai_move" not in st.session_state:
    st.session_state.last_ai_move = None
if "last_conf" not in st.session_state:
    st.session_state.last_conf = 0.0
if "trigger_fx" not in st.session_state:
    st.session_state.trigger_fx = None

# ---------------- THREAD-SAFE FRAME BUFFER ----------------
class FrameBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None

    def update(self, img):
        with self.lock:
            self.frame = img.copy()

    def get(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

if "frame_buffer" not in st.session_state:
    st.session_state.frame_buffer = FrameBuffer()

frame_buffer = st.session_state.frame_buffer

def video_frame_callback(frame):
    img = frame.to_ndarray(format="bgr24")
    img = cv2.flip(img, 1)  # Mirror effect for natural hand alignment
    frame_buffer.update(img)
    
    # Draw subtle target guide box on live feed
    h, w, _ = img.shape
    box_size = int(min(h, w) * 0.65)
    x1 = (w - box_size) // 2
    y1 = (h - box_size) // 2
    x2, y2 = x1 + box_size, y1 + box_size
    cv2.rectangle(img, (x1, y1), (x2, y2), (212, 245, 0), 3)
    cv2.putText(img, "PLACE HAND INSIDE BOX", (x1 + 10, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (212, 245, 0), 2)
    return frame.from_ndarray(img, format="bgr24")

# ---------------- SOUND & SPRINKLES JS ----------------
def play_effects(outcome):
    if outcome == "win":
        js = """
        <script src="https://jsdelivr.net"></script>
        <script>
            // Sprinkles / Confetti burst
            confetti({ particleCount: 130, spread: 85, origin: { y: 0.6 } });
            setTimeout(() => confetti({ particleCount: 80, spread: 100, origin: { y: 0.5 } }), 250);

            // Happy Victory Synth Sound
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const notes = [523.25, 659.25, 783.99, 1046.50];
            notes.forEach((freq, i) => {
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = 'triangle';
                osc.frequency.setValueAtTime(freq, ctx.currentTime + i * 0.11);
                gain.gain.setValueAtTime(0.25, ctx.currentTime + i * 0.11);
                gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + i * 0.11 + 0.35);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(ctx.currentTime + i * 0.11);
                osc.stop(ctx.currentTime + i * 0.11 + 0.35);
            });
        </script>
        """
        components.html(js, height=0)
    elif outcome == "loss":
        js = """
        <script src="https://jsdelivr.net"></script>
        <script>
            // Subtle dark/purple sprinkles for AI win
            confetti({ particleCount: 60, spread: 60, colors: ['#f15bb5', '#9b5de5', '#3a0ca3'], origin: { y: 0.6 } });

            // Sad Descending Trombone-style Synth Sound
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const notes = [392.00, 369.99, 349.23, 311.13];
            notes.forEach((freq, i) => {
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = 'sawtooth';
                osc.frequency.setValueAtTime(freq, ctx.currentTime + i * 0.22);
                gain.gain.setValueAtTime(0.18, ctx.currentTime + i * 0.22);
                gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + i * 0.22 + 0.45);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(ctx.currentTime + i * 0.22);
                osc.stop(ctx.currentTime + i * 0.22 + 0.45);
            });
        </script>
        """
        components.html(js, height=0)

# ---------------- HEADER & 3 SCOREBOARD BOXES ----------------
st.markdown('<div class="main-title">⚡ ROCK · PAPER · SCISSORS AI ⚡</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Show your hand in the scanner box — 3-second auto-scan vs Random AI!</div>', unsafe_allow_html=True)

s1, s2, s3 = st.columns(3)
with s1:
    st.markdown(f"""
    <div class="score-card win-box">
        <div class="score-label" style="color:#00f5d4;">🏆 YOUR WINS</div>
        <div class="score-num">{st.session_state.wins}</div>
    </div>
    """, unsafe_allow_html=True)
with s2:
    st.markdown(f"""
    <div class="score-card draw-box">
        <div class="score-label" style="color:#fee440;">🤝 DRAWS</div>
        <div class="score-num">{st.session_state.draws}</div>
    </div>
    """, unsafe_allow_html=True)
with s3:
    st.markdown(f"""
    <div class="score-card loss-box">
        <div class="score-label" style="color:#f15bb5;">🤖 AI WINS</div>
        <div class="score-num">{st.session_state.losses}</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ---------------- TWO ARENA BOXES (USER SCANNER vs AI SPINNER) ----------------
col_left, col_right = st.columns(2, gap="large")

with col_left:
    st.markdown("#### 📷 YOUR LIVE HAND SCANNER")
    rtc_config = RTCConfiguration({"iceServers": [{"urls": ["stun:https://google.com"]}]})
    webrtc_streamer(
        key="rps-cam",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=rtc_config,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with col_right:
    st.markdown("#### 🎰 AI RANDOM SPINNER")
    ai_display = st.empty()
    
