"""
German Speech Translator - Professional UI (Fixed)
File: G:\Ahmad_projects\German_English_Helper\src\app.py
Run: streamlit run app.py
"""

import streamlit as st
import whisper
import tempfile
import os
import time
from pathlib import Path
from transformers import MarianMTModel, MarianTokenizer

st.set_page_config(
    page_title="German Speech Translator",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background: #f0f2f8 !important;
    font-family: 'Inter', sans-serif;
}
#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"] { display: none !important; }

[data-testid="stSidebar"] > div:first-child {
    background: #ffffff !important;
    border-right: 1px solid #e8eaf0;
}
[data-testid="block-container"] {
    padding: 0 !important;
    max-width: 100% !important;
}
section.main > div { padding: 0 !important; }

/* ─── HERO ─────────────────────────────────────── */
.hero {
    background: linear-gradient(135deg, #6c3ff5 0%, #9b5de5 45%, #c77dff 80%, #e0aaff 100%);
    padding: 2.8rem 2rem 3.2rem;
    text-align: center;
    border-radius: 0 0 2.5rem 2.5rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(ellipse at 20% 50%, rgba(255,255,255,0.15) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 20%, rgba(255,255,255,0.1) 0%, transparent 50%);
    pointer-events: none;
}
.hero-icon  { font-size: 2.8rem; display: block; margin-bottom: 0.5rem; }
.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: 2.5rem; font-weight: 800; color: #fff;
    letter-spacing: -0.5px; margin-bottom: 0.35rem;
    text-shadow: 0 2px 20px rgba(0,0,0,0.2);
}
.hero-sub   { font-size: 1.05rem; color: rgba(255,255,255,0.88); }

/* ─── FEATURE CARDS ────────────────────────────── */
.feature-cards { display: flex; gap: 1rem; padding: 0 2rem; margin-bottom: 1rem; }
.fcard {
    flex: 1; background: #fff; border-radius: 1rem;
    padding: 1.2rem 1.4rem; border: 2px solid transparent;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    display: flex; align-items: flex-start; gap: 0.85rem;
    transition: all 0.2s;
}
.fcard.active { border-color: #6c3ff5; background: #faf8ff; box-shadow: 0 6px 24px rgba(108,63,245,0.18); }
.fcard-icon {
    width: 44px; height: 44px; border-radius: 11px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem; flex-shrink: 0;
}
.fcard-icon.mic  { background: linear-gradient(135deg, #ede9fe, #ddd6fe); }
.fcard-icon.file { background: linear-gradient(135deg, #dbeafe, #bfdbfe); }
.fcard-icon.text { background: linear-gradient(135deg, #e0e7ff, #c7d2fe); }
.fcard-title { font-family:'Outfit',sans-serif; font-size:1rem; font-weight:700; color:#1e1b4b; margin-bottom:0.15rem; }
.fcard-desc  { font-size:0.82rem; color:#6b7280; line-height:1.4; }

/* ─── NAV BUTTONS (styled as tabs) ─────────────── */
div[data-testid="stHorizontalBlock"] > div {
    padding: 0 0.4rem !important;
}
div[data-testid="stHorizontalBlock"] .stButton > button {
    background: #f3f4f8 !important;
    color: #6b7280 !important;
    border: 1.5px solid #e5e7eb !important;
    border-radius: 10px !important;
    padding: 0.5rem 1rem !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    width: 100% !important;
    box-shadow: none !important;
    transition: all 0.2s !important;
    height: auto !important;
    opacity: 1 !important;
}
div[data-testid="stHorizontalBlock"] .stButton > button:hover {
    background: #ede9fe !important;
    border-color: #c4b5fd !important;
    color: #6c3ff5 !important;
    transform: none !important;
}

/* ─── CONTENT SECTION ───────────────────────────── */
.content-wrap {
    background: #fff;
    border-radius: 1.5rem;
    margin: 0.5rem 2rem 1.5rem;
    padding: 2rem 2rem 1.5rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.07);
}

/* ─── MIC BUTTON ────────────────────────────────── */
.mic-wrapper {
    display: flex; flex-direction: column;
    align-items: center; padding: 1.5rem 0 1rem; gap: 1.1rem;
}
.mic-ring-outer {
    width: 130px; height: 130px; border-radius: 50%;
    background: linear-gradient(135deg, #6c3ff5, #c77dff);
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 0 0 12px rgba(108,63,245,0.12), 0 0 0 26px rgba(108,63,245,0.06);
    animation: pulse 2.5s ease-in-out infinite;
}
@keyframes pulse {
    0%,100% { box-shadow: 0 0 0 12px rgba(108,63,245,0.12), 0 0 0 26px rgba(108,63,245,0.06); }
    50%      { box-shadow: 0 0 0 18px rgba(108,63,245,0.18), 0 0 0 34px rgba(108,63,245,0.08); }
}
.mic-inner {
    width: 96px; height: 96px; border-radius: 50%;
    background: linear-gradient(135deg, #7c4dff, #b47aff);
    display: flex; align-items: center; justify-content: center;
    font-size: 2.6rem;
    box-shadow: inset 0 -4px 12px rgba(0,0,0,0.2);
}
.mic-label { font-family:'Outfit',sans-serif; font-size:1.15rem; font-weight:600; color:#374151; }

/* ─── RESULT BOXES ──────────────────────────────── */
.rbox {
    border-radius: 1rem; padding: 1.2rem 1.5rem;
    margin-bottom: 1rem; border: 1.5px solid #e5e7eb;
}
.rbox.german  { border-color: #fbbf24; background: linear-gradient(135deg, #fffbeb, #fef9e7); }
.rbox.english { border-color: #60a5fa; background: linear-gradient(135deg, #eff6ff, #e8f2ff); }
.rbox-header {
    display: flex; align-items: center; gap: 0.5rem;
    font-family:'Outfit',sans-serif; font-size:0.95rem;
    font-weight:700; color:#374151; margin-bottom:0.55rem;
}
.rbox-text { font-size:1.06rem; color:#1f2937; line-height:1.65; }

/* ─── ACTION BUTTONS ────────────────────────────── */
.action-btn-wrap { padding: 0 0 0.5rem; }
.action-btn-wrap .stButton > button {
    background: linear-gradient(135deg, #6c3ff5, #9b5de5) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.7rem 2rem !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    width: 100% !important;
    box-shadow: 0 4px 14px rgba(108,63,245,0.35) !important;
    transition: all 0.2s !important;
    height: auto !important;
    opacity: 1 !important;
}
.action-btn-wrap .stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 22px rgba(108,63,245,0.45) !important;
}

/* ─── SIDEBAR ────────────────────────────────────── */
.sb-section {
    background: #f8f9fc; border-radius: 12px;
    padding: 1rem 1.1rem; margin-bottom: 1rem;
    border: 1px solid #e8eaf0;
}
.sb-title {
    font-family:'Outfit',sans-serif; font-size:0.73rem; font-weight:700;
    color:#9ca3af; letter-spacing:1.3px; text-transform:uppercase; margin-bottom:0.75rem;
}
.sb-row {
    display:flex; align-items:center; gap:0.5rem;
    padding:0.38rem 0; font-size:0.88rem; color:#374151;
    border-bottom:1px solid #f0f0f5;
}
.sb-row:last-child { border-bottom:none; }

/* ─── MISC ───────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed #c4b5fd !important;
    border-radius: 14px !important;
    background: #faf8ff !important;
}
textarea { border-radius:12px !important; border-color:#e0e7ff !important; }
.tip-box {
    background:#faf8ff; border:1.5px solid #e0e7ff;
    border-radius:12px; padding:1rem 1.3rem; margin-top:0.5rem;
}
.tip-title { font-family:'Outfit',sans-serif; font-weight:700; color:#6c3ff5; margin-bottom:0.4rem; font-size:0.92rem; }
.tip-item  { font-size:0.85rem; color:#6b7280; padding:0.2rem 0; }
.footer {
    text-align:center; padding:1.2rem 2rem;
    color:#9ca3af; font-size:0.85rem;
    border-top:1px solid #e8eaf0; margin:0 2rem 1rem;
}
.section-title {
    font-family:'Outfit',sans-serif; font-size:1.25rem;
    font-weight:700; color:#1e1b4b; margin-bottom:1rem;
}
</style>
""", unsafe_allow_html=True)


# ── MODELS ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_whisper_model(size="small"):
    os.environ["PATH"] = r"G:\ffmpeg\bin" + os.pathsep + os.environ.get("PATH", "")
    return whisper.load_model(size)

@st.cache_resource(show_spinner=False)
def load_translation_model():
    tok   = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-de-en")
    model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-de-en")
    return tok, model

def transcribe_audio(model, path):
    return model.transcribe(path, language="de", fp16=False)["text"].strip()

def translate(text, tok, model):
    if not text.strip(): return ""
    inp = tok([text], return_tensors="pt", padding=True, truncation=True, max_length=512)
    return tok.decode(model.generate(**inp)[0], skip_special_tokens=True).strip()

def run_pipeline(audio_bytes, suffix, wm, tok, tm):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(audio_bytes); path = f.name
    try:
        t0=time.time(); de=transcribe_audio(wm, path); t1=round(time.time()-t0,2)
        t0=time.time(); en=translate(de, tok, tm);     t2=round(time.time()-t0,2)
        return de, en, t1, t2
    finally:
        os.unlink(path)

def show_results(de, en, t1, t2, ks=""):
    st.markdown(f"""
    <div class="rbox german">
        <div class="rbox-header">🇩🇪 &nbsp;German Text</div>
        <div class="rbox-text">{de or "⚠️ Nothing detected — speak louder."}</div>
    </div>
    <div class="rbox english">
        <div class="rbox-header">🇬🇧 &nbsp;English Translation</div>
        <div class="rbox-text">{en or "—"}</div>
    </div>
    """, unsafe_allow_html=True)
    if en:
        st.text_area("📋 Copy:", value=en, height=70, key=f"cp_{ks}")
        st.caption(f"⏱ ASR: {t1}s · Translation: {t2}s · Total: {round(t1+t2,2)}s")


# ── SESSION STATE ───────────────────────────────────────────────
if "tab" not in st.session_state:
    st.session_state.tab = 0


# ── SIDEBAR ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sb-section"><div class="sb-title">⚙️ &nbsp;Settings</div>', unsafe_allow_html=True)
    whisper_size = st.selectbox("🎙️ Whisper Model", ["tiny","base","small","medium"], index=2)
    st.markdown('</div>', unsafe_allow_html=True)

    p,s,q,d = {"tiny":("39M","Fastest ⚡","Good","🟡"),
               "base":("74M","Fast ⚡","Better","🟡"),
               "small":("244M","Medium","Great ✅","🟢"),
               "medium":("769M","Slower","Best 🏆","🟢")}[whisper_size]
    st.markdown(f"""
    <div class="sb-section">
        <div class="sb-title">📊 &nbsp;Model Info</div>
        <div class="sb-row">🧠 &nbsp;Parameters: <strong>{p}</strong></div>
        <div class="sb-row">⚡ &nbsp;Speed: <strong>{s}</strong></div>
        <div class="sb-row">{d} &nbsp;Quality: <strong>{q}</strong></div>
    </div>
    <div class="sb-section">
        <div class="sb-title">🔄 &nbsp;Pipeline</div>
        <div class="sb-row">🎤 &nbsp;Capture German audio</div>
        <div class="sb-row">🔊 &nbsp;Whisper → German text</div>
        <div class="sb-row">🌐 &nbsp;Helsinki-NLP → English</div>
    </div>
    """, unsafe_allow_html=True)


# ── HERO ────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <span class="hero-icon">🎙️</span>
    <div class="hero-title">German Speech Translator</div>
    <div class="hero-sub">Speak German &rarr; Instantly Translate to English</div>
</div>
""", unsafe_allow_html=True)


# ── FEATURE CARDS (visual only) ─────────────────────────────────
t = st.session_state.tab
a = ["","",""];  a[t] = " active"
st.markdown(f"""
<div class="feature-cards">
    <div class="fcard{a[0]}">
        <div class="fcard-icon mic">🎙️</div>
        <div><div class="fcard-title">Live Speech</div>
        <div class="fcard-desc">Speak German using your microphone.</div></div>
    </div>
    <div class="fcard{a[1]}">
        <div class="fcard-icon file">📂</div>
        <div><div class="fcard-title">Upload Audio</div>
        <div class="fcard-desc">Upload German audio file.</div></div>
    </div>
    <div class="fcard{a[2]}">
        <div class="fcard-icon text">⌨️</div>
        <div><div class="fcard-title">Type Translation</div>
        <div class="fcard-desc">Type German text and translate.</div></div>
    </div>
</div>
""", unsafe_allow_html=True)


# ── NAV BUTTONS ─────────────────────────────────────────────────
n1, n2, n3 = st.columns(3)
with n1:
    if st.button("🎙️  Live Speech",     key="n0"): st.session_state.tab=0; st.rerun()
with n2:
    if st.button("📂  Upload Audio",    key="n1"): st.session_state.tab=1; st.rerun()
with n3:
    if st.button("⌨️  Type Translation",key="n2"): st.session_state.tab=2; st.rerun()

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

# ── CONTENT WHITE CARD WRAPPER (background only — no widget wrapping) ──
st.markdown('<div class="content-wrap">', unsafe_allow_html=True)


# ════════════════════════════════════════════════
# TAB 0 — LIVE MIC
# ════════════════════════════════════════════════
if st.session_state.tab == 0:
    st.markdown("""
    <div class="mic-wrapper">
        <div class="mic-ring-outer"><div class="mic-inner">🎙️</div></div>
        <div class="mic-label">Tap to Start Recording</div>
    </div>
    """, unsafe_allow_html=True)

    audio_input = st.audio_input("Record", label_visibility="collapsed")

    if audio_input:
        st.audio(audio_input)
        st.markdown('<div class="action-btn-wrap">', unsafe_allow_html=True)
        clicked = st.button("🌐  Translate Now", key="live_btn")
        st.markdown('</div>', unsafe_allow_html=True)

        if clicked:
            with st.spinner("⏳ Loading AI models (first run ~30s)..."):
                wm = load_whisper_model(whisper_size)
                tok, tm = load_translation_model()
            with st.spinner("🎤 Recognising German speech..."):
                de, en, t1, t2 = run_pipeline(audio_input.read(), ".wav", wm, tok, tm)
            show_results(de, en, t1, t2, "live")
    else:
        st.markdown("""
        <div class="tip-box">
            <div class="tip-title">💡 Tips for Best Results</div>
            <div class="tip-item">🎤 &nbsp;Speak clearly at normal speed</div>
            <div class="tip-item">⏱ &nbsp;Keep recordings under 60 seconds</div>
            <div class="tip-item">🌐 &nbsp;Use Chrome or Edge browser</div>
            <div class="tip-item">🔒 &nbsp;Allow microphone permission when prompted</div>
            <div class="tip-item">⚙️ &nbsp;Use <strong>small</strong> or <strong>medium</strong> model for best accuracy</div>
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════
# TAB 1 — UPLOAD
# ════════════════════════════════════════════════
elif st.session_state.tab == 1:
    st.markdown('<div class="section-title">📂 Upload a German Audio File</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Supported: MP3, WAV, FLAC, OGG, M4A",
        type=["mp3","wav","flac","ogg","m4a"]
    )
    if uploaded:
        st.audio(uploaded)
        c1, c2 = st.columns(2)
        c1.metric("File", uploaded.name)
        c2.metric("Size", f"{round(uploaded.size/1024,1)} KB")

        st.markdown('<div class="action-btn-wrap">', unsafe_allow_html=True)
        clicked = st.button("🚀  Transcribe & Translate", key="up_btn")
        st.markdown('</div>', unsafe_allow_html=True)

        if clicked:
            with st.spinner("Loading models..."):
                wm = load_whisper_model(whisper_size)
                tok, tm = load_translation_model()
            with st.spinner("🔊 Processing audio..."):
                de, en, t1, t2 = run_pipeline(uploaded.read(), Path(uploaded.name).suffix, wm, tok, tm)
            show_results(de, en, t1, t2, "up")
    else:
        st.markdown("""
        <div class="tip-box">
            <div class="tip-title">📂 Supported Formats</div>
            <div class="tip-item">🎵 &nbsp;MP3, WAV, FLAC, OGG, M4A</div>
            <div class="tip-item">🎓 &nbsp;Works with lectures, podcasts, voice memos</div>
            <div class="tip-item">📏 &nbsp;Best results under 5 minutes per file</div>
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════
# TAB 2 — TYPE TEXT
# ════════════════════════════════════════════════
elif st.session_state.tab == 2:
    st.markdown('<div class="section-title">⌨️ Type or Paste German Text</div>', unsafe_allow_html=True)
    german_input = st.text_area(
        "German text",
        placeholder="Guten Morgen, wie geht es Ihnen?",
        height=140,
        label_visibility="collapsed"
    )

    st.markdown("**Try an example:**")
    e1, e2, e3 = st.columns(3)
    examples = [
        ("📅 University", "Die Vorlesung beginnt um neun Uhr morgens im Hörsaal B."),
        ("🚉 Transport",  "Der Zug nach München fährt auf Gleis sieben ab."),
        ("🏥 Medical",    "Bitte nehmen Sie die Tabletten dreimal täglich nach dem Essen."),
    ]
    for col, (label, text) in zip([e1, e2, e3], examples):
        if col.button(label, key=f"ex_{label}"):
            german_input = text
            st.rerun()

    if german_input:
        st.markdown('<div class="action-btn-wrap">', unsafe_allow_html=True)
        clicked = st.button("🌐  Translate", key="txt_btn")
        st.markdown('</div>', unsafe_allow_html=True)

        if clicked:
            with st.spinner("🌐 Translating..."):
                tok, tm = load_translation_model()
                t0=time.time(); en=translate(german_input, tok, tm); tr=round(time.time()-t0,2)
            st.markdown(f"""
            <div class="rbox german">
                <div class="rbox-header">🇩🇪 &nbsp;German Text</div>
                <div class="rbox-text">{german_input}</div>
            </div>
            <div class="rbox english">
                <div class="rbox-header">🇬🇧 &nbsp;English Translation</div>
                <div class="rbox-text">{en}</div>
            </div>
            """, unsafe_allow_html=True)
            st.caption(f"⏱ {tr}s")
            st.text_area("📋 Copy:", value=en, height=70, key="cp_txt")


st.markdown('</div>', unsafe_allow_html=True)  # close content-wrap

# ── FOOTER ──────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Built with 💜 using Whisper + Helsinki NLP &nbsp;|&nbsp; Author: Ahmad
</div>
""", unsafe_allow_html=True)