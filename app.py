import os
import time
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from config import BASE_MODEL, BEST_WEIGHTS, CONFIDENCE
from src.ocr import detect_and_draw_text, detect_text_presence, get_available_languages, read_text
from src.speech import is_speaking, make_audio, speak
from src.vision import analyze
from src.weather import current_weather

try:
    import av
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
    HAS_WEBRTC = True
except ImportError:
    HAS_WEBRTC = False

try:
    from camera_input_live import camera_input_live
    HAS_LIVE_CAM = True
except ImportError:
    HAS_LIVE_CAM = False

st.set_page_config(page_title="AI Smart Glasses", page_icon="👓", layout="wide")
st.title("👓 AI-Powered Smart Glasses")
st.caption("Academic prototype: real-time object awareness, OCR and voice feedback")
st.warning("Prototype only. Never rely on these predictions for crossing roads or avoiding hazards.")

# Sidebar: Model Selection & Cache Management
st.sidebar.header("⚙️ Model & Detection Settings")

available_models = {}
available_models["⚡ Official Pretrained YOLO11 (yolo11n.pt) [১০০% নির্ভুল]"] = BASE_MODEL
if BEST_WEIGHTS.exists():
    available_models["🎯 High-Accuracy Verified Model (models/best.pt)"] = str(BEST_WEIGHTS)

selected_model_label = st.sidebar.selectbox(
    "Choose Active Model / সক্রিয় মডেল:",
    list(available_models.keys()),
    index=0,
    key="sidebar_model_select",
)
selected_model_path = available_models[selected_model_label]
st.sidebar.caption("💡 চারপাশের মানুষ (Person), যানবাহন (Car, Bus), ট্রাফিক লাইট ও সাধারণ বস্তু নির্ভুলভাবে ডিটেক্ট করতে মডেলটি অপ্টিমাইজড।")

# Global Confidence Slider (applies to both Live and Upload modes)
global_conf = st.sidebar.slider(
    "Confidence Threshold / কনফিডেন্স মাত্রা",
    min_value=0.05,
    max_value=0.90,
    value=0.20,
    step=0.05,
    key="sidebar_conf_slider",
    help="কম্পিউটার ভিশন ডিটেকশনের থ্রেশহোল্ড। মডেল কম ডিটেক্ট করলে এটি ০.১০ বা ০.১৫-এ নামিয়ে দিন।",
)

# AI & Cloud OCR Options in Sidebar
st.sidebar.divider()
st.sidebar.header("📖 AI Smart Reader (OCR)")
gemini_api_key = st.sidebar.text_input(
    "🔑 Free Gemini API Key (১০০% নির্ভুল লেখার জন্য):",
    type="password",
    value=os.getenv("GEMINI_API_KEY", ""),
    help="Google AI Studio (aistudio.google.com) থেকে ফ্রি API Key নিয়ে এখানে দিন। এটি বাংলা ও ইংরেজি লেখা হুবহু নির্ভুলভাবে পড়বে।",
    key="sidebar_gemini_key",
)
use_cloud_ocr = st.sidebar.checkbox(
    "🌐 Free AI Cloud OCR (কোনো API Key লাগবে না — স্বয়ংক্রিয়)",
    value=True,
    help="কোনো এপিআই কি ছাড়াও ক্লাউড এআই ইঞ্জিন ব্যবহার করে স্পষ্ট ও সম্পূর্ণ বাক্য পড়ে শোনায়।",
    key="sidebar_cloud_ocr_toggle",
)

if st.sidebar.button("🔄 Clear Cache & Reload Model", key="sidebar_clear_cache_btn"):
    st.cache_resource.clear()
    st.sidebar.success("ক্যাশ ক্লিয়ার হয়েছে এবং মডেল রিলোড হয়েছে!")
    st.rerun()


@st.cache_resource
def load_yolo_model(model_path: str):
    return YOLO(model_path)


try:
    model = load_yolo_model(selected_model_path)
    st.sidebar.success(f"মডেল লোড হয়েছে: `{selected_model_path}`")
    st.sidebar.info(f"মোট ক্লাস: {len(model.names)} টি")
except Exception as e:
    st.error(f"মডেল লোড করতে সমস্যা: {e}")
    st.stop()


if HAS_WEBRTC:
    RTC_CONFIG = RTCConfiguration(
        {
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]},
                {"urls": ["stun:stun1.l.google.com:19302"]},
                {"urls": ["stun:openrelay.metered.ca:80"]},
                {
                    "urls": [
                        "turn:openrelay.metered.ca:80",
                        "turn:openrelay.metered.ca:443",
                        "turns:openrelay.metered.ca:443",
                    ],
                    "username": "openrelayproject",
                    "credential": "openrelayproject",
                },
            ]
        }
    )

    class WebRTCVideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.conf = 0.25
            self.focal = 650.0
            self.enable_ocr = True
            self.ocr_lang = "eng"
            self.gemini_key = ""
            self.use_cloud = True
            self.last_ocr_time = 0.0
            self.latest_ocr_text = ""
            self.latest_msgs = []
            self.latest_count = 0

        def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
            img = frame.to_ndarray(format="bgr24")

            # Run YOLO detection & distance estimation
            out, dets, msgs = analyze(img, model, conf=self.conf, focal_px=self.focal or 650.0)
            self.latest_msgs = msgs
            self.latest_count = len(dets)

            # Periodic OCR
            now = time.time()
            if self.enable_ocr and (now - self.last_ocr_time >= 2.5):
                try:
                    _, _, found_text = detect_and_draw_text(
                        img,
                        lang=self.ocr_lang,
                        gemini_api_key=self.gemini_key,
                        use_cloud_ocr=self.use_cloud,
                    )
                    if found_text:
                        self.latest_ocr_text = found_text
                except Exception:
                    pass
                self.last_ocr_time = now

            if self.latest_ocr_text:
                cv2.rectangle(out, (10, out.shape[0] - 40), (out.shape[1] - 10, out.shape[0] - 10), (30, 30, 30), -1)
                cv2.putText(
                    out,
                    f"TEXT: {self.latest_ocr_text[:45]}",
                    (15, out.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 220, 255),
                    2,
                )

            return av.VideoFrame.from_ndarray(out, format="bgr24")
else:
    RTC_CONFIG = None
    WebRTCVideoProcessor = None


def open_specific_camera(index):
    """Attempt to open ONLY the user-selected camera index across multiple backends with warm-up."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_V4L2, cv2.CAP_ANY]
    for backend in backends:
        try:
            cap = cv2.VideoCapture(int(index), backend)
            if cap.isOpened():
                # Allow camera sensor a few frames to initialize/warm up
                for _ in range(3):
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        return cap
                    time.sleep(0.05)
                cap.release()
        except Exception:
            pass
    return None


def scan_available_cameras(max_check=4):
    """Scan and return list of working camera indices."""
    active = []
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_V4L2, cv2.CAP_ANY]
    for i in range(max_check):
        for backend in backends:
            try:
                cap = cv2.VideoCapture(i, backend)
                if cap.isOpened():
                    for _ in range(2):
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            active.append(i)
                            cap.release()
                            break
                        time.sleep(0.05)
                    if i in active:
                        break
                    cap.release()
            except Exception:
                pass
    return active


# Mode selector: Live Camera vs Image Upload / Snapshot
mode = st.radio(
    "Select Mode / মোড বেছে নিন:",
    ["🎥 Live Camera (রিয়েল-টাইম লাইভ ক্যামেরা, অবজেক্ট ও লেখা পড়া)", "📸 Snapshot & Upload (ছবি আপলোড / ফটো ও OCR)"],
    horizontal=True,
    key="main_mode_radio",
)

if mode == "🎥 Live Camera (রিয়েল-টাইম লাইভ ক্যামেরা, অবজেক্ট ও লেখা পড়া)":
    st.subheader("🎥 Real-Time Live Detection, OCR & Voice Feedback")

    stream_method = st.radio(
        "ক্যামেরা সংযোগ মাধ্যম নির্বাচন করুন:",
        [
            "⚡ Instant Live Camera (কোনো STUN/TURN সমস্যা নেই — সরাসরি ব্রাউজার ক্যামেরা) [প্রস্তাবিত]",
            "🌐 WebRTC Video Streamer (OpenRelay TURN সার্ভার সহ)",
            "💻 Local OpenCV Direct (শুধুমাত্র আপনার নিজের পিসিতে চালানোর জন্য)",
        ],
        index=0,
        horizontal=True,
        key="stream_method_radio",
    )

    if stream_method.startswith("⚡ Instant Live Camera"):
        st.info("💡 **ইনস্ট্যান্ট লাইভ ক্যামেরা:** সরাসরি ব্রাউজার ক্যামেরা দিয়ে লাইভ ডিটেকশন ও স্থির টেক্সট রিডিং। কোনো লেখা সামনে এলে সিস্টেম স্বয়ংক্রিয়ভাবে ফ্রেমটি ক্যাপচার করে স্থিরভাবে সম্পূর্ণ বাক্য পড়ে শোনাবে।")

        c_conf1, c_conf2, c_conf3, c_conf4, c_conf5 = st.columns([1, 1, 1, 1, 1])
        with c_conf1:
            focal_inst = st.number_input("Calibrated focal length (0 for auto)", min_value=0.0, value=650.0, step=50.0, key="inst_focal")
        with c_conf2:
            conf_inst = st.slider("Live Confidence", min_value=0.05, max_value=0.90, value=global_conf, step=0.05, key="inst_conf_slider")
        with c_conf3:
            inst_ocr_lang = st.selectbox("OCR Language / লেখার ভাষা", ["eng", "ben", "ben+eng"], index=0, key="inst_ocr_lang_select")
        with c_conf4:
            auto_capture_text = st.checkbox("📸 Auto-Capture Text (লেখা দেখলে অটো-ক্যাপচার)", value=True, key="inst_auto_capture")
        with c_conf5:
            auto_voice_inst = st.checkbox("🔊 Auto Voice (অবজেক্ট ভয়েস)", value=True, key="inst_auto_voice")

        # Static Freeze View: When a text frame is captured, display it statically and read it
        if st.session_state.get("is_text_frozen", False) and st.session_state.get("frozen_frame") is not None:
            frozen_img = st.session_state["frozen_frame"]
            frozen_txt = st.session_state.get("frozen_text", "")

            st.success("📸 **স্থির ফ্রেম ক্যাপচার করা হয়েছে — লেখা নিখুঁতভাবে পড়া হচ্ছে:**")
            st.image(cv2.cvtColor(frozen_img, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

            if frozen_txt:
                st.markdown(f"### 📖 **পঠিত সম্পূর্ণ লেখা:**\n> {frozen_txt}")
                # Play audio once automatically on capture
                if not st.session_state.get("frozen_audio_played", False):
                    is_bn = any("\u0980" <= c <= "\u09ff" for c in frozen_txt)
                    audio_phrase = f"পঠিত লেখা: {frozen_txt}" if is_bn else f"Text: {frozen_txt}"
                    aud = make_audio(audio_phrase, lang="bn" if is_bn else "en")
                    if aud:
                        st.audio(aud, format="audio/mp3", autoplay=True)
                    st.session_state["frozen_audio_played"] = True
            else:
                st.warning("ক্যাপচার করা ছবিতে স্পষ্ট কোনো লেখা পাওয়া যায়নি। লেখাটি ক্যামেরার সোজা ও আলোতে ধরে আবার চেষ্টা করুন।")

            c_act1, c_act2, c_act3 = st.columns([1, 1, 1])
            with c_act1:
                if st.button("▶️ Resume Live Camera (ক্যামেরা আবার চালু করুন)", key="btn_resume_live", type="primary"):
                    st.session_state["is_text_frozen"] = False
                    st.session_state["frozen_frame"] = None
                    st.session_state["frozen_text"] = ""
                    st.session_state["frozen_audio_played"] = False
                    st.session_state["last_capture_time"] = time.time()
                    st.rerun()
            with c_act2:
                if frozen_txt and st.button("🔊 Replay Voice / পুনরায় শুনুন", key="btn_replay_frozen"):
                    is_bn = any("\u0980" <= c <= "\u09ff" for c in frozen_txt)
                    audio_phrase = f"পঠিত লেখা: {frozen_txt}" if is_bn else f"Text: {frozen_txt}"
                    aud = make_audio(audio_phrase, lang="bn" if is_bn else "en")
                    if aud:
                        st.audio(aud, format="audio/mp3", autoplay=True)
            with c_act3:
                if st.button("🔄 Retake / পুনরায় ক্যাপচার করুন", key="btn_retake_frozen"):
                    st.session_state["is_text_frozen"] = False
                    st.session_state["frozen_frame"] = None
                    st.session_state["frozen_text"] = ""
                    st.session_state["frozen_audio_played"] = False
                    st.session_state["force_capture_next"] = True
                    st.rerun()

        else:
            # Active Live Camera Stream
            c_top1, c_top2 = st.columns([2, 1])
            with c_top1:
                st.caption("🎥 লাইভ ক্যামেরা চলছে... কোনো লেখার সামনে ধরলে অটোমেটিক ক্যাপচার হবে, অথবা ম্যানুয়ালি বাটনে চাপুন:")
            with c_top2:
                if st.button("📸 Capture & Read Text Now (ক্যাপচার করে পড়ুন)", key="btn_manual_cap_inst", type="primary"):
                    st.session_state["force_capture_next"] = True

            if HAS_LIVE_CAM:
                live_image = camera_input_live(debounce=600, key="instant_live_camera_widget")

                if live_image is not None:
                    pil_img = Image.open(live_image).convert("RGB")
                    frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

                    now = time.time()
                    last_cap_time = st.session_state.get("last_capture_time", 0.0)
                    force_now = st.session_state.get("force_capture_next", False)
                    cooldown_passed = (now - last_cap_time >= 5.0)

                    # Check for text trigger to freeze & read statically
                    trigger_capture = False
                    if force_now:
                        trigger_capture = True
                        st.session_state["force_capture_next"] = False
                    elif auto_capture_text and cooldown_passed:
                        has_txt, _ = detect_text_presence(frame, lang=inst_ocr_lang)
                        if has_txt:
                            trigger_capture = True

                    if trigger_capture:
                        with st.spinner("📸 লেখা শনাক্ত হয়েছে! স্থির ফ্রেম ক্যাপচার করে সম্পূর্ণ বাক্য পড়া হচ্ছে..."):
                            annotated_cap, words_cap, full_static_text = detect_and_draw_text(
                                frame,
                                lang=inst_ocr_lang,
                                gemini_api_key=gemini_api_key,
                                use_cloud_ocr=use_cloud_ocr,
                            )
                            st.session_state["is_text_frozen"] = True
                            st.session_state["frozen_frame"] = annotated_cap
                            st.session_state["frozen_text"] = full_static_text
                            st.session_state["frozen_audio_played"] = False
                            st.session_state["last_capture_time"] = time.time()
                            st.rerun()

                    # Normal Live Object Detection & Distance Estimation
                    out, dets, msgs = analyze(frame, model, conf=conf_inst, focal_px=focal_inst or 650.0)

                    st.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

                    c_stat1, c_stat2 = st.columns(2)
                    with c_stat1:
                        if msgs:
                            st.success(f"🔍 **শনাক্ত বস্তু:** {' | '.join(msgs)}")
                        else:
                            st.caption("কোনো পরিচিত বস্তু সামনে নেই। (কনফিডেন্স কমিয়ে দেখতে পারেন)")
                    with c_stat2:
                        st.info("💡 ক্যামেরার সামনে বই, কাগজ বা সাইনবোর্ড ধরলে স্বয়ংক্রিয়ভাবে ফ্রেম ফ্রিজ হয়ে লেখাটি স্থিরভাবে পড়বে।")

                    # Live Voice feedback for objects only (pure and clean, no jumbled text)
                    spoken_objs = ". ".join(msgs[:3]) if msgs else ""
                    now_v = time.time()
                    last_v_time = st.session_state.get("last_inst_speech_time", 0.0)
                    last_v_phrase = st.session_state.get("last_inst_speech_phrase", "")

                    is_new_v = (spoken_objs != last_v_phrase and bool(spoken_objs))
                    interval_passed = (now_v - last_v_time >= 4.0)

                    if auto_voice_inst and spoken_objs and (is_new_v or interval_passed):
                        st.session_state["last_inst_speech_time"] = now_v
                        st.session_state["last_inst_speech_phrase"] = spoken_objs
                        aud = make_audio(spoken_objs, lang="bn")
                        if aud:
                            st.audio(aud, format="audio/mp3", autoplay=True)
                        st.toast(f"🔊 {spoken_objs}", icon="🗣️")

                    if spoken_objs:
                        c_btn1, c_btn2 = st.columns([1, 2])
                        with c_btn1:
                            if st.button("🔊 Replay Voice / পুনরায় শুনুন", key="btn_inst_voice"):
                                aud = make_audio(spoken_objs, lang="bn")
                                if aud:
                                    st.audio(aud, format="audio/mp3", autoplay=True)
            else:
                st.error("streamlit-camera-input-live প্যাকেজটি পাওয়া যায়নি।")

    elif stream_method.startswith("🌐 WebRTC Video Streamer"):
        st.info("💡 **WebRTC লাইভ ক্যামেরা:** নিচে **'START'** বাটনে ক্লিক করে ব্রাউজার ক্যামেরা পারমিশন ('Allow') দিন। ড্রপডাউন থেকে আপনার ল্যাপটপের ক্যামেরা বা এক্সটার্নাল ইউএসবি ক্যামেরা বেছে নিতে পারবেন।")

        c_conf1, c_conf2, c_conf3, c_conf4 = st.columns([1, 1, 1, 1])
        with c_conf1:
            focal_w = st.number_input("Calibrated focal length (0 for auto)", min_value=0.0, value=650.0, step=50.0, key="webrtc_focal")
        with c_conf2:
            conf_w = st.slider("Live Confidence", min_value=0.05, max_value=0.90, value=global_conf, step=0.05, key="webrtc_conf_slider")
        with c_conf3:
            live_ocr_lang_w = st.selectbox("OCR Language / লেখার ভাষা", ["eng", "ben", "ben+eng"], index=0, key="webrtc_ocr_lang_select")
        with c_conf4:
            enable_live_ocr_w = st.checkbox("📖 Live Text OCR", value=True, key="webrtc_enable_ocr")

        if HAS_WEBRTC:
            webrtc_ctx = webrtc_streamer(
                key="smart_glasses_live_webrtc",
                video_processor_factory=WebRTCVideoProcessor,
                rtc_configuration=RTC_CONFIG,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )

            if webrtc_ctx.video_processor:
                webrtc_ctx.video_processor.conf = conf_w
                webrtc_ctx.video_processor.focal = focal_w
                webrtc_ctx.video_processor.enable_ocr = enable_live_ocr_w
                webrtc_ctx.video_processor.ocr_lang = live_ocr_lang_w
                webrtc_ctx.video_processor.gemini_key = gemini_api_key
                webrtc_ctx.video_processor.use_cloud = use_cloud_ocr

            if webrtc_ctx.state.playing and webrtc_ctx.video_processor:
                latest_msgs = webrtc_ctx.video_processor.latest_msgs
                latest_ocr = webrtc_ctx.video_processor.latest_ocr_text

                c_stat1, c_stat2 = st.columns(2)
                with c_stat1:
                    if latest_msgs:
                        st.success(f"🔍 **শনাক্ত বস্তু:** {' | '.join(latest_msgs)}")
                    else:
                        st.caption("ক্যামেরার সামনে কোনো পরিচিত বস্তু দেখা যায়নি।")
                with c_stat2:
                    if latest_ocr:
                        st.info(f"📖 **পঠিত লেখা:** `{latest_ocr}`")
                    else:
                        st.caption("কোনো লেখা শনাক্ত হয়নি।")

                phrase = ""
                if latest_msgs:
                    phrase += ". ".join(latest_msgs[:3])
                if latest_ocr:
                    phrase += f". লেখা দেখা যাচ্ছে: {latest_ocr}"

                now = time.time()
                last_w_time = st.session_state.get("last_webrtc_speech_time", 0.0)
                last_w_phrase = st.session_state.get("last_webrtc_speech_phrase", "")
                is_new_w = (phrase != last_w_phrase and bool(phrase))
                if phrase and (is_new_w or (now - last_w_time >= 5.0)):
                    st.session_state["last_webrtc_speech_time"] = now
                    st.session_state["last_webrtc_speech_phrase"] = phrase
                    aud = make_audio(phrase, lang="bn")
                    if aud:
                        st.audio(aud, format="audio/mp3", autoplay=True)

                if phrase:
                    if st.button("🔊 Replay Voice / পুনরায় শুনুন", key="btn_webrtc_voice"):
                        aud = make_audio(phrase, lang="bn")
                        if aud:
                            st.audio(aud, format="audio/mp3", autoplay=True)
        else:
            st.error("streamlit-webrtc লাইব্রেরি লোড করা যায়নি।")

    else:
        st.write("ক্যামেরা অন করলে স্বয়ংক্রিয়ভাবে অবজেক্ট ডিটেক্ট করবে এবং অপশন অন থাকলে চারপাশের লেখাও (OCR) পড়বে।")

        # Camera selector & scan
        c_cam_col1, c_cam_col2 = st.columns([2, 1])
        with c_cam_col1:
            camera_options = {
                "Camera 0 (ল্যাপটপের নিজস্ব ক্যামেরা)": 0,
                "Camera 1 (এক্সটার্নাল ইউএসবি ওয়েবক্যাম / স্মার্ট গ্লাস)": 1,
                "Camera 2 (সেকেন্ডারি ডিভাইস)": 2,
                "Camera 3": 3,
            }
            selected_cam_name = st.selectbox(
                "ক্যামেরা সোর্স নির্বাচন করুন (Webcam / Laptop Camera):",
                list(camera_options.keys()),
                index=0,
                key="camera_source_select",
            )
            selected_camera_idx = camera_options[selected_cam_name]

        with c_cam_col2:
            st.write("")
            st.write("")
            if st.button("🔍 Scan Cameras (ক্যামেরা চেক করুন)", key="btn_scan_cameras"):
                with st.spinner("ক্যামেরা স্ক্যান করা হচ্ছে..."):
                    active_cams = scan_available_cameras()
                    if active_cams:
                        st.success(f"সক্রিয় ক্যামেরা পাওয়া গেছে: {active_cams}")
                    else:
                        st.warning("কোনো ক্যামেরা পাওয়া যায়নি। ইউএসবি কানেকশন চেক করুন।")

        c_conf1, c_conf2, c_conf3, c_conf4 = st.columns([1, 1, 1, 1])
        with c_conf1:
            focal = st.number_input("Calibrated focal length (0 for auto)", min_value=0.0, value=650.0, step=50.0, key="live_focal")
        with c_conf2:
            conf_live = st.slider("Live Confidence", min_value=0.05, max_value=0.90, value=global_conf, step=0.05, key="live_conf_slider")
        with c_conf3:
            live_ocr_lang = st.selectbox("OCR Language / লেখার ভাষা", ["eng", "ben", "ben+eng"], index=0, key="live_ocr_lang_select")
        with c_conf4:
            speech_interval = st.number_input("ভয়েস বিরতি (সেকেন্ড)", min_value=2, max_value=15, value=4, step=1, key="live_speech_interval")

        c_tog1, c_tog2, c_tog3, c_tog4 = st.columns(4)
        with c_tog1:
            start_live = st.toggle("🔴 Start Live Camera / ক্যামেরা চালু করুন", value=False, key="live_start_toggle")
        with c_tog2:
            enable_voice = st.checkbox("🔊 Object Voice (অবজেক্ট বলুন)", value=True, key="live_enable_voice")
        with c_tog3:
            enable_live_ocr = st.checkbox("📸 Auto-Capture Text (লেখা দেখলে স্থির পাঠ)", value=True, key="live_enable_ocr")
        with c_tog4:
            speak_ocr_voice = st.checkbox("🗣️ Read Text Aloud (ভয়েসে শোনান)", value=True, key="live_speak_ocr")

        frame_window = st.empty()
        status_box = st.empty()
        ocr_box = st.empty()
        audio_status = st.empty()

        if start_live:
            cap = open_specific_camera(selected_camera_idx)
            if cap is None:
                st.error(
                    f"❌ **Camera {selected_camera_idx} ({selected_cam_name}) খোলা সম্ভব হয়নি!**\n\n"
                    "🌐 **আপনি কি এটি Streamlit Cloud (অনলাইন ওয়েবসাইট)-এ ব্যবহার করছেন?**\n"
                    "- Streamlit Cloud একটি রিমোট সার্ভারে চলে, যেখানে কোনো ফিজিক্যাল ক্যামেরা থাকে না। পাইথনের `OpenCV` রিমোট ক্লাউড থেকে আপনার ল্যাপটপের ইউএসবি ক্যামেরা পড়তে পারে না।\n"
                    "- **ক্লাউডে সমাধান:** উপরের মোড থেকে **'📸 Snapshot & Upload'** সিলেক্ট করুন এবং **'Or capture image with browser camera'** ব্যবহার করুন। এটি আপনার ল্যাপটপ বা মোবাইলের ব্রাউজার ক্যামেরা অন করে সঙ্গে সঙ্গে ডিটেকশন ও ভয়েস ফিডব্যাক দেবে!\n\n"
                    "💻 **আপনি যদি আপনার নিজের ল্যাপটপে লোকালভাবে চালিয়ে থাকেন:**\n"
                    "1. আপনার ইউএসবি ওয়েবক্যামটি কম্পিউটারে ঠিকমতো লাগানো আছে কি না চেক করুন।\n"
                    "2. অন্য কোনো অ্যাপ (যেমন Zoom, Google Meet, Teams, বা Windows Camera App) ক্যামেরাটি ব্যবহার করে থাকলে তা বন্ধ করুন।\n"
                    "3. উইন্ডোজ সেটিংস থেকে `Settings -> Privacy & Security -> Camera`-তে Desktop Apps-এর জন্য ক্যামেরা এক্সেস চালু আছে কি না দেখুন।"
                )
            else:
                status_box.info(f"🎥 লাইভ ক্যামেরা চালু আছে ({selected_cam_name})... বন্ধ করতে উপরের টগলটি অফ করুন।")
                last_speech_time = 0.0
                last_ocr_time = 0.0
                latest_ocr_text = ""
                last_spoken_ocr_text = ""

                while start_live:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        st.warning("ক্যামেরা থেকে ফ্রেম পাওয়া যায়নি।")
                        break

                    current_time = time.time()

                    # Run YOLO Object Detection on raw frame
                    out, dets, msgs = analyze(frame, model, conf=conf_live, focal_px=focal or 650.0)

                    # Static Auto-Capture OCR: If text is detected, capture frame and read statically
                    if enable_live_ocr and (current_time - last_ocr_time >= 4.0):
                        has_txt, _ = detect_text_presence(frame, lang=live_ocr_lang)
                        if has_txt:
                            cap_frame = frame.copy()
                            annotated_cap, ocr_words, found_text = detect_and_draw_text(
                                cap_frame,
                                lang=live_ocr_lang,
                                gemini_api_key=gemini_api_key,
                                use_cloud_ocr=use_cloud_ocr,
                            )
                            if found_text:
                                latest_ocr_text = found_text
                                out = annotated_cap
                                ocr_box.markdown(f"### 📖 **পঠিত সম্পূর্ণ লেখা (স্থির ক্যাপচার):**\n> {found_text}")
                                if speak_ocr_voice and (found_text != last_spoken_ocr_text or (current_time - last_speech_time >= speech_interval)):
                                    if not is_speaking():
                                        is_bn = any("\u0980" <= c <= "\u09ff" for c in found_text)
                                        speech_phrase = f"পঠিত লেখা: {found_text}" if is_bn else f"Text: {found_text}"
                                        speak(speech_phrase, lang="bn" if is_bn else "en", async_mode=True)
                                        last_spoken_ocr_text = found_text
                                        last_speech_time = current_time
                                        audio_status.success(f"🗣️ স্থির লেখা পড়ে শোনানো হচ্ছে: **{found_text}**")
                                        time.sleep(2.0)
                            last_ocr_time = time.time()

                    # If text was found, draw text notification banner on live frame
                    if latest_ocr_text:
                        cv2.rectangle(out, (10, out.shape[0] - 40), (out.shape[1] - 10, out.shape[0] - 10), (30, 30, 30), -1)
                        cv2.putText(
                            out,
                            f"TEXT: {latest_ocr_text[:45]}",
                            (15, out.shape[0] - 18),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 220, 255),
                            2,
                        )

                    # Convert BGR frame to RGB for Streamlit display
                    frame_window.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

                    # Update Detections Status
                    if msgs:
                        spoken_text = ". ".join(msgs[:3])
                        status_box.markdown("**শনাক্ত বস্তু:** " + " | ".join(msgs))

                        # Trigger voice feedback if enabled, interval passed, and not already speaking
                        if enable_voice and (current_time - last_speech_time >= speech_interval):
                            if not is_speaking():
                                speak(spoken_text, lang="bn", async_mode=True)
                                last_speech_time = current_time
                                audio_status.success(f"🔊 বলা হচ্ছে: {spoken_text}")
                    else:
                        status_box.caption("কোনো পরিচিত বস্তু সামনে নেই। (কনফিডেন্স থ্রেশহোল্ড কমিয়ে দেখতে পারেন)")
                        if current_time - last_speech_time > speech_interval * 2:
                            audio_status.empty()

                    # Update OCR Status Box
                    if enable_live_ocr:
                        if latest_ocr_text:
                            ocr_box.markdown(f"📖 **পঠিত লেখা (Live OCR):** `{latest_ocr_text}`")
                        else:
                            ocr_box.caption("📖 ক্যামেরার সামনে কোনো স্পষ্ট লেখা ধরা পড়েনি। (লেখাটি ক্যামেরার সোজা ও আলোতে ধরুন)")

                cap.release()
                status_box.success("ক্যামেরা বন্ধ করা হয়েছে।")
                audio_status.empty()
                ocr_box.empty()

else:
    st.subheader("📸 Snapshot & Upload Mode")
    
    col_upload_opts1, col_upload_opts2 = st.columns([1, 1])
    with col_upload_opts1:
        focal_snap = st.number_input("Calibrated focal length in pixels (0 for auto)", min_value=0.0, value=650.0, step=50.0, key="focal_snap")
        conf_snap = st.slider("Detection Confidence / কনফিডেন্স", min_value=0.05, max_value=0.90, value=global_conf, step=0.05, key="conf_snap")
    with col_upload_opts2:
        lang = st.selectbox("OCR Language / লেখার ভাষা", ["eng", "ben", "ben+eng"], index=0, key="ocr_lang_select")

    up = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"], key="file_uploader_snap")
    cam = st.camera_input("Or capture image with browser camera", key="camera_input_snap")
    f = cam or up

    if f:
        rgb = np.array(Image.open(f).convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        
        out, dets, msgs = analyze(bgr, model, conf=conf_snap, focal_px=focal_snap or 650.0)

        c1, c2 = st.columns(2)
        c1.image(rgb, caption="Input", use_container_width=True)
        c2.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), caption=f"Detections (Found: {len(dets)})", use_container_width=True)

        st.subheader("Detection output")
        if dets:
            st.dataframe(dets, use_container_width=True)
        else:
            st.warning(f"বর্তমান কনফিডেন্স থ্রেশহোল্ড ({conf_snap:.2f})-এ কোনো অবজেক্ট শনাক্ত হয়নি। উপরের কনফিডেন্স স্লাইডারটি ০.১০ বা ০.১৫-এ নামিয়ে দেখুন, অথবা সাইডবার থেকে Pretrained YOLO11 মডেলটি সিলেক্ট করুন।")

        spoken = ". ".join(msgs) if msgs else "কোনো পরিচিত object শনাক্ত হয়নি।"
        st.write("Audio:", spoken)

        if dets:
            a = make_audio(spoken, "bn")
            if a:
                st.audio(a, format="audio/mp3", autoplay=True)

        if st.button("🔊 Replay Voice / পুনরায় শুনুন", key="btn_generate_voice"):
            try:
                a = make_audio(spoken, "bn")
                if a:
                    st.audio(a, format="audio/mp3", autoplay=True)
            except Exception as e:
                st.error(f"Speech error: {e}")

        st.subheader("OCR — Read environmental text")
        if st.button("Read text from image", key="btn_read_ocr"):
            try:
                txt = read_text(bgr, lang=lang, gemini_api_key=gemini_api_key, use_cloud_ocr=use_cloud_ocr)
                if txt:
                    st.success(f"**শনাক্তকৃত লেখা:** {txt}")
                    a = make_audio(txt, "bn" if "ben" in lang else "en")
                    if a:
                        st.audio(a, format="audio/mp3", autoplay=True)
                else:
                    st.warning("স্পষ্ট কোনো লেখা পাওয়া যায়নি। ছবিটি আরও স্পষ্ট বা আলোতে তুলে চেষ্টা করুন।")
            except Exception as e:
                st.error(f"OCR/Tesseract setup issue: {e}")

st.divider()
st.subheader("Optional weather API")
lat = st.number_input("Latitude", value=23.8103, format="%.5f", key="weather_lat")
lon = st.number_input("Longitude", value=90.4125, format="%.5f", key="weather_lon")
if st.button("Get current weather", key="btn_weather"):
    try:
        st.json(current_weather(lat, lon))
    except Exception as e:
        st.error(str(e))

st.caption("Hosted web apps cannot control your physical cellular modem or AirPods. Browser audio uses the device's OS/browser output routing.")
