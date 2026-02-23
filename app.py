import streamlit as st
import cv2
import numpy as np
import time
from detector import XRayDetector
from PIL import Image

# Page config
st.set_page_config(page_title="Industrial X-Ray Detection System", layout="wide")

st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .status-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 24px;
        margin-bottom: 20px;
    }
    .status-ok {
        background-color: #d4edda;
        color: #155724;
    }
    .status-alert {
        background-color: #f8d7da;
        color: #721c24;
        animation: blinker 1s linear infinite;
    }
    @keyframes blinker {
        50% { opacity: 0; }
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🛡️ Industrial X-Ray Inspection Dashboard")

# Initialize Session State
if 'scanning' not in st.session_state:
    st.session_state.scanning = False
if 'detector' not in st.session_state:
    st.session_state.detector = XRayDetector(mock_hw=True)

# Sidebar Controls
st.sidebar.header("⚙️ Configuration")
mock_mode = st.sidebar.checkbox("Hardware Mock Mode", value=True)
sensitivity = st.sidebar.slider("Detection Sensitivity (%)", 1, 20, 5)
threshold_px = st.sidebar.number_input("Min Object Size (Pixels)", 100, 10000, 1500)

st.session_state.detector.mock_hw = mock_mode
st.session_state.detector.sensitivity_px = sensitivity
st.session_state.detector.black_area_threshold = threshold_px

col_ctrl1, col_ctrl2 = st.sidebar.columns(2)
if col_ctrl1.button("▶️ START", use_container_width=True):
    st.session_state.scanning = True
if col_ctrl2.button("⏹️ STOP", use_container_width=True):
    st.session_state.scanning = False

# Main Layout
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📸 Live Feed")
    live_placeholder = st.empty()

with col2:
    st.subheader("🔍 Processed Panel")
    proc_placeholder = st.empty()

with col3:
    st.subheader("🛰️ Foreign Object Mask")
    mask_placeholder = st.empty()

# Metrics
m_col1, m_col2, m_col3, m_col4 = st.columns(4)
diff_metric = m_col1.empty()
black_metric = m_col2.empty()
fo_metric = m_col3.empty()
status_placeholder = st.empty()

# Detection Loop
if st.session_state.scanning:
    # Use camera index 0 or a video file for demo
    cap = cv2.VideoCapture(0)
    
    while st.session_state.scanning:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to acquire frame from camera.")
            break
            
        # Process frame
        results, images = st.session_state.detector.process_frame(frame)
        
        # Draw bounding boxes on original for display
        display_frame = images['original'].copy()
        if images['bbox']:
            x, y, w, h = images['bbox']
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(display_frame, f"W:{w//1.5:.0f} L:{h//1.4:.0f}", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        for (fx, fy, fw, fh) in images['fo_bboxes']:
            cv2.rectangle(display_frame, (fx, fy), (fx+fw, fy+fh), (0, 0, 255), 1)

        # Update UI
        live_placeholder.image(display_frame, channels="BGR", use_container_width=True)
        proc_placeholder.image(images['processed'], use_container_width=True)
        mask_placeholder.image(images['fo_mask'], use_container_width=True)
        
        # Update Metrics
        diff_metric.metric("Frame Similarity", f"{results['diff_cor']:.3f}")
        black_metric.metric("Object Pixels", results['total_black_pixels'])
        fo_metric.metric("Non-Organic Count", results['fo_amount'])
        
        # Status Box
        if results['object_detected']:
            status_placeholder.markdown('<div class="status-box status-alert">⚠️ FOREIGN OBJECT DETECTED</div>', unsafe_allow_html=True)
            # Auto-save bad frame
            st.session_state.detector.save_results(frame, True)
        else:
            status_placeholder.markdown('<div class="status-box status-ok">✅ SYSTEM CLEAR</div>', unsafe_allow_html=True)

        time.sleep(0.01) # Small delay to yield to Streamlit
        
    cap.release()
else:
    status_placeholder.markdown('<div class="status-box" style="background-color:#eee">OFFLINE</div>', unsafe_allow_html=True)
