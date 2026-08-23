import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import os
import json
import pandas as pd
import time
from gradcam import make_gradcam_heatmap, overlay_heatmap
from config import IMG_SIZE, MODEL_PATH, CLASSES_PATH, CM_PATH, CLASS_NAMES

# Set up page configuration
st.set_page_config(page_title="LungInsight AI", page_icon="🫁", layout="wide", initial_sidebar_state="expanded")

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #0f2027, #203a43, #2c5364); color: #ffffff; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 25px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        text-align: center;
        transition: transform 0.3s ease;
        margin-bottom: 20px;
    }
    h1, h2, h3 { color: #00d2ff !important; font-family: 'Segoe UI', sans-serif; }
    
    /* CSS Pulse Animation */
    .pulse-container { position: relative; display: flex; justify-content: center; align-items: center; height: 120px; margin-bottom: 20px;}
    .pulse-core { z-index: 2; position: relative; font-size: 60px; }
    .pulse-ring {
        position: absolute;
        width: 80px;
        height: 80px;
        background-color: rgba(0, 210, 255, 0.6);
        border-radius: 50%;
        z-index: 1;
        animation: pulse 2s infinite ease-out;
    }
    @keyframes pulse {
        0% { transform: scale(0.8); opacity: 1; }
        100% { transform: scale(2.5); opacity: 0; }
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_classes():
    if not os.path.exists(MODEL_PATH):
        return None, CLASS_NAMES
    model = tf.keras.models.load_model(MODEL_PATH)
    if os.path.exists(CLASSES_PATH):
        with open(CLASSES_PATH, 'r') as f:
            class_names = json.load(f)
    else:
        class_names = CLASS_NAMES
    return model, class_names

model, class_names = load_model_and_classes()

# Sidebar Setup
st.sidebar.markdown("<h2 style='text-align: center; color: #00d2ff;'>🫁 LungInsight AI</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate through the Exhibition", [
    "🏠 Home / Overview", 
    "🗂️ Training Data Explorer",
    "🔬 AI Diagnosis Dashboard", 
    "📊 Model Analytics",
    "🤖 Medical AI Copilot"
])
st.sidebar.markdown("---")

import uuid

# -------------------------------------------------------------
# REUSABLE FUNCTION FOR AI SCANNING (To support Side-by-Side)
# -------------------------------------------------------------
def analyze_and_display_scan(uploaded_file, container):
    unique_key = uuid.uuid4().hex
    
    image = Image.open(uploaded_file).convert('RGB')
    
    # Validation Shield
    hsv = np.array(image.convert('HSV'))
    gray = np.array(image.convert('L'))
    
    if np.mean(hsv[:, :, 1]) > 25:
        container.error("🛑 **IMAGE REJECTED:** Color photograph detected. Please upload a grayscale medical CT scan.")
        return
    elif np.mean(gray) > 180:
        container.error("🛑 **IMAGE REJECTED:** Image is too bright to be a CT scan (documents, diagrams, and white backgrounds are blocked).")
        return
        
    img_array_original = np.array(image)
    img_resized = image.resize(IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
    img_batch = tf.expand_dims(img_array, 0)
    
    # Progress
    bar = container.progress(0, text="Analyzing Neural Patterns...")
    for i in range(100):
        time.sleep(0.01)
        bar.progress(i + 1)
    bar.empty()
    
    # Prediction
    predictions = model.predict(img_batch)
    predicted_class_idx = np.argmax(predictions[0])
    predicted_class = class_names[predicted_class_idx]
    confidence = predictions[0][predicted_class_idx] * 100
    
    heatmap = make_gradcam_heatmap(img_batch, model, "target_conv_layer")
    overlay = overlay_heatmap(img_array_original, heatmap)
    
    pred_color = "#ff4b4b" if "normal" not in predicted_class.lower() and "test" not in predicted_class.lower() else "#00e676"
    
    # Voice Alert (only play if single scan or first scan to avoid speaking over itself)
    alert_text = "Analysis Complete."
    if "normal" not in predicted_class.lower() and "test" not in predicted_class.lower():
        alert_text = f"Warning. {predicted_class.replace('_', ' ')} detected."
        
    components.html(f"<script>var msg = new SpeechSynthesisUtterance('{alert_text}'); msg.rate = 0.9; window.speechSynthesis.speak(msg);</script>", height=0, width=0)
    
    container.markdown(f"""
    <div class="glass-card" style="padding: 15px;">
        <h2 style="color: {pred_color}; font-size: 1.8rem; margin:0;">{predicted_class.replace('_', ' ').upper()}</h2>
        <h4 style="color: #a8c0ff; margin:0;">Confidence: {confidence:.2f}%</h4>
    </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2 = container.tabs(["🔥 Grad-CAM Heatmap", "🖼️ Original Scan"])
    tab1.image(overlay, use_container_width=True)
    tab2.image(image, use_container_width=True)
    
    # Download Report Button
    report_content = f"LUNGINSIGHT AI - DIAGNOSIS REPORT\nDate: {time.strftime('%Y-%m-%d %H:%M:%S')}\nDIAGNOSIS: {predicted_class.upper()}\nCONFIDENCE: {confidence:.2f}%\nDisclaimer: For exhibition/assistential use only."
    container.download_button("📄 Download Report", data=report_content, file_name=f"Report_{predicted_class}.txt", mime="text/plain", key=unique_key)

# -------------------------------------------------------------
# PAGES
# -------------------------------------------------------------
if page == "🏠 Home / Overview":
    st.markdown("<h1 style='text-align: center; font-size: 3.5rem;'>🫁 LungInsight AI</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center; color: #e0e0e0;'>Precision Lung Cancer Detection for the Future of Medicine</h3>", unsafe_allow_html=True)
    
    # FEATURE: Pure CSS Animated Graphic (Cannot break!)
    st.markdown("""
    <div class="pulse-container">
        <div class="pulse-ring"></div>
        <div class="pulse-core">🫁</div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1.5, 1])
    
    with col1:
        st.markdown("### The Problem")
        st.write("Lung cancer accounts for approximately 18% of all cancer-related deaths globally. Early-stage detection dramatically improves prognosis; however, conventional diagnosis through radiological review of CT scans is time-consuming and subject to human error.")
        
        st.markdown("### The AI Solution")
        st.write("**LungInsight AI** bridges the gap between artificial intelligence and clinical diagnostics. It uses a custom-built **Convolutional Neural Network (CNN)** to analyze CT scans in milliseconds.")
        
        st.markdown("### The 'Black-Box' Breakthrough")
        st.write("AI is often criticized as a 'black box' that gives answers without explaining them. This project solves that using **Grad-CAM** (Gradient-weighted Class Activation Mapping) to generate a visual heatmap. It shows doctors exactly *where* the AI is looking!")
        
    with col2:
        st.markdown("""
        <div class="glass-card" style="margin-top: 20px;">
            <h3 style="color: white;">Exhibition Materials</h3>
            <p style="color: #a8c0ff;">Download the complete project abstract for your records or judges.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # HTML Abstract Document
        html_abstract = """
        <html>
        <head>
            <style>
                body { font-family: 'Arial', sans-serif; padding: 40px; color: #333; line-height: 1.6; }
                h1 { color: #0056b3; text-align: center; border-bottom: 2px solid #0056b3; padding-bottom: 10px; }
                h2 { color: #0056b3; margin-top: 30px; }
                .footer { text-align: center; margin-top: 50px; font-size: 0.9em; color: #777; }
            </style>
        </head>
        <body>
            <h1>LUNGINSIGHT AI: PROJECT ABSTRACT</h1>
            <p><strong>Overview:</strong> This project introduces a fully automated deep learning system that analyzes CT scan images to detect signs of lung cancer using a Convolutional Neural Network (CNN).</p>
            <h2>The "Black-Box" Breakthrough</h2>
            <p>Crucially, this project addresses the Black-Box problem in AI by incorporating <strong>Gradient-weighted Class Activation Mapping (Grad-CAM)</strong>. Instead of just outputting a diagnosis, the AI visually explains its reasoning by generating a heatmap overlaid on the CT scan, showing exactly which tissues influenced the prediction.</p>
            <h2>Technology Stack</h2>
            <ul>
                <li><strong>Core Logic:</strong> Python, TensorFlow, Keras (Functional API)</li>
                <li><strong>Image Processing:</strong> OpenCV, NumPy, Pillow</li>
                <li><strong>Interface:</strong> Streamlit (Glassmorphism Dashboard)</li>
                <li><strong>Exhibition AI:</strong> Groq API Copilot (Llama 3)</li>
            </ul>
            <div class="footer">Generated by LungInsight AI | Exhibition Handout Document</div>
        </body>
        </html>
        """
        
        st.download_button(
            label="📄 Download Abstract (HTML/PDF)", 
            data=html_abstract, 
            file_name="LungInsight_Project_Abstract.html", 
            mime="text/html"
        )
        st.info("👈 Navigate to the **🔬 Dashboard** to test the live model!")

elif page == "🗂️ Training Data Explorer":
    st.markdown("<h1 style='text-align: center;'>🗂️ Training Data Explorer</h1>", unsafe_allow_html=True)
    st.write("To build a highly accurate AI, it must learn from hundreds of real-world medical cases. Our model was trained on a comprehensive Kaggle dataset consisting of distinct lung categories.")
    
    data = {
        "Category": ["Adenocarcinoma", "Large Cell Carcinoma", "Squamous Cell Carcinoma", "Normal (Healthy)"],
        "Description": [
            "Most common form of lung cancer, typically starting in the mucus-secreting glands.",
            "Fast-growing tumors that can appear anywhere in the lungs.",
            "Starts in the flat cells that line the inside of the airways.",
            "Healthy lung tissue showing no signs of malignant nodules."
        ]
    }
    st.table(pd.DataFrame(data))

elif page == "🔬 AI Diagnosis Dashboard":
    st.markdown("<h1 style='text-align: center;'>🔬 Live AI Diagnosis Dashboard</h1>", unsafe_allow_html=True)
    
    if model is None:
        st.error(f"⚠️ Model not found. Please train the model first.")
    else:
        # FEATURE: Mode Selector for Side-by-Side
        mode = st.radio("Select Dashboard Mode:", ["👤 Single Patient Scan", "⚖️ Compare Two Scans (Side-by-Side)"], horizontal=True)
        st.markdown("---")
        
        if mode == "👤 Single Patient Scan":
            uploaded_file = st.file_uploader("Drop a CT Scan (JPG/PNG) here...", type=["jpg", "jpeg", "png"])
            if uploaded_file is not None:
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    analyze_and_display_scan(uploaded_file, st)
                    
        elif mode == "⚖️ Compare Two Scans (Side-by-Side)":
            st.write("Upload two different CT scans to see how the AI differentiates between them simultaneously.")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("<h3 style='text-align:center;'>Patient A</h3>", unsafe_allow_html=True)
                file_a = st.file_uploader("Upload Scan A...", type=["jpg", "jpeg", "png"], key="a")
                    
            with col2:
                st.markdown("<h3 style='text-align:center;'>Patient B</h3>", unsafe_allow_html=True)
                file_b = st.file_uploader("Upload Scan B...", type=["jpg", "jpeg", "png"], key="b")
                
            if file_a is not None and file_b is not None:
                st.markdown("---")
                col_res1, col_res2 = st.columns(2)
                with col_res1:
                    analyze_and_display_scan(file_a, st)
                with col_res2:
                    analyze_and_display_scan(file_b, st)
            elif file_a is not None or file_b is not None:
                st.info("Please upload the second scan to begin the side-by-side comparison.")

elif page == "📊 Model Analytics":
    st.markdown("<h1 style='text-align: center;'>📊 Model Architecture & Analytics</h1>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="glass-card" style="text-align: left;">
            <h3 style="color: #00d2ff; margin-top: 0;">🧠 CNN Architecture</h3>
            <p>Built using the TensorFlow Keras <b>Functional API</b>.</p>
            <ul style="color: #e0e0e0; line-height: 1.8;">
                <li><b>Input Layer:</b> 256x256x3 RGB Tensors</li>
                <li><b>Block 1:</b> Conv2D (32 filters) + MaxPool</li>
                <li><b>Block 2:</b> Conv2D (64 filters) + MaxPool</li>
                <li><b>Block 3 (Grad-CAM Target):</b> Conv2D (128 filters) + MaxPool</li>
                <li><b>Dense Head:</b> 128 Neurons + 50% Dropout</li>
                <li><b>Output Layer:</b> Softmax classification</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div class="glass-card" style="text-align: left; height: 90%;">
            <h3 style="color: #00d2ff; margin-top: 0;">📈 Training Performance</h3>
            <p style="color: #e0e0e0; font-size: 1.05rem;">The model was trained for 15 epochs using the Adam Optimizer and Sparse Categorical Crossentropy Loss.</p>
            <p style="color: #e0e0e0; font-size: 1.05rem;">By explicitly linking layers in the Functional API, the model securely retains spatial features before flattening. This specific architectural choice is what enables the deep <b>Grad-CAM visualization</b> capabilities shown in the live dashboard.</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    st.markdown("<h3 style='text-align: center; color: #00d2ff;'>Statistical Confusion Matrix</h3>", unsafe_allow_html=True)
    
    if os.path.exists(CM_PATH):
        col_cm1, col_cm2 = st.columns([2, 1])
        with col_cm1:
            st.image(CM_PATH, use_container_width=True)
        with col_cm2:
            st.markdown("""
            <div class="glass-card" style="text-align: left; margin-top: 20px;">
                <h4 style="color: #00e676; margin-top: 0;">How to read this chart:</h4>
                <p style="color: #e0e0e0; font-size: 0.95rem;">The <b>dark diagonal line</b> going from top-left to bottom-right represents every time the AI made a 100% correct prediction during its blind test.</p>
                <p style="color: #e0e0e0; font-size: 0.95rem;">Any numbers outside of that diagonal line represent a misclassification (where the AI confused one type of lung condition for another).</p>
                <p style="color: #e0e0e0; font-size: 0.95rem; margin-bottom: 0;">This grid serves as the statistical proof of the model's reliability for clinical deployment.</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Confusion matrix image not found. Ensure training completed successfully.")

elif page == "🤖 Medical AI Copilot":
    st.markdown("<h1 style='text-align: center;'>🤖 Medical AI Copilot</h1>", unsafe_allow_html=True)
    api_key = st.text_input("Enter your Groq API Key to activate the Copilot:", type="password")
    
    if api_key:
        try:
            from groq import Groq
            client = Groq(api_key=api_key)
            # Dynamically fetch available models and FILTER out audio/private models
            try:
                models_list = client.models.list()
                safe_keywords = ["llama", "gemma", "mixtral", "gpt-oss", "qwen", "compound", "allam"]
                # Only keep models that are text-based and broadly available
                available_models = sorted([m.id for m in models_list.data if any(k in m.id.lower() for k in safe_keywords) and "guard" not in m.id.lower() and "tool-use" not in m.id.lower()])
                if not available_models:
                    available_models = ["openai/gpt-oss-20b", "qwen/qwen3.6-27b", "groq/compound-mini"]
            except:
                available_models = ["openai/gpt-oss-20b", "qwen/qwen3.6-27b", "groq/compound-mini"]
                
            st.markdown("<p style='color: #00d2ff; font-size: 0.9rem;'>Model Connection Successful!</p>", unsafe_allow_html=True)
            selected_model = st.selectbox("Choose the AI Brain:", available_models)
            
            if "messages" not in st.session_state:
                st.session_state.messages = [{"role": "assistant", "content": "Hello! I am the LungInsight AI Copilot, powered by Groq. How can I help you today?"}]

            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            if prompt := st.chat_input("Ask a question..."):
                st.chat_message("user").markdown(prompt)
                st.session_state.messages.append({"role": "user", "content": prompt})
                
                chat_history = [{"role": "system", "content": "You are an expert medical AI assistant embedded in a student's project exhibition."}]
                for msg in st.session_state.messages:
                    chat_history.append({"role": msg["role"], "content": msg["content"]})
                
                with st.spinner("Thinking..."):
                    completion = client.chat.completions.create(model=selected_model, messages=chat_history, temperature=0.7)
                    response_text = completion.choices[0].message.content
                
                with st.chat_message("assistant"):
                    st.markdown(response_text)
                st.session_state.messages.append({"role": "assistant", "content": response_text})
        except Exception as e:
            st.error(f"API Error: {e}")
