import streamlit as st
import pandas as pd
import numpy as np

# --- 1. Custom CSS for ChatGPT-like Blue Theme ---
# We use st.markdown with unsafe_allow_html=True to inject custom CSS
def load_css():
    st.markdown("""
        <style>
        /* Base Configuration & Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
        html, body, [class*="st-emotion-cache"] {
            font-family: 'Inter', sans-serif !important;
            color: #E0E7FF; /* Light text color */
        }
        
        /* Main Page Background with Blue Gradient */
        .main {
            background: linear-gradient(135deg, #1A4D6F 0%, #0F2D40 100%) !important;
            padding: 2rem;
        }

        /* Sidebar Styling (Darker Slate Blue) */
        [data-testid="stSidebar"] {
            background-color: #0F172A !important; 
            border-right: 1px solid #1e293b;
            box-shadow: 2px 0 10px rgba(0, 0, 0, 0.2);
        }
        
        /* Sidebar Navigation Buttons */
        [data-testid="stSidebar"] .stButton > button {
            background-color: transparent;
            color: #AECBFA;
            border: none;
            text-align: left;
            padding: 0.5rem 1rem;
            margin-bottom: 0.5rem;
            border-radius: 8px;
            width: 100%;
            transition: background-color 0.2s, color 0.2s;
        }
        
        [data-testid="stSidebar"] .stButton > button:hover {
            background-color: #1e293b; /* Darker hover */
            color: #fff;
        }

        /* Highlight the 'New Chat' button (Primary Blue) */
        [data-testid="stSidebar"] .new-chat-btn button {
            background-color: #4A90E2 !important;
            color: white !important;
            font-weight: 700;
            margin-bottom: 2rem;
            box-shadow: 0 4px 10px rgba(74, 144, 226, 0.3);
        }

        [data-testid="stSidebar"] .new-chat-btn button:hover {
            background-color: #3C7DCF !important;
        }

        /* Content Card / Message Bubble Style */
        .forecast-card, .chat-bubble {
            background-color: #1e293b; /* Slightly lighter than main BG for contrast */
            padding: 25px;
            border-radius: 12px;
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.4);
            margin-bottom: 20px;
            transition: transform 0.3s ease;
            border: 1px solid #2A3B4D;
        }
        
        /* The main container (mimicking the chat area) */
        [data-testid="stVerticalBlock"] {
            padding-top: 2rem;
        }

        /* User Message Style */
        .user-message {
            background-color: #4A90E2; 
            color: white;
            padding: 15px 20px;
            border-radius: 20px 20px 0 20px;
            max-width: 70%;
            float: right;
            clear: both;
            margin-bottom: 15px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
        }

        /* LLM Response/System Message Style */
        .llm-message-container {
            clear: both;
            float: left;
            width: 100%;
        }

        /* Chat Input Area (mimics the sticky input at the bottom) */
        [data-testid="stForm"] {
            position: fixed;
            bottom: 0;
            left: 0;
            right: 0;
            padding: 20px 40px;
            background-color: #0F172A; /* Match sidebar */
            border-top: 1px solid #1e293b;
            box-shadow: 0 -5px 15px rgba(0, 0, 0, 0.3);
            z-index: 1000; 
        }

        [data-testid="stForm"] [data-testid="stTextInput"] {
            width: 80%;
            margin: 0 auto;
        }

        /* Primary Button Style (e.g., View Details, Download) */
        .stButton button {
            background-color: #4A90E2;
            color: white;
            border-radius: 6px;
            border: none;
            padding: 8px 15px;
            margin-right: 10px;
            transition: background-color 0.2s;
        }
        
        .stButton button:hover {
            background-color: #3C7DCF;
        }

        /* Ensure input and text areas look good */
        input[type="text"], textarea {
            background-color: #1e293b !important;
            color: #E0E7FF !important;
            border-color: #2A3B4D !important;
            border-radius: 8px;
        }
        
        /* Remove Streamlit header/footer for cleaner look */
        #MainMenu, footer {
            visibility: hidden;
        }
        </style>
    """, unsafe_allow_html=True)

# --- 2. Streamlit Page Configuration ---
st.set_page_config(
    page_title="AI Forecasting Chatbot",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load the custom CSS theme
load_css()

# --- 3. Sidebar Navigation ---
with st.sidebar:
    st.markdown("<h2 style='color: #4A90E2; padding-top: 1rem;'>SupplyChain AI</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    # New Chat button (styled with the primary blue accent)
    st.markdown('<div class="new-chat-btn">', unsafe_allow_html=True)
    st.button("➕ New Chat")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Navigation links
    st.button("🏠 Dashboard")
    st.button("📊 Forecasts")
    st.button("📁 Data Explorer")
    st.button("⚙️ Settings")
    
    st.markdown("<div style='position: absolute; bottom: 20px; width: 80%;'><hr style='border-color: #2A3B4D;'>", unsafe_allow_html=True)
    st.markdown("👤 User Profile", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


# --- 4. Main Chat/Content Area ---
st.title("") # Clear default title

# Inject a container to manage the chat scroll (optional, but good for large convo)
# This uses st.empty() for structural control

st.markdown("""
<div style="overflow-y: auto; height: 75vh; padding-bottom: 100px;">
""", unsafe_allow_html=True)

# --- Mock Conversation and Content Cards ---

# 1. System/Intro Message
st.markdown(f"""
<div class="llm-message-container">
    <div class="chat-bubble" style="border-radius: 20px 20px 20px 0; max-width: 80%;">
        Hello! I'm your Supply Chain Forecasting Agent. I can analyze your dataset and predict demand, revenue, or inventory. 
        <br><br>
        **How can I help you forecast today?**
    </div>
</div>
""", unsafe_allow_html=True)

# 2. User Message
st.markdown("""
<div class="user-message">
    Predict sales for next quarter using 'TotalRevenue' and aggregate to a weekly level.
</div>
<div style="clear: both;"></div>
""", unsafe_allow_html=True)


# 3. Forecast Result Card (The Main Content Block)
st.markdown("""
<div class="llm-message-container">
    <div class="forecast-card" style="border-radius: 0 20px 20px 20px; max-width: 95%;">
        <h3 style='color: #4A90E2; margin-top: 0;'>Q4 2025 Weekly TotalRevenue Forecast</h3>
        <p style='color: #AECBFA;'>✅ **Model Selected:** LSTM Daily TotalRevenue Forecaster (using CPU fallback).</p>
        <p style='color: #AECBFA;'>⚠️ **Note:** The model was loaded successfully in this run, but you may need to fix the Keras version mismatch in your actual backend (as per the logs).</p>

        <!-- Mock Forecast Chart -->
        <div style="height: 300px; background-color: #0F172A; border-radius: 8px; margin-bottom: 20px; padding: 10px; border: 1px dashed #4A90E2;">
            <p style='color: #AECBFA; text-align: center; padding-top: 100px;'>[Interactive Forecast Chart Goes Here]</p>
            <p style='color: #64748B; text-align: center;'>Predicted Revenue Trend (Actuals vs. Forecast)</p>
        </div>

        <!-- Key Insights Table -->
        <h4 style='color: #AECBFA;'>Key Factors Influencing Q4 Sales:</h4>
        <table style="width: 100%; border-collapse: collapse;">
            <thead>
                <tr style='background-color: #2A3B4D; color: white;'>
                    <th style='padding: 8px; text-align: left; border: 1px solid #1e293b;'>Factor</th>
                    <th style='padding: 8px; text-align: left; border: 1px solid #1e293b;'>Impact ($\$$)</th>
                    <th style='padding: 8px; text-align: left; border: 1px solid #1e293b;'>Confidence</th>
                </tr>
            </thead>
            <tbody>
                <tr style='background-color: #1e293b;'>
                    <td style='padding: 8px; border: 1px solid #2A3B4D;'>Customer: Walmart Peak Season</td>
                    <td style='padding: 8px; border: 1px solid #2A3B4D;'>+12,500</td>
                    <td style='padding: 8px; border: 1px solid #2A3B4D;'>High</td>
                </tr>
                <tr style='background-color: #1e293b;'>
                    <td style='padding: 8px; border: 1px solid #2A3B4D;'>Location: East Coast Distribution</td>
                    <td style='padding: 8px; border: 1px solid #2A3B4D;'>+4,100</td>
                    <td style='padding: 8px; border: 1px solid #2A3B4D;'>Medium</td>
                </tr>
            </tbody>
        </table>

        <div style="margin-top: 20px;">
            <button onclick="alert('Viewing Details...')" style="background-color: #4A90E2; color: white; border: none; border-radius: 6px; padding: 8px 15px;">View Details</button>
            <button onclick="alert('Downloading Data...')" style="background-color: #4A90E2; color: white; border: none; border-radius: 6px; padding: 8px 15px;">Download Data</button>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Close the main scrolling div
st.markdown("""
</div>
""", unsafe_allow_html=True)


# --- 5. Sticky Chat Input at the Bottom ---
with st.form(key='chat_form'):
    col1, col2 = st.columns([10, 1])
    
    with col1:
        user_input = st.text_input(
            "Ask a follow-up question...", 
            placeholder="Ask a follow-up question or refine the forecast...", 
            label_visibility="collapsed"
        )
    
    with col2:
        submit_button = st.form_submit_button(label="Send")

    if submit_button and user_input:
        # Simple logic to show user input for demonstration
        st.info(f"You asked: {user_input}")