"""
Streamlit Frontend with FastAPI Backend Integration
Matches llm_integrated.py UI/UX with 3-tab system
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import time
import os
import hashlib
import base64
import io
from dotenv import load_dotenv
from datetime import datetime
from typing import Dict, Any, Optional

load_dotenv()

# Configuration
FASTAPI_URL = os.getenv("FASTAPI_URL", "http://localhost:8000")
API_TOKEN = os.getenv("FASTAPI_API_TOKEN", "forecasting-api-token-v1")

st.set_page_config(
    page_title="InsightFlow AI Agent",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS
# Replace the existing Custom CSS section with this:

# Custom CSS with exact sidebar specifications
st.markdown("""
<style>
    /* Main app background */
    .stApp {
        background: linear-gradient(135deg, #87CEEB 0%, #98D8F0 100%);
        background-attachment: fixed;
    }
    
    /* Main content card - frosted glass effect */
    .main-card {
        background: rgba(216, 229, 240, 0.85);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.3);
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }
    
    /* Sidebar styling - EXACT specifications */
    .css-1d391kg, .css-1lcbmhc, [data-testid="stSidebar"] {
        background-color: #2A3C59 !important;
        border-radius: 0px !important;
    }
    
    .sidebar .sidebar-content {
        background-color: #2A3C59;
        color: white;
    }
    
    /* New Chat button - EXACT specifications */
    .stButton>button {
        background-color: #5580FF !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 14px 20px !important;
        width: 100% !important;
        margin-bottom: 2rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
    }
    
    /* Navigation links styling */
    .nav-section {
        margin: 2rem 0;
    }
    
    .nav-link {
        display: flex;
        align-items: center;
        padding: 12px 16px;
        margin: 8px 0;
        color: white !important;
        text-decoration: none;
        border-radius: 8px;
        transition: background-color 0.2s;
        font-weight: 500;
    }
    
    .nav-link:hover {
        background-color: rgba(255, 255, 255, 0.1);
    }
    
    .nav-icon {
        margin-right: 12px;
        width: 20px;
        text-align: center;
    }
    
    /* User profile area */
    .user-profile {
        position: absolute;
        bottom: 2rem;
        left: 1rem;
        right: 1rem;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 1rem;
        border-top: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .user-icon {
        width: 32px;
        height: 32px;
        border: 2px solid white;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
    }
    /* Add this to your CSS section */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
        background-color: transparent !important;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: rgba(255, 255, 255, 0.7) !important;
        border-radius: 8px 8px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #2A3C59 !important;
    }

    .stTabs [aria-selected="true"] {
        background-color: #2A3C59 !important;
        color: white !important;
    }

    /* Make tab content background match the main app background */
    .stTabs [data-baseweb="tab-panel"] {
        background-color: transparent !important;
        padding: 0 !important;
    }

    /* Remove any dark backgrounds from tab content */
    section[data-testid="stTabPanel"] {
        background-color: transparent !important;
    }        
    
    /* Chat message styling */
    .user-message {
        background-color: #4A70D0;
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 18px 18px 4px 18px;
        margin: 1rem 0;
        max-width: 70%;
        margin-left: auto;
        box-shadow: 0 4px 16px rgba(74, 112, 208, 0.3);
    }
    
    /* Chatbot response card */
    .chatbot-card {
        background-color: #2A3C59;
        color: white;
        padding: 2rem;
        border-radius: 16px;
        margin: 1.5rem 0;
        box-shadow: 0 8px 32px rgba(42, 60, 89, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Chart container styling */
    .chart-container {
        margin: 24px 0 !important;
        background-color: #2A3C59;
        border-radius: 8px;
        padding: 20px;
    }
    
    /* Key Factors table styling */
    .key-factors-container {
        background-color: #395175;
        padding: 1.5rem;
        border-radius: 8px;
        margin: 1.5rem 0;
    }
    
    /* Metrics styling */
    .metric-card {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(5px);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.3);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #2A3C59;
        margin-bottom: 0.5rem;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #5580FF;
        font-weight: 500;
    }
    
    /* Input field styling */
    .stTextInput>div>div>input {
        background-color: rgba(216, 229, 240, 0.8) !important;
        border: 1px solid rgba(255, 255, 255, 0.3) !important;
        border-radius: 12px !important;
        padding: 12px 16px !important;
        color: #2A3C59 !important;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: rgba(255, 255, 255, 0.7);
        border-radius: 8px 8px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #2A3C59 !important;
        color: white !important;
    }
    
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Session cards */
    .session-card {
        background: rgba(255, 255, 255, 0.1);
        padding: 0.8rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 3px solid #667eea;
        color: white;
    }
    
    .session-card:hover {
        background: rgba(255, 255, 255, 0.2);
        cursor: pointer;
    }
    
    .active-session {
        background: rgba(45, 156, 73, 0.3);
        border-left-color: #28a745;
    }
    
    /* Dataframe styling */
    .dataframe {
        background-color: transparent !important;
    }
    
    .dataframe thead th {
        background-color: rgba(85, 128, 255, 0.2) !important;
        color: white !important;
        border: none !important;
    }
    
    .dataframe tbody td {
        background-color: transparent !important;
        color: white !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1) !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

default_messages = [{"role": "assistant", "content": "Hello! Upload data for analysis or forecasting."}]

if "messages" not in st.session_state:
    st.session_state.messages = default_messages
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "dataset_info" not in st.session_state:
    st.session_state.dataset_info = None
if "forecast_data" not in st.session_state:
    st.session_state.forecast_data = None
if "current_forecast_data" not in st.session_state:
    st.session_state.current_forecast_data = None
if "all_sessions" not in st.session_state:
    st.session_state.all_sessions = []
if "file_hashes" not in st.session_state:
    st.session_state.file_hashes = {}
if "upload_complete" not in st.session_state:
    st.session_state.upload_complete = False
if "processed_df" not in st.session_state:
    st.session_state.processed_df = None
if "data_is_valid" not in st.session_state:
    st.session_state.data_is_valid = None
if "validation_warnings" not in st.session_state:
    st.session_state.validation_warnings = []
if "validation_critical" not in st.session_state:
    st.session_state.validation_critical = []

# ============================================================================
# API HELPER FUNCTIONS
# ============================================================================

def api_request(method: str, endpoint: str, data=None, files=None, params=None):
    """Make API request with extended timeout for long-running operations"""
    headers = {"Authorization": f"Bearer {API_TOKEN}"}
    url = f"{FASTAPI_URL}{endpoint}"
    
    # Determine timeout based on endpoint type
    # Forecast operations need 15 minutes (900 seconds)
    # Other operations use shorter timeouts
    if endpoint and '/forecast' in endpoint:
        # Forecast endpoints: 15 minutes
        request_timeout = 900  # 15 minutes
    elif files:
        # File uploads: 5 minutes
        request_timeout = 300  # 5 minutes
    elif method == "GET":
        # GET requests (status checks, data retrieval): 30 seconds
        request_timeout = 30
    else:
        # Other POST requests: 5 minutes
        request_timeout = 300  # 5 minutes
    
    try:
        if method == "GET":
            response = requests.get(url, headers=headers, params=params, timeout=request_timeout)
        elif method == "POST":
            if files:
                response = requests.post(url, headers=headers, files=files, timeout=request_timeout)
            else:
                response = requests.post(url, headers=headers, json=data, timeout=request_timeout)
        elif method == "DELETE":
            response = requests.delete(url, headers=headers, timeout=30)
        else:
            raise ValueError(f"Unsupported method: {method}")
        
        response.raise_for_status()
        return response.json()
    except requests.exceptions.Timeout:
        timeout_minutes = request_timeout // 60
        st.error(f"❌ Request timeout after {timeout_minutes} minutes. Backend may be slow or the operation is taking longer than expected.")
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"❌ API Error: {str(e)}")
        if hasattr(e, 'response') and e.response is not None:
            try:
                error_detail = e.response.json()
                st.error(f"Detail: {error_detail.get('detail', 'Unknown')}")
            except:
                pass
        return None

def check_health():
    """Check backend health"""
    try:
        response = requests.get(f"{FASTAPI_URL}/health", timeout=3)
        return response.status_code == 200
    except:
        return False

def fetch_all_sessions():
    """Fetch all sessions from backend"""
    result = api_request("GET", "/api/v1/sessions")
    return result if result else []

def get_file_hash(file_content):
    """Generate hash for file content"""
    return hashlib.md5(file_content).hexdigest()

def find_existing_session(file_content):
    """Check if file already has an active session"""
    file_hash = get_file_hash(file_content)
    return st.session_state.file_hashes.get(file_hash)

def clear_all_data_states():
    """Reset all data-related session state"""
    st.session_state.session_id = None
    st.session_state.dataset_info = None
    st.session_state.processed_df = None
    st.session_state.data_is_valid = None
    st.session_state.validation_warnings = []
    st.session_state.validation_critical = []
    st.session_state.forecast_data = None
    st.session_state.current_forecast_data = None
    st.session_state.upload_complete = False
    st.session_state.messages = default_messages

def switch_session(session_id: str):
    """Switch to different session"""
    st.session_state.session_id = session_id
    st.session_state.messages = []
    st.session_state.forecast_data = None
    st.session_state.current_forecast_data = None
    st.session_state.upload_complete = False
    
    st.session_state.messages.append({
        "role": "assistant",
        "content": f"📁 Switched to session: `{session_id[:8]}...`\n\nWhat would you like to do?"
    })

# ============================================================================
# FORECAST REQUEST DATA STRUCTURE
# ============================================================================

class ForecastRequest:
    """
    Data structure to represent forecast requests with frequency.
    
    Attributes:
        horizon_periods (int): Number of periods (not days)
        frequency (str): 'D' for daily, 'W' for weekly, 'M' for monthly
        model_preference (str): 'fastest', 'robust', or None
    """
    
    def __init__(
        self, 
        horizon_periods: int, 
        frequency: str = 'D',
        model_preference: Optional[str] = None
    ):
        """
        Initialize ForecastRequest.
        
        Args:
            horizon_periods: Number of periods to forecast (not days)
            frequency: Frequency of the forecast ('D' for daily, 'W' for weekly, 'M' for monthly)
            model_preference: Model preference ('fastest', 'robust', or None)
        """
        # Validate frequency
        if frequency not in ['D', 'W', 'M']:
            raise ValueError(f"Invalid frequency: {frequency}. Must be 'D' (daily), 'W' (weekly), or 'M' (monthly)")
        
        # Validate model_preference
        if model_preference is not None and model_preference not in ['fastest', 'robust']:
            raise ValueError(f"Invalid model_preference: {model_preference}. Must be 'fastest', 'robust', or None")
        
        self.horizon_periods = horizon_periods
        self.frequency = frequency
        self.model_preference = model_preference
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert ForecastRequest to dictionary.
        
        Returns:
            Dictionary representation of the forecast request
        """
        result = {
            'horizon_periods': self.horizon_periods,
            'frequency': self.frequency
        }
        if self.model_preference:
            result['model_preference'] = self.model_preference
        return result
    
    def __repr__(self) -> str:
        """String representation of ForecastRequest"""
        model_pref_str = f", model_preference='{self.model_preference}'" if self.model_preference else ""
        return f"ForecastRequest(horizon_periods={self.horizon_periods}, frequency='{self.frequency}'{model_pref_str})"

class IntentResult:
    """
    Data structure to store structured intent detection results.
    
    Attributes:
        intent (str): Detected intent (e.g., 'query_forecast', 'analytics_toolkit', etc.)
        parameters (dict): Additional parameters extracted from the query (empty by default)
        confidence (float): Confidence score (1.0 for exact matches, 0.8 for synonyms)
    """
    
    def __init__(
        self, 
        intent: str,
        parameters: Optional[Dict[str, Any]] = None,
        confidence: float = 1.0
    ):
        """
        Initialize IntentResult.
        
        Args:
            intent: Detected intent string (e.g., 'query_forecast', 'analytics_toolkit', etc.)
            parameters: Additional parameters extracted from the query (default: empty dict)
            confidence: Confidence score (1.0 for exact matches, 0.8 for synonyms, default: 1.0)
        """
        self.intent = intent
        self.parameters = parameters if parameters is not None else {}
        self.confidence = confidence
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert IntentResult to dictionary.
        
        Returns:
            Dictionary representation of the intent result
        """
        return {
            'intent': self.intent,
            'parameters': self.parameters,
            'confidence': self.confidence
        }
    
    def __repr__(self) -> str:
        """String representation of IntentResult"""
        params_str = f", parameters={self.parameters}" if self.parameters else ""
        return f"IntentResult(intent='{self.intent}'{params_str}, confidence={self.confidence})"

# ============================================================================
# QUERY ROUTING LOGIC
# ============================================================================

def extract_forecast_parameters(message: str) -> ForecastRequest:
    """
    Extract forecast parameters from any message.
    Works independently of intent detection.
    Returns a ForecastRequest object with horizon_periods, frequency, and model_preference.
    
    This function extracts:
    - Horizon periods (number of periods to forecast)
    - Frequency ('D' for daily, 'W' for weekly, 'M' for monthly)
    - Model preference ('fastest', 'robust', or None)
    
    Examples:
        - '6-month prediction' → ForecastRequest(6, 'M')
        - 'monthly forecast' → ForecastRequest(1, 'M')
        - '20-day forecast' → ForecastRequest(20, 'D')
        - '10 weeks' → ForecastRequest(10, 'W')
        - 'forecast with robust model' → ForecastRequest(30, 'D', 'robust')
        - 'fast forecast for 5 months' → ForecastRequest(5, 'M', 'fastest')
        - '30' (no unit) → ForecastRequest(30, 'D') [default: 30 days]
    """
    import re
    message_lower = message.lower()
    numbers = re.findall(r'\d+', message_lower)
    
    # Extract model preference
    model_preference = None
    if any(word in message_lower for word in ['fastest', 'fast', 'quick', 'quickly', 'speed']):
        model_preference = 'fastest'
    elif any(word in message_lower for word in ['robust', 'accurate', 'best', 'quality', 'precise']):
        model_preference = 'robust'
    
    # Check for monthly frequency
    if 'month' in message_lower or 'monthly' in message_lower:
        periods = int(numbers[0]) if numbers else 1
        return ForecastRequest(horizon_periods=periods, frequency='M', model_preference=model_preference)
    
    # Check for weekly frequency
    elif 'week' in message_lower or 'weekly' in message_lower:
        periods = int(numbers[0]) if numbers else 1
        return ForecastRequest(horizon_periods=periods, frequency='W', model_preference=model_preference)
    
    # Check for daily frequency (explicit)
    elif 'day' in message_lower and numbers:
        periods = int(numbers[0])
        return ForecastRequest(horizon_periods=periods, frequency='D', model_preference=model_preference)
    
    # Check for quarterly (treat as monthly - 3 months = 3 periods)
    elif 'quarter' in message_lower or 'quarterly' in message_lower:
        periods = int(numbers[0]) * 3 if numbers else 3
        return ForecastRequest(horizon_periods=periods, frequency='M', model_preference=model_preference)
    
    # Check for yearly (treat as monthly - 12 months = 12 periods)
    elif 'year' in message_lower or 'yearly' in message_lower or 'annual' in message_lower:
        periods = int(numbers[0]) * 12 if numbers else 12
        return ForecastRequest(horizon_periods=periods, frequency='M', model_preference=model_preference)
    
    # If just a number without unit, assume daily (backward compatibility)
    elif numbers:
        periods = int(numbers[0])
        return ForecastRequest(horizon_periods=periods, frequency='D', model_preference=model_preference)
    
    # Default fallback: 30 days (backward compatibility)
    else:
        return ForecastRequest(horizon_periods=30, frequency='D', model_preference=model_preference)

def extract_horizon_from_message(message: str) -> ForecastRequest:
    """
    Extract forecast horizon from user message with frequency awareness.
    Returns a ForecastRequest object with horizon_periods and frequency.
    
    This is a convenience wrapper around extract_forecast_parameters().
    For backward compatibility, it maintains the same interface.
    
    Examples:
        - '6-month prediction' → ForecastRequest(6, 'M')
        - 'monthly forecast' → ForecastRequest(1, 'M')
        - '20-day forecast' → ForecastRequest(20, 'D')
        - '10 weeks' → ForecastRequest(10, 'W')
        - '30' (no unit) → ForecastRequest(30, 'D') [default: 30 days]
    """
    # Use the more comprehensive extract_forecast_parameters() function
    return extract_forecast_parameters(message)


def detect_query_intent(query: str, has_data: bool) -> IntentResult:
    """
    Route queries to appropriate handler.
    Returns an IntentResult object with detected intent and extracted parameters.
    For forecast intents, parameters include horizon_periods, frequency, and model_preference
    extracted via extract_forecast_parameters().
    """
    query_lower = query.lower()
    
    # Check if forecast data already exists (for querying existing forecasts)
    has_forecast_data = st.session_state.current_forecast_data is not None and \
                       st.session_state.current_forecast_data.get('values')
    
    # Explicit new forecast generation phrases (defined early for use in multiple checks)
    # Includes synonyms: predict, prediction, outlook, projection, trend, future, next month/week, expected sales, what will happen, upcoming
    new_forecast_phrases = [
        # Direct forecast phrases
        'run forecast', 'generate forecast', 'create forecast', 'do forecast',
        'new forecast', 'make forecast', 'forecast for', 'forecast next',
        'predict next', 'forecast the next', 'generate a forecast',
        'forecast for the next', 'predict for the next', 'create a forecast',
        # Prediction synonyms
        'run prediction', 'generate prediction', 'create prediction', 'make prediction',
        'predict for', 'predict the next', 'generate a prediction',
        # Outlook and projection
        'outlook', 'generate outlook', 'create outlook', 'show outlook',
        'projection', 'generate projection', 'create projection', 'show projection',
        # Future-focused phrases
        'what will happen', 'what will be', 'what to expect', 'expected sales',
        'expected demand', 'expected value', 'expected revenue',
        # Temporal + prediction combinations
        'next month', 'next week', 'next quarter', 'next year',
        'future sales', 'future demand', 'future trend', 'future outlook',
        # Trend-based
        'show trend', 'analyze trend', 'trend analysis', 'trend forecast',
        'trend prediction', 'trend outlook', 'trend projection',
        # Upcoming
        'upcoming sales', 'upcoming demand', 'upcoming period', 'upcoming months',
        'upcoming weeks', 'upcoming forecast', 'upcoming prediction'
    ]
    
    is_new_forecast_request = any(phrase in query_lower for phrase in new_forecast_phrases)
    
    # 1. VISUALIZATION (highest priority)
    viz_keywords = ['plot', 'chart', 'visualize', 'graph', 'show chart', 'histogram', 
                   'scatter', 'bar chart', 'line chart', 'pie chart', 'boxplot', 
                   'visualization', 'create visualization']
    if has_data and any(keyword in query_lower for keyword in viz_keywords):
        return IntentResult(intent='visualization', parameters={}, confidence=1.0)
    
    # 2. CHECK FOR FORECAST QUERIES (before forecasting generation)
    # Keywords that indicate user is querying existing forecast (not generating new one)
    forecast_query_keywords = [
        'which', 'what', 'when', 'where', 'how many', 'how much',
        'highest', 'lowest', 'maximum', 'minimum', 'max', 'min',
        'peak', 'best', 'worst', 'top', 'bottom',
        'from the forecast', 'in the forecast', 'of the forecast',
        'from forecast', 'in forecast', 'of forecast',
        'show me', 'tell me', 'find', 'identify', 'calculate', 'compute',
        'average', 'mean', 'trend', 'trends', 'compare', 'difference'
    ]
    
    # Explicit forecast query phrases (highest priority for detection)
    forecast_query_phrases = [
        'which day', 'which period', 'which date', 'what day', 'what period',
        'peak sales', 'peak demand', 'peak value', 'highest sales', 'highest demand',
        'lowest sales', 'lowest demand', 'minimum sales', 'minimum demand',
        'from the forecast', 'in the forecast', 'of the forecast',
        'forecast shows', 'forecast indicates', 'forecast says',
        'show me the forecast', 'tell me about the forecast'
    ]
    
    # Check if question is about existing forecast (has query keywords/phrases)
    is_forecast_query = (
        any(phrase in query_lower for phrase in forecast_query_phrases) or
        any(kw in query_lower for kw in forecast_query_keywords)
    )
    
    # If it's a forecast query (not a new forecast request), route to chat endpoint
    # The backend agent will check if forecast exists and handle accordingly
    if is_forecast_query and not is_new_forecast_request:
        return IntentResult(intent='general', parameters={}, confidence=1.0)  # Route to chat endpoint where agent can detect query_forecast intent
    
    # 3. ANALYTICS TOOLKIT
    analytics_keywords = {
        'average': ['average', 'mean', 'avg'],
        'basic_stats': ['statistics', 'stats', 'summary', 'describe'],
        'correlation': ['correlation', 'correlate', 'relationship'],
        'outliers': ['outlier', 'anomaly', 'unusual'],
    }
    
    if has_data:
        for analysis_type, keywords in analytics_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                # Not a forecast query - check for forecasting synonyms
                forecast_synonyms = [
                    'forecast', 'predict', 'prediction', 'outlook', 'projection',
                    'future', 'next month', 'next week', 'expected', 'trend',
                    'what will happen', 'upcoming'
                ]
                if not any(word in query_lower for word in forecast_synonyms):
                    return IntentResult(intent='analytics_toolkit', parameters={}, confidence=1.0)
    
    # 4. DATA ANALYSIS
    analysis_keywords = [
        'analyze', 'analysis', 'examine', 'explore',
        'calculate', 'compute', 'find', 'filter',
        'group by', 'group', 'by region', 'by city'
    ]
    
    if has_data and any(keyword in query_lower for keyword in analysis_keywords):
        # Don't route to analytics if it's about forecast (check for forecasting synonyms)
        forecast_synonyms = [
            'forecast', 'prediction', 'outlook', 'projection', 'trend',
            'expected', 'what will happen', 'upcoming', 'future'
        ]
        if has_forecast_data and any(word in query_lower for word in forecast_synonyms):
            return IntentResult(intent='general', parameters={}, confidence=1.0)  # Route to chat for forecast queries
        return IntentResult(intent='analytics_toolkit', parameters={}, confidence=1.0)
    
    # 5. FORECASTING GENERATION (only if explicitly requesting new forecast)
    # Check for explicit new forecast requests
    if is_new_forecast_request:
        # Extract forecast parameters from the query
        forecast_request = extract_forecast_parameters(query)
        forecast_params = forecast_request.to_dict()
        return IntentResult(intent='forecast', parameters=forecast_params, confidence=1.0)
    
    # Also check for temporal + prediction word combination (but not if forecast exists and it's a query)
    # Expanded temporal words
    has_temporal = any(word in query_lower for word in [
        'next', 'future', 'upcoming', 'tomorrow', 'forthcoming', 'coming'
    ])
    
    # Expanded prediction words (forecasting synonyms)
    has_prediction_word = any(word in query_lower for word in [
        'forecast', 'predict', 'prediction', 'project', 'estimate',
        'outlook', 'projection', 'trend', 'expected', 'anticipate',
        'what will', 'what to expect'
    ])
    
    # Only route to forecast generation if:
    # 1. Has temporal + prediction words AND
    # 2. Either no forecast exists OR it's explicitly a new forecast request
    if has_temporal and has_prediction_word:
        if not has_forecast_data or is_new_forecast_request:
            # Extract forecast parameters from the query
            forecast_request = extract_forecast_parameters(query)
            forecast_params = forecast_request.to_dict()
            return IntentResult(intent='forecast', parameters=forecast_params, confidence=1.0)
        else:
            # Forecast exists and user might be asking about it - check if it's a query
            forecast_query_keywords = [
                'which', 'what', 'when', 'where', 'how many', 'how much',
                'highest', 'lowest', 'maximum', 'minimum', 'max', 'min',
                'peak', 'best', 'worst', 'top', 'bottom',
                'show me', 'tell me', 'find', 'identify', 'calculate', 'compute'
            ]
            is_forecast_query = any(kw in query_lower for kw in forecast_query_keywords)
            if is_forecast_query:
                return IntentResult(intent='general', parameters={}, confidence=1.0)  # Route to chat for proper intent detection
            else:
                # Extract forecast parameters from the query
                forecast_request = extract_forecast_parameters(query)
                forecast_params = forecast_request.to_dict()
                return IntentResult(intent='forecast', parameters=forecast_params, confidence=1.0)  # No query keywords, assume new forecast request
    
    # 6. GENERAL (route to chat endpoint for LLM-based intent detection)
    return IntentResult(intent='general', parameters={}, confidence=1.0)

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def create_forecast_plotly_chart(forecast_data):
    """Create a Plotly chart for forecast visualization - returns figure object"""
    if not forecast_data or not isinstance(forecast_data, dict):
        return None
    
    values = forecast_data.get('values', [])
    if not values:
        return None
    
    fig = go.Figure()
    
    # Create period labels (1-indexed)
    periods = list(range(1, len(values) + 1))
    
    # Add forecast line
    fig.add_trace(go.Scatter(
        x=periods,
        y=values,
        mode='lines+markers',
        name='Forecast',
        line=dict(color='#1f77b4', width=3),
        marker=dict(size=8, color='#1f77b4'),
        hovertemplate='Period: %{x}<br>Value: %{y:,.2f}<extra></extra>'
    ))
    
    # Add confidence intervals if available
    if forecast_data.get('confidence_intervals'):
        ci = forecast_data['confidence_intervals']
        
        if isinstance(ci, dict):
            upper = ci.get('upper', [])
            lower = ci.get('lower', [])
        elif isinstance(ci, list) and len(ci) > 0:
            # Handle list of tuples
            if isinstance(ci[0], (list, tuple)) and len(ci[0]) == 2:
                lower = [c[0] for c in ci]
                upper = [c[1] for c in ci]
            else:
                upper = []
                lower = []
        else:
            upper = []
            lower = []
        
        if upper and lower and len(upper) == len(values) and len(lower) == len(values):
            # Add upper bound
            fig.add_trace(go.Scatter(
                x=periods,
                y=upper,
                mode='lines',
                name='Upper Bound',
                line=dict(width=0),
                showlegend=False,
                hoverinfo='skip'
            ))
            
            # Add confidence interval fill
            fig.add_trace(go.Scatter(
                x=periods,
                y=lower,
                mode='lines',
                name='Confidence Interval',
                line=dict(width=0),
                fill='tonexty',
                fillcolor='rgba(31, 119, 180, 0.2)',
                showlegend=True,
                hoverinfo='skip'
            ))
    
    # Add peak value annotation if available
    if forecast_data.get('peak_value') is not None:
        peak_value = forecast_data.get('peak_value')
        peak_index = forecast_data.get('peak_index', values.index(max(values)) if values else 0)
        peak_period = peak_index + 1 if peak_index < len(periods) else len(periods)
        
        fig.add_annotation(
            x=peak_period,
            y=peak_value,
            text=f"Peak: {peak_value:,.2f}",
            showarrow=True,
            arrowhead=2,
            arrowcolor='red',
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='red',
            borderwidth=1
        )
    
    # Update layout
    model_used = forecast_data.get('model_used', 'Unknown Model')
    horizon = forecast_data.get('horizon', len(values))
    
    fig.update_layout(
        title=f'Forecast Results - {model_used} ({horizon} periods)',
        xaxis_title='Period',
        yaxis_title='Forecast Value',
        height=500,
        template='plotly_white',
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    return fig

def show_forecast_chart(forecast_data):
    """Display forecast visualization in Forecast Dashboard"""
    fig = create_forecast_plotly_chart(forecast_data)
    if fig:
        st.plotly_chart(fig, use_container_width=True, key="forecast_dashboard_chart")
    else:
        st.info("No forecast data to display")

# ============================================================================
# SIDEBAR
# ============================================================================

# Replace the existing sidebar section with this:

# Sidebar with navigation
with st.sidebar:
    st.markdown("""
    <div style='padding: 1rem;'>
    """, unsafe_allow_html=True)
    
    # Primary Action Button - New Chat
    if st.button("New Chat", key="new_chat", use_container_width=True):
        st.session_state.messages = default_messages
        clear_all_data_states()
        st.rerun()
    
    # Navigation Links Section
    # Replace the Navigation Links Section in the sidebar with this:

# Navigation Links Section
st.markdown("""
<div class="nav-section">
    <div class="nav-link" onclick="switchToTab('forecast')">
        <span class="nav-icon">📊</span> Forecast Dashboard
    </div>
    <div class="nav-link" onclick="switchToTab('explorer')">
        <span class="nav-icon">📋</span> Data Explorer
    </div>
    <div class="nav-link" onclick="switchToTab('settings')">
        <span class="nav-icon">⚙️</span> Settings
    </div>
</div>

<script>
function switchToTab(tabName) {
    // This would switch tabs in Streamlit
    // For now, we'll show an alert. In a real implementation, you'd use Streamlit's JS API
    if (tabName === 'forecast') {
        window.parent.postMessage({type: 'streamlit:setComponentValue', key: 'tab_switch', value: 'forecast'}, '*');
    } else if (tabName === 'explorer') {
        window.parent.postMessage({type: 'streamlit:setComponentValue', key: 'tab_switch', value: 'explorer'}, '*');
    } else if (tabName === 'settings') {
        alert('Settings tab would open here');
    }
}
</script>
""", unsafe_allow_html=True)
# ============================================================================
# MAIN AREA - 3 TAB SYSTEM
# ============================================================================

tab_chat, tab_forecast, tab_explorer = st.tabs(["💬 Chat", "📊 Forecast Dashboard", "📁 Data Explorer"])

# ============================================================================
# TAB 1: CHAT
# ============================================================================

with tab_chat:
    st.header("InsightFlow AI Agent")
    st.caption("📊 FastAPI handles data questions | 🔮 FastAPI handles forecasting")
    
    # Display chat history
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg.get("content", ""))
            
            # Handle forecast charts (new - for forecast results in chat)
            if "forecast_chart" in msg or "forecast_data" in msg:
                forecast_data = msg.get("forecast_data")
                forecast_chart = msg.get("forecast_chart")
                
                # If we have forecast_data but no chart, create it
                if forecast_data and forecast_data.get('values') and forecast_chart is None:
                    forecast_chart = create_forecast_plotly_chart(forecast_data)
                
                # Display the chart
                if forecast_chart is not None:
                    st.plotly_chart(forecast_chart, use_container_width=True, key=f"forecast_chat_chart_{idx}")
                
                # Show quick stats if forecast_data is available
                if forecast_data and forecast_data.get('values'):
                    values = forecast_data.get('values', [])
                    st.markdown("---")
                    st.subheader("📊 Quick Statistics")
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Peak Value", f"{max(values):,.2f}")
                    with col2:
                        st.metric("Average", f"{sum(values)/len(values):,.2f}")
                    with col3:
                        st.metric("Total", f"{sum(values):,.2f}")
                    with col4:
                        st.metric("Periods", len(values))
                    
                    # Display forecast data table
                    st.markdown("---")
                    st.subheader("📋 Forecast Data Table")
                    
                    # Handle confidence intervals
                    confidence_intervals = forecast_data.get('confidence_intervals', {})
                    lower_bounds = []
                    upper_bounds = []
                    
                    if isinstance(confidence_intervals, dict):
                        lower_bounds = confidence_intervals.get('lower', [])
                        upper_bounds = confidence_intervals.get('upper', [])
                    elif isinstance(confidence_intervals, list) and len(confidence_intervals) > 0:
                        if isinstance(confidence_intervals[0], (list, tuple)) and len(confidence_intervals[0]) == 2:
                            lower_bounds = [ci[0] for ci in confidence_intervals]
                            upper_bounds = [ci[1] for ci in confidence_intervals]
                    
                    # Ensure lists are the same length as values
                    if len(lower_bounds) != len(values):
                        lower_bounds = [0] * len(values)
                    if len(upper_bounds) != len(values):
                        upper_bounds = [0] * len(values)
                    
                    forecast_df = pd.DataFrame({
                        'Period': range(1, len(values) + 1),
                        'Forecast_Value': values,
                        'Lower_Bound': lower_bounds,
                        'Upper_Bound': upper_bounds
                    })
                    st.dataframe(forecast_df, use_container_width=True, key=f"forecast_table_chat_{idx}")
            
            # Handle visualizations
            if "visualization" in msg:
                if isinstance(msg["visualization"], str):
                    try:
                        image_data = base64.b64decode(msg["visualization"])
                        st.image(image_data, use_column_width=True)
                    except:
                        st.error("Could not display visualization")
                else:
                    st.plotly_chart(msg["visualization"], use_container_width=True, key=f"chat_visualization_{idx}")
            
            # Handle forecast previews
            if "forecast_preview" in msg:
                preview = msg["forecast_preview"]
                forecast_df = pd.DataFrame(preview.get("forecast_df", {}))
                date_col = preview.get("date_col", "date")
                pred_col = preview.get("pred_col", "prediction")
                
                if not forecast_df.empty and date_col in forecast_df.columns and pred_col in forecast_df.columns:
                    try:
                        if not pd.api.types.is_datetime64_any_dtype(forecast_df[date_col]):
                            forecast_df[date_col] = pd.to_datetime(forecast_df[date_col])
                    except:
                        pass
                    
                    plot_cols = [date_col, pred_col]
                    for col in ['yhat_lower', 'yhat_upper', 'target_value']:
                        if col in forecast_df.columns:
                            plot_cols.append(col)
                    
                    plot_cols = [col for col in plot_cols if col in forecast_df.columns]
                    if len(plot_cols) >= 2:
                        st.line_chart(forecast_df[plot_cols], x=date_col)
                        
                        with st.expander("📊 View Forecast Data (First 10 rows)"):
                            display_cols = [date_col, pred_col]
                            if 'yhat_lower' in forecast_df.columns:
                                display_cols.append('yhat_lower')
                            if 'yhat_upper' in forecast_df.columns:
                                display_cols.append('yhat_upper')
                            st.dataframe(forecast_df[display_cols].head(10))
    
    # Chat input
    if prompt := st.chat_input(
        "Ask me anything..." if st.session_state.session_id else "Upload dataset or switch session...",
        disabled=not st.session_state.session_id
    ):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            has_data = st.session_state.session_id is not None
            # Detect intent and extract parameters using structured approach
            intent_result = detect_query_intent(prompt, has_data)
            intent = intent_result.intent
            # Note: intent_result.parameters contains extracted parameters (e.g., forecast parameters)
            
            st.caption(f"🎯 Routing to: {intent.replace('_', ' ').title()}")
            
            # Route 1: Analytics Toolkit
            if intent == 'analytics_toolkit':
                with st.spinner("Running analytics..."):
                    # Determine analytics type
                    query_lower = prompt.lower()
                    
                    if any(k in query_lower for k in ['average', 'mean', 'avg', 'statistics', 'stats']):
                        # Basic stats
                        result = api_request("POST", "/api/v1/analytics/basic_stats", {
                            "session_id": st.session_state.session_id
                        })
                        
                        if result and result.get("success"):
                            stats = result.get("statistics", {})
                            response = "✅ **Basic Statistics**\n\n"
                            for col, col_stats in stats.items():
                                response += f"**{col}:**\n"
                                response += f"- Mean: {col_stats.get('mean', 'N/A'):.2f}\n"
                                response += f"- Median: {col_stats.get('median', 'N/A'):.2f}\n"
                                response += f"- Std: {col_stats.get('std', 'N/A'):.2f}\n"
                                response += f"- Min: {col_stats.get('min', 'N/A'):.2f}\n"
                                response += f"- Max: {col_stats.get('max', 'N/A'):.2f}\n\n"
                        else:
                            response = f"❌ Error: {result.get('error', 'Unknown error')}"
                    
                    elif any(k in query_lower for k in ['correlation', 'correlate', 'relationship']):
                        # Correlation
                        result = api_request("POST", "/api/v1/analytics/correlation", {
                            "session_id": st.session_state.session_id
                        })
                        
                        if result and result.get("success"):
                            response = "✅ **Correlation Analysis**\n\nCorrelation matrix calculated successfully. Check Data Explorer tab for visualization."
                        else:
                            response = f"❌ Error: {result.get('error', 'Unknown error')}"
                    
                    elif any(k in query_lower for k in ['outlier', 'anomaly', 'unusual']):
                        response = "✅ **Outlier Detection**\n\nPlease specify which column to analyze for outliers."
                    
                    else:
                        response = "✅ **Analytics**\n\nI can help with:\n- Basic statistics\n- Correlations\n- Outlier detection\n\nWhat would you like to analyze?"
                    
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
            
            # Route 2: Visualization
            elif intent == 'visualization':
                with st.spinner("📊 Generating visualization..."):
                    # Parse visualization request
                    query_lower = prompt.lower()
                    
                    chart_type = 'histogram'
                    if 'scatter' in query_lower:
                        chart_type = 'scatter'
                    elif 'bar' in query_lower:
                        chart_type = 'bar'
                    elif 'line' in query_lower:
                        chart_type = 'line'
                    elif 'box' in query_lower:
                        chart_type = 'boxplot'
                    
                    result = api_request("POST", "/api/v1/analytics/visualization", {
                        "session_id": st.session_state.session_id,
                        "chart_type": chart_type
                    })
                    
                    if result and result.get("success"):
                        try:
                            image_data = base64.b64decode(result['image'])
                            st.image(image_data, use_column_width=True)
                            
                            response = f"📊 Generated {result.get('chart_type', 'visualization')}"
                            st.caption(f"Columns: {', '.join(result.get('columns', []))}")
                            
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": response,
                                "visualization": result['image']
                            })
                        except Exception as e:
                            response = f"📊 Error displaying visualization: {str(e)}"
                            st.error(response)
                            st.session_state.messages.append({"role": "assistant", "content": response})
                    else:
                        response = f"📊 Error: {result.get('error', 'Unknown error')}"
                        st.error(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
            
            # Route 3: Forecasting
            # Uses structured approach: parameters extracted by detect_query_intent() and stored in IntentResult
            elif intent == 'forecast':
                with st.spinner("🔮 Running forecast..."):
                    # Extract forecast parameters from IntentResult (structured approach)
                    # Parameters were already extracted by detect_query_intent() via extract_forecast_parameters()
                    forecast_params = intent_result.parameters
                    
                    # Get forecast parameters with defaults
                    horizon = forecast_params.get('horizon_periods', 30)  # Default to 30 periods if not found
                    frequency = forecast_params.get('frequency', 'D')  # Default to daily if not found
                    model_preference = forecast_params.get('model_preference')  # Optional, None if not specified
                    
                    # Display forecast info to user
                    freq_display = {'D': 'days', 'W': 'weeks', 'M': 'months'}.get(frequency, 'periods')
                    model_info = f" ({model_preference} model)" if model_preference else ""
                    st.caption(f"📅 Forecast: {horizon} {freq_display} ({frequency} frequency){model_info}")
                    
                # Build forecast request payload using extracted parameters
                forecast_payload = {
                    "session_id": st.session_state.session_id,
                    "horizon": horizon,  # From intent_result.parameters
                    "frequency": frequency,  # From intent_result.parameters
                }
                # Include model_preference only if specified in parameters
                if model_preference:
                    forecast_payload["model_preference"] = model_preference  # From intent_result.parameters
                
                result = api_request("POST", "/api/v1/forecast", forecast_payload)
                
                if not result:
                    response = "❌ Failed to start forecast job"
                    st.error(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    st.rerun()
                else:
                    job_id = result.get('job_id')
                    if not job_id:
                        response = "❌ No job ID returned from forecast request"
                        st.error(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
                        st.rerun()
                    else:
                        progress_placeholder = st.empty()
                        status_placeholder = st.empty()
                        
                        max_attempts = 50
                        for attempt in range(max_attempts):
                            time.sleep(0.2)
                            
                            status = api_request("GET", f"/api/v1/forecast/status/{job_id}")
                            if not status:
                                continue
                            
                            job_status = status.get('status', 'unknown')
                            
                            if job_status == 'completed':
                                progress_placeholder.success("✅ Forecast completed!")
                                
                                result_data = status.get('result', {})
                                forecast_data = result_data.get('forecast_data', {})
                                
                                if forecast_data and forecast_data.get('values'):
                                    st.session_state.current_forecast_data = forecast_data
                                    values = forecast_data.get('values', [])
                                    values_count = len(values)
                                    
                                    # Extract forecast details
                                    model_used = forecast_data.get('model_used', 'Unknown Model')
                                    forecast_horizon = forecast_data.get('horizon', values_count)
                                    
                                    # Calculate statistics
                                    if values:
                                        # Get peak value and date from forecast_data (set by backend from forecast_context)
                                        peak_value = forecast_data.get('peak_value')
                                        peak_date = forecast_data.get('peak_date', 'unknown')
                                        
                                        # If not in forecast_data, calculate from values
                                        if peak_value is None:
                                            peak_value = max(values)
                                            peak_index = values.index(peak_value)
                                            peak_period = peak_index + 1
                                        else:
                                            # Find the index of peak value
                                            try:
                                                peak_index = values.index(peak_value)
                                                peak_period = peak_index + 1
                                            except ValueError:
                                                peak_index = values.index(max(values))
                                                peak_period = peak_index + 1
                                        
                                        min_value = min(values)
                                        avg_value = sum(values) / len(values)
                                        total_forecasted = sum(values)
                                    else:
                                        peak_value = 0
                                        peak_index = 0
                                        min_value = 0
                                        avg_value = 0
                                        total_forecasted = 0
                                        peak_period = 0
                                        peak_date = 'unknown'
                                    
                                    # Get business report and insights
                                    business_report = result_data.get('business_report') or forecast_data.get('business_report', {})
                                    interpretation = result_data.get('interpretation', '')
                                    
                                    # Build comprehensive forecast summary message
                                    response_parts = [
                                        "🔮 **Forecast Complete!**\n",
                                        f"**Model Used:** {model_used}\n",
                                        f"**Forecast Horizon:** {forecast_horizon} periods\n",
                                        f"**Total Predictions:** {values_count}\n",
                                        "",
                                        "**📊 Key Statistics:**",
                                        f"- **Peak Value:** {peak_value:,.2f}" + (f" on {peak_date}" if peak_date and peak_date != 'unknown' else f" (Period {peak_period})"),
                                        f"- **Minimum Value:** {min_value:,.2f}",
                                        f"- **Average Value:** {avg_value:,.2f}",
                                        f"- **Total Forecasted:** {total_forecasted:,.2f}",
                                        ""
                                    ]
                                    
                                    # Add business insights if available
                                    if business_report:
                                        exec_summary = business_report.get('executive_summary', '')
                                        key_drivers = business_report.get('key_drivers', '')
                                        
                                        if exec_summary:
                                            response_parts.append("**💡 Executive Summary:**")
                                            response_parts.append(exec_summary)
                                            response_parts.append("")
                                        
                                        if key_drivers:
                                            response_parts.append("**🔑 Key Drivers:**")
                                            response_parts.append(key_drivers)
                                            response_parts.append("")
                                    elif interpretation:
                                        response_parts.append("**💡 Insights:**")
                                        response_parts.append(interpretation)
                                        response_parts.append("")
                                    
                                    # Add confidence intervals info if available
                                    if forecast_data.get('confidence_intervals'):
                                        ci = forecast_data['confidence_intervals']
                                        if ci.get('upper') and ci.get('lower'):
                                            response_parts.append("**📈 Confidence Intervals:** Available")
                                            response_parts.append("")
                                    
                                    response_parts.append("---")
                                    response_parts.append("📊 **View detailed visualization and analysis in the Forecast Dashboard tab.**")
                                    
                                    # Combine all parts into final response
                                    response = "\n".join(response_parts)
                                    
                                    # Create a Plotly chart for the forecast
                                    forecast_chart = create_forecast_plotly_chart(forecast_data)
                                    
                                    # Store business_report and interpretation in forecast_data for easy access
                                    if business_report:
                                        forecast_data['business_report'] = business_report
                                    if interpretation:
                                        forecast_data['interpretation'] = interpretation
                                    
                                    # Add to chat history with both text, chart, and full data
                                    st.session_state.messages.append({
                                        "role": "assistant", 
                                        "content": response,
                                        "forecast_chart": forecast_chart,  # Store chart for display
                                        "forecast_data": forecast_data,  # Store full data including business_report
                                        "business_report": business_report,  # Store separately for easy access
                                        "interpretation": interpretation  # Store separately for easy access
                                    })
                                else:
                                    # Handle case where forecast completed but no values
                                    error_msg = result_data.get('error', 'Forecast completed but no data returned')
                                    st.error(f"❌ {error_msg}")
                                    st.session_state.messages.append({"role": "assistant", "content": f"❌ {error_msg}"})
                                
                                st.rerun()
                                break
                            
                            elif job_status == 'failed':
                                error_msg = status.get('error', 'Unknown error occurred')
                                progress_placeholder.error(f"❌ Forecast failed")
                                status_placeholder.error(f"Error: {error_msg}")
                                response = f"❌ Forecast failed: {error_msg}"
                                st.session_state.messages.append({"role": "assistant", "content": response})
                                st.rerun()
                                break
                            
                            elif job_status in ['pending', 'processing']:
                                progress = status.get('progress', 0)
                                progress_placeholder.progress(progress / 100)
                                status_placeholder.info(f"🔄 Forecast in progress... {progress}%")
                            
                            if attempt == max_attempts - 1:
                                progress_placeholder.warning("⏰ Forecast taking longer than expected...")
                                status_placeholder.info("The forecast is still running in the background.")
            
            # Route 4: General Questions → LLM Chat (includes forecast queries)
            else:
                with st.spinner("🤔 Thinking..."):
                    # Route general questions to LLM chat endpoint
                    # This includes forecast queries when forecast data exists
                    # The agent will detect query_forecast intent and handle it appropriately
                    result = api_request("POST", "/api/v1/chat", {
                        "session_id": st.session_state.session_id,
                        "message": prompt
                    })
                    
                    if result and result.get("response"):
                        response = result["response"]
                        st.markdown(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
                    else:
                        error_msg = result.get('error', 'Unknown error') if result else 'No response from server'
                        response = f"❌ Error: {error_msg}"
                        st.error(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
            
            st.rerun()

# ============================================================================
# TAB 2: FORECAST DASHBOARD
# ============================================================================

with tab_forecast:
    st.header("Forecast Dashboard")
    st.caption("🔮 Results from FastAPI Forecasting Engine")
    
    if st.session_state.current_forecast_data:
        forecast_data = st.session_state.current_forecast_data
        
        # Show Business Interpretation at the top
        business_report = None
        interpretation = None
        
        # Try to get business_report from forecast_data
        if hasattr(forecast_data, 'business_report') or 'business_report' in forecast_data:
            business_report = forecast_data.get('business_report', {})
        
        # Also check if business_report is stored separately in session state
        if not business_report and hasattr(st.session_state, 'current_result'):
            if isinstance(st.session_state.current_result, dict):
                business_report = st.session_state.current_result.get('business_report')
                interpretation = st.session_state.current_result.get('interpretation', '')
        
        # Check in messages for interpretation (if not found in forecast_data)
        if not business_report and not interpretation:
            for msg in st.session_state.messages:
                msg_forecast_data = msg.get("forecast_data")
                # Check if this message has the same forecast data
                if msg_forecast_data and msg_forecast_data.get('values') == forecast_data.get('values'):
                    # Get business_report and interpretation from message
                    if msg.get("business_report"):
                        business_report = msg.get("business_report")
                    if msg.get("interpretation"):
                        interpretation = msg.get("interpretation")
                    # Also check in forecast_data stored in message
                    if msg_forecast_data.get('business_report'):
                        business_report = msg_forecast_data.get('business_report')
                    if msg_forecast_data.get('interpretation'):
                        interpretation = msg_forecast_data.get('interpretation')
                    break
        
        # Display Business Insights/Interpretation
        if business_report:
            st.subheader("📊 Business Insights")
            exec_summary = business_report.get('executive_summary', '')
            key_drivers = business_report.get('key_drivers', '')
            scenario_planning = business_report.get('scenario_planning', '')
            
            if exec_summary:
                st.markdown("**💡 Executive Summary:**")
                st.markdown(exec_summary)
                st.markdown("")
            
            if key_drivers:
                st.markdown("**🔑 Key Drivers:**")
                st.markdown(key_drivers)
                st.markdown("")
            
            if scenario_planning:
                with st.expander("📈 View Scenario Planning"):
                    st.markdown(scenario_planning)
        elif interpretation:
            st.subheader("💡 Forecast Interpretation")
            st.markdown(interpretation)
        
        st.markdown("---")
        
        # KPI Metrics
        values = forecast_data.get('values', [])
        if values:
            total_forecasted = sum(values)
            avg_forecasted = sum(values) / len(values)
            peak_value = forecast_data.get('peak_value', max(values))
            peak_index = forecast_data.get('peak_index', values.index(max(values)) if values else 0)
            min_value = forecast_data.get('min_value', min(values))
            model_used = forecast_data.get('model_used', 'Unknown Model')
            horizon = forecast_data.get('horizon', len(values))
            
            # Enhanced metrics display
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Total Forecasted", f"{total_forecasted:,.0f}")
            col2.metric("Average", f"{avg_forecasted:,.2f}")
            col3.metric("Peak Value", f"{peak_value:,.2f}", f"Period {peak_index + 1}")
            col4.metric("Minimum", f"{min_value:,.2f}")
            col5.metric("Horizon", f"{horizon} periods")
            
            # Model info
            st.caption(f"Model: {model_used}")
        
        st.markdown("---")
        
        # Forecast Chart with enhanced visualization
        st.subheader("📈 Forecast Visualization")
        forecast_chart = create_forecast_plotly_chart(forecast_data)
        if forecast_chart:
            st.plotly_chart(forecast_chart, use_container_width=True, key="forecast_dashboard_chart")
        else:
            st.info("No forecast chart available")
        
        st.markdown("---")
        
        # Add Data Table
        st.subheader("📋 Forecast Data Table")
        values = forecast_data.get('values', [])
        if values:
            # Handle confidence intervals - check different possible structures
            confidence_intervals = forecast_data.get('confidence_intervals', {})
            lower_bounds = []
            upper_bounds = []
            
            if isinstance(confidence_intervals, dict):
                lower_bounds = confidence_intervals.get('lower', [])
                upper_bounds = confidence_intervals.get('upper', [])
            elif isinstance(confidence_intervals, list):
                # If it's a list of tuples [(lower, upper), ...]
                if confidence_intervals and isinstance(confidence_intervals[0], (list, tuple)):
                    lower_bounds = [ci[0] for ci in confidence_intervals]
                    upper_bounds = [ci[1] for ci in confidence_intervals]
            
            # Ensure lists are the same length as values
            if len(lower_bounds) != len(values):
                lower_bounds = [0] * len(values)
            if len(upper_bounds) != len(values):
                upper_bounds = [0] * len(values)
            
            forecast_df = pd.DataFrame({
                'Period': range(1, len(values) + 1),
                'Forecast_Value': values,
                'Lower_Bound': lower_bounds,
                'Upper_Bound': upper_bounds
            })
            st.dataframe(forecast_df, use_container_width=True, key="forecast_dashboard_table")
        
        st.markdown("---")
        
        # Download Button
        if values:
            download_df = pd.DataFrame({
                'period': range(1, len(values) + 1),
                'prediction': values
            })
            
            csv = download_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Download Forecast CSV",
                data=csv,
                file_name="forecast_results.csv",
                mime="text/csv",
                use_container_width=True
            )
    else:
        st.info("Run a forecast in the 💬 Chat tab to see results here.")
        
        st.markdown("---")
        
        st.markdown("""
        **How to generate a forecast:**
        1. Upload your dataset in the sidebar
        2. Go to the Chat tab
        3. Ask: "Forecast next 30 days" or "Predict future values"
        4. Results will appear here!
        """)

# ============================================================================
# TAB 3: DATA EXPLORER
# ============================================================================

with tab_explorer:
    st.header("Data Explorer")
    
    if st.session_state.session_id:
        # Create 6 EDA sub-tabs
        eda_tabs = st.tabs([
            "📋 Overview", 
            "📊 Statistics", 
            "🔍 Missing Data", 
            "📈 Distributions",
            "🔗 Correlations",
            "⚠️ Validation"
        ])
        
        # ========================================================================
        # EDA TAB 1: OVERVIEW
        # ========================================================================
        with eda_tabs[0]:
            st.subheader("Dataset Overview")
            
            with st.spinner("Loading overview..."):
                result = api_request("GET", f"/api/v1/data/overview/{st.session_state.session_id}")
                
                if result and result.get("success"):
                    # Metrics
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Total Rows", f"{result['total_rows']:,}")
                    col2.metric("Total Columns", result['total_columns'])
                    col3.metric("Memory Usage", f"{result['memory_usage_mb']:.2f} MB")
                    col4.metric("Duplicates", f"{result['duplicates']:,}")
                    
                    st.markdown("---")
                    
                    # Column Information
                    st.subheader("Column Information")
                    col_info_df = pd.DataFrame(result['column_info'])
                    st.dataframe(col_info_df, use_container_width=True)
                    
                    st.markdown("---")
                    
                    # Data Preview
                    st.subheader("Raw Data Preview (First 100 rows)")
                    preview_df = pd.DataFrame(result['preview'])
                    st.dataframe(preview_df.head(100), use_container_width=True)
                else:
                    st.error("Failed to load overview data")
        
        # ========================================================================
        # EDA TAB 2: STATISTICS
        # ========================================================================
        with eda_tabs[1]:
            st.subheader("Descriptive Statistics")
            
            with st.spinner("Loading statistics..."):
                result = api_request("GET", f"/api/v1/data/statistics/{st.session_state.session_id}")
                
                if result and result.get("success"):
                    # Numerical Statistics
                    if result.get('numerical_statistics'):
                        st.markdown("**Numerical Columns**")
                        num_stats_df = pd.DataFrame(result['numerical_statistics'])
                        st.dataframe(num_stats_df, use_container_width=True)
                    
                    st.markdown("---")
                    
                    # Categorical Statistics
                    if result.get('categorical_statistics'):
                        st.markdown("**Categorical Columns - Value Counts**")
                        cat_cols = result.get('categorical_columns', [])
                        
                        if cat_cols:
                            selected_cat = st.selectbox("Select categorical column:", cat_cols)
                            
                            if selected_cat:
                                cat_data = result['categorical_statistics'].get(selected_cat, {})
                                
                                col1, col2 = st.columns(2)
                                
                                with col1:
                                    st.write(f"**Top 10 values in {selected_cat}:**")
                                    value_counts_df = pd.DataFrame({
                                        'Value': cat_data.get('top_10_values', []),
                                        'Count': cat_data.get('top_10_counts', [])
                                    })
                                    st.dataframe(value_counts_df, use_container_width=True)
                                
                                with col2:
                                    st.write(f"**Distribution of {selected_cat}:**")
                                    if cat_data.get('top_10_values') and cat_data.get('top_10_counts'):
                                        fig = px.bar(
                                            x=cat_data['top_10_values'],
                                            y=cat_data['top_10_counts'],
                                            labels={'x': selected_cat, 'y': 'Count'}
                                        )
                                        st.plotly_chart(fig, use_container_width=True, key=f"stats_categorical_bar_{selected_cat}")
                else:
                    st.error("Failed to load statistics")
        
        # ========================================================================
        # EDA TAB 3: MISSING DATA
        # ========================================================================
        with eda_tabs[2]:
            st.subheader("Missing Data Analysis")
            
            with st.spinner("Analyzing missing data..."):
                result = api_request("GET", f"/api/v1/data/missing/{st.session_state.session_id}")
                
                if result and result.get("success"):
                    if result.get('missing_data') and len(result['missing_data']) > 0:
                        missing_df = pd.DataFrame(result['missing_data'])
                        
                        col1, col2 = st.columns([1, 2])
                        
                        with col1:
                            st.dataframe(missing_df, use_container_width=True)
                        
                        with col2:
                            fig = px.bar(
                                missing_df,
                                x='column',
                                y='missing_percentage',
                                title='Missing Data Percentage by Column',
                                labels={'column': 'Column', 'missing_percentage': 'Missing %'}
                            )
                            st.plotly_chart(fig, use_container_width=True, key="missing_data_bar_chart")
                        
                        st.markdown("---")
                        
                        # Missing data heatmap
                        st.subheader("Missing Data Pattern (First 100 rows)")
                        if result.get('missing_matrix'):
                            missing_matrix_df = pd.DataFrame(result['missing_matrix'])
                            
                            fig = px.imshow(
                                missing_matrix_df.T,
                                labels=dict(x="Row", y="Column", color="Missing"),
                                aspect="auto",
                                color_continuous_scale=['lightgreen', 'red']
                            )
                            fig.update_layout(height=400)
                            st.plotly_chart(fig, use_container_width=True, key="missing_data_heatmap")
                    else:
                        st.success("✅ No missing data found in the dataset!")
                else:
                    st.error("Failed to load missing data analysis")
        
        # ========================================================================
        # EDA TAB 4: DISTRIBUTIONS
        # ========================================================================
        with eda_tabs[3]:
            st.subheader("Data Distributions")
            
            # Get numerical columns from session
            overview_result = api_request("GET", f"/api/v1/data/overview/{st.session_state.session_id}")
            
            if overview_result and overview_result.get("success"):
                # Extract numerical columns
                num_cols = [col['column'] for col in overview_result['column_info'] 
                           if 'int' in col['type'].lower() or 'float' in col['type'].lower()]
                
                if num_cols:
                    selected_num = st.selectbox("Select numerical column:", num_cols)
                    
                    if selected_num:
                        with st.spinner("Loading distribution..."):
                            result = api_request("GET", f"/api/v1/data/distributions/{st.session_state.session_id}",
                                               params={"column": selected_num})
                            
                            if result and result.get("success"):
                                col1, col2 = st.columns(2)
                                
                                with col1:
                                    st.write("**Histogram**")
                                    hist_data = result['histogram']
                                    
                                    fig = go.Figure(data=[go.Bar(
                                        x=hist_data['bin_edges'][:-1],
                                        y=hist_data['counts']
                                    )])
                                    fig.update_layout(
                                        title=f'Distribution of {selected_num}',
                                        xaxis_title=selected_num,
                                        yaxis_title='Frequency'
                                    )
                                    st.plotly_chart(fig, use_container_width=True, key=f"distribution_histogram_{selected_num}")
                                
                                with col2:
                                    st.write("**Box Plot**")
                                    box_data = result['boxplot']
                                    
                                    fig = go.Figure(data=[go.Box(
                                        q1=[box_data['q1']],
                                        median=[box_data['median']],
                                        q3=[box_data['q3']],
                                        lowerfence=[box_data['min']],
                                        upperfence=[box_data['max']],
                                        name=selected_num
                                    )])
                                    fig.update_layout(title=f'Box Plot of {selected_num}')
                                    st.plotly_chart(fig, use_container_width=True, key=f"distribution_boxplot_{selected_num}")
                                
                                # Show statistics
                                st.markdown("---")
                                st.subheader("Statistics")
                                stats = result['statistics']
                                col1, col2, col3 = st.columns(3)
                                col1.metric("Mean", f"{stats['mean']:.2f}")
                                col2.metric("Std Dev", f"{stats['std']:.2f}")
                                col3.metric("Count", f"{stats['count']:,}")
                            else:
                                st.error("Failed to load distribution data")
                else:
                    st.info("No numerical columns available for distribution analysis.")
            else:
                st.error("Failed to load column information")
        
        # ========================================================================
        # EDA TAB 5: CORRELATIONS
        # ========================================================================
        with eda_tabs[4]:
            st.subheader("Correlation Analysis")
            
            with st.spinner("Calculating correlations..."):
                result = api_request("GET", f"/api/v1/data/correlations/{st.session_state.session_id}")
                
                if result and result.get("success"):
                    corr_matrix = result['correlation_matrix']
                    columns = result['columns']
                    
                    # Create correlation dataframe
                    corr_df = pd.DataFrame(corr_matrix)
                    
                    # Correlation Heatmap
                    st.write("**Correlation Heatmap**")
                    fig = px.imshow(
                        corr_df,
                        text_auto='.2f',
                        aspect="auto",
                        color_continuous_scale='RdBu_r',
                        title='Correlation Matrix'
                    )
                    fig.update_layout(height=600)
                    st.plotly_chart(fig, use_container_width=True, key="correlation_matrix_heatmap")
                    
                    st.markdown("---")
                    
                    # Scatter plot for selected variables
                    st.write("**Scatter Plot Analysis**")
                    
                    if len(columns) >= 2:
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            x_var = st.selectbox("X-axis:", columns, key='scatter_x')
                        
                        with col2:
                            y_var = st.selectbox("Y-axis:", columns, index=min(1, len(columns)-1), key='scatter_y')
                        
                        if x_var and y_var and x_var != y_var:
                            # Show correlation coefficient
                            corr_value = corr_matrix[x_var][y_var]
                            st.metric("Correlation Coefficient", f"{corr_value:.3f}")
                            
                            st.info("💡 Use visualization feature in chat to create scatter plots with actual data points.")
                    else:
                        st.error("Failed to load correlation data. Need at least 2 numerical columns.")
        
        # ========================================================================
        # EDA TAB 6: VALIDATION
        # ========================================================================
        with eda_tabs[5]:
            st.subheader("Data Validation Status")
            
            with st.spinner("Validating data..."):
                result = api_request("GET", f"/api/v1/validation/status/{st.session_state.session_id}")
                
                if result and result.get("success"):
                    # Critical Issues
                    if result.get('critical_issues') and len(result['critical_issues']) > 0:
                        st.error("🔴 Critical Issues Detected")
                        for error in result['critical_issues']:
                            st.error(f"- {error}")
                    
                    # Warnings
                    if result.get('warnings') and len(result['warnings']) > 0:
                        st.warning("⚠️ Warnings")
                        for warning in result['warnings']:
                            st.warning(f"- {warning}")
                    
                    # Success message
                    if not result.get('critical_issues') and not result.get('warnings'):
                        st.success("✅ No validation issues found!")
                    
                    st.markdown("---")
                    
                    # Summary
                    if result.get('summary'):
                        st.subheader("Summary")
                        summary = result['summary']
                        
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Total Rows", f"{summary.get('total_rows', 0):,}")
                        col2.metric("Total Columns", summary.get('total_columns', 0))
                        col3.metric("Warnings", summary.get('warning_count', 0))
                        col4.metric("Critical Issues", summary.get('critical_count', 0))
                    
                    st.markdown("---")
                    
                    # Processed Data Preview
                    if result.get('is_valid') and result.get('processed_data_preview'):
                        st.subheader("✅ Processed Data Preview")
                        preview_df = pd.DataFrame(result['processed_data_preview'])
                        st.dataframe(preview_df.head(100), use_container_width=True)
                else:
                    st.error("Failed to load validation status")
    
    else:
        st.info("📁 Upload data in the sidebar to start exploring.")
        
        st.markdown("---")
        
        st.markdown("""
        **Data Explorer Features:**
        
        - 📋 **Overview**: Dataset summary, column information, data preview
        - 📊 **Statistics**: Numerical and categorical statistics
        - 🔍 **Missing Data**: Missing data analysis and visualization
        - 📈 **Distributions**: Histograms and box plots
        - 🔗 **Correlations**: Correlation matrix and relationships
        - ⚠️ **Validation**: Data quality checks and warnings
        """)

# Footer
st.markdown("---")
st.markdown("""

Frontend: Streamlit | Backend: FastAPI | Dual-LLM Architecture

""", unsafe_allow_html=True)