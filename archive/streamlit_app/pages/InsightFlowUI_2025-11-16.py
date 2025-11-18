import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
import time

# Page configuration
st.set_page_config(
    page_title="AI Analytics Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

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
        border-radius: 0px !important; /* No rounded corners */
    }
    
    .sidebar .sidebar-content {
        background-color: #2A3C59;
        color: white;
    }
    
    /* New Chat button - EXACT specifications */
    .new-chat-btn {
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
    
    /* User message bubble */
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
    .factors-table {
        width: 100%;
        border-collapse: collapse;
        margin: 1rem 0;
    }

    /* Key Factors Table Styling - Exact Specifications */

    /* Outer container for margin above/below the entire table */
    .key-factors-container {
        /* Use '24px' (1.5rem) margin above the title, and '16px' (1rem) margin below the rows */
        margin: 24px 0 16px 0;
    }

    /* The title "Key Factors" */
    .key-factors-title {
        font-size: 18px;
        color: white;
        font-weight: 600; /* Semi-bold */
        margin-bottom: 24px; /* Generous space below the title before the first row starts */
    }

    /* Individual Row (Factor Name + Value) - Designed for DIV-based structure */
    .factor-row {
        display: grid;
        /* 1fr 1fr gives equal space, supporting the implied column separation */
        grid-template-columns: 1fr 1fr; 
        align-items: center;
        /* Use margin for the main vertical separation between rows */
        margin: 10px 0; 
    }

    /* The Factor Name (Left Column) */
    .factor-name {
        color: white; /* Maximum contrast for the factor title */
        font-size: 16px;
        font-weight: 500; /* Medium weight */
        text-align: left;
    }

    /* The Factor Value (Right Column) */
    .factor-value {
        /* Use a softer color to differentiate the data/result from the factor name */
        color: #BBBBBB; 
        font-size: 16px;
        font-weight: 400; /* Regular weight */
        text-align: right; /* Right-align the values for cleaner visual grouping */
    }

    /* --- Native Table (<table>) Styling for Streamlit Compatibility --- */

            
    /* Ensure the table is responsive and uses the full width of its container */
    .key-factors-table {
        width: 100%;
        border-collapse: collapse; /* Essential for clean table edges */
        margin-top: 15px; /* Space below the H4 heading */
    }

    /* Table Header Row Styling (Slightly Darker Accent) */
    .key-factors-table thead tr {
        background-color: #2A3B4D; /* Darker than the card background for contrast */
        color: white;
        font-weight: 600;
    }

    /* 1. Reduce Spacing (Padding) */
    /* Header Cells (th) */
    .key-factors-table th {
        padding: 8px 15px; /* Reduced vertical padding from 10px to 8px */
        border: none;
    }

    /* 2. Alignment Fix: Center 2nd and 3rd Header Cells */
    .key-factors-table th:nth-child(2),
    .key-factors-table th:nth-child(3) {
        text-align: center;
    }

    /* Data Rows (tr) */
    .key-factors-table tbody tr {
        background-color: #1e293b; /* Match the forecast card body color */
        transition: background-color 0.2s;
    }

    /* Optional: Highlight row on hover for interactivity */
    .key-factors-table tbody tr:hover {
        background-color: #2A3B4D; 
    }

    /* Data Cells (td) */
    .key-factors-table td {
        padding: 8px 15px; /* Reduced vertical padding from 10px to 8px */
        border: none; 
        color: #E0E7FF; 
        font-size: 16px;
        /* Default is left-align for the first column (Factor Name) */
        text-align: left;
    }

    /* 2. Alignment Fix: Center 2nd and 3rd Data Cells */
    .key-factors-table td:nth-child(2),
    .key-factors-table td:nth-child(3) {
        text-align: center;
    }
    
    /* Action buttons */
    .action-btn {
        background-color: #5580FF !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 20px !important;
        margin: 0.5rem 0.5rem 0.5rem 0 !important;
        font-weight: 500 !important;
    }
    
    /* Input field */
    .stTextInput>div>div>input {
        background-color: rgba(216, 229, 240, 0.8) !important;
        border: 1px solid rgba(255, 255, 255, 0.3) !important;
        border-radius: 12px !important;
        padding: 12px 16px !important;
        color: #2A3C59 !important;
    }
    
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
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
    
    /* Table styling */
    .dataframe {
        background-color: transparent !important;
        color: white !important;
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

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "user", "content": "Predict sales for next quarter"},
        {"role": "assistant", "content": "dashboard"}
    ]

if "current_page" not in st.session_state:
    st.session_state.current_page = "Dashboard"

# Sidebar with navigation
with st.sidebar:
    # Primary Action Button - New Chat
    if st.button("New Chat", key="new_chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    # Navigation Links Section
    st.markdown("""
    <div class="nav-section">
        <div class="nav-link" onclick="handleNavClick('Dashboard')">
            <span class="nav-icon">📊</span> Dashboard
        </div>
        <div class="nav-link" onclick="handleNavClick('Forecasts')">
            <span class="nav-icon">📈</span> Forecasts
        </div>
        <div class="nav-link" onclick="handleNavClick('Data')">
            <span class="nav-icon">📋</span> Data
        </div>
        <div class="nav-link" onclick="handleNavClick('Settings')">
            <span class="nav-icon">⚙️</span> Settings
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # User Profile Area at bottom
    st.markdown("""
    <div class="user-profile">
        <div class="user-icon">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M12 12C14.21 12 16 10.21 16 8C16 5.79 14.21 4 12 4C9.79 4 8 5.79 8 8C8 10.21 9.79 12 12 12ZM12 14C9.33 14 4 15.34 4 18V20H20V18C20 15.34 14.67 14 12 14Z" fill="white"/>
            </svg>
        </div>
    </div>
    """, unsafe_allow_html=True)

# JavaScript for navigation handling
st.markdown("""
<script>
function handleNavClick(page) {
    // This would typically make an API call to update the page
    console.log("Navigating to: " + page);
    // For Streamlit, we'd use Streamlit's set_page_config or session state
}
</script>
""", unsafe_allow_html=True)


# Main content area
st.markdown("""
<div class='main-card'>
""", unsafe_allow_html=True)

# Display chat messages - FIXED: No extra bubble
for i, message in enumerate(st.session_state.messages):
    if message["role"] == "user":
        st.markdown(f"""
        <div class='user-message'>
            {message["content"]}
        </div>
        """, unsafe_allow_html=True)
    elif message["role"] == "assistant" and message["content"] == "dashboard":
        # Chatbot response with dashboard
        st.markdown("""
        <div class='chatbot-card'>
            <div class='chatbot-title'>Q4 2025 Sales Forecast</div>
            <div class='chatbot-body'>
                Based on current trends and historical data analysis, here's your comprehensive sales forecast for the next quarter.
            </div>
        """, unsafe_allow_html=True)
        
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("""
            <div class='metric-card'>
                <div class='metric-value'>400</div>
                <div class='metric-label'>Current Sales</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class='metric-card'>
                <div class='metric-value'>20%</div>
                <div class='metric-label'>Growth Rate</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown("""
            <div class='metric-card'>
                <div class='metric-value'>0</div>
                <div class='metric-label'>Issues</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown("""
            <div class='metric-card'>
                <div class='metric-value'>Q4 2025</div>
                <div class='metric-label'>Next Quarter</div>
            </div>
            """, unsafe_allow_html=True)
        # -----------------------------------------
        # chart update begain
        # ----------------------------------------


        # Chart with proper spacing
        # Chart with exact specifications
        st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
        fig = go.Figure()

        # Add the main line with vibrant electric blue
        fig.add_trace(go.Scatter(
            x=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
            y=[300, 320, 350, 380, 400, 420, 450, 480, 500, 520, 550, 580],
            mode='lines',
            line=dict(color='#60A5FA', width=4),  # Vibrant Electric Blue
            name='Sales Trend'
        ))

        # Add area fill with soft blue gradient
        fig.add_trace(go.Scatter(
            x=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
            y=[300, 320, 350, 380, 400, 420, 450, 480, 500, 520, 550, 580],
            fill='tozeroy',
            fillcolor='rgba(96, 165, 250, 0.3)',  # Soft Blue Gradient 30% opacity
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ))

        # Update layout with exact specifications
        fig.update_layout(
            plot_bgcolor='#2A3C59',  # Deep Dark Blue-Gray
            paper_bgcolor='#2A3C59',  # Deep Dark Blue-Gray
            font=dict(color='white', size=14),  # White text, 14px font size
            height=400,
            margin=dict(l=60, r=40, t=40, b=60),
            showlegend=False,
            xaxis=dict(
                title='Months',
                title_font=dict(size=14, color='white'),
                tickfont=dict(size=14, color='white'),
                gridcolor='rgba(224, 224, 224, 0.2)',  # Very Light Gray at low opacity
                linecolor='rgba(224, 224, 224, 0.3)',
                zerolinecolor='rgba(224, 224, 224, 0.2)'
            ),
            yaxis=dict(
                title='Sales (in thousands)',
                title_font=dict(size=14, color='white'),
                tickfont=dict(size=14, color='white'),
                gridcolor='rgba(224, 224, 224, 0.2)',  # Very Light Gray at low opacity
                linecolor='rgba(224, 224, 224, 0.3)',
                zerolinecolor='rgba(224, 224, 224, 0.2)'
            )
        )

        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Key Factors Table: Using a single markdown block with proper formatting
        # Key Factors Table with buttons in the same container
        factors_data = [
            {'factor': 'Peak Prediction', 'value': '$580K (December)'},
            {'factor': 'Seasonal Impact', 'value': 'High - Q4 Holiday Season'},
            {'factor': 'Input Data Validity', 'value': '98% Confidence Level'},
            {'factor': 'Revenue Correlation', 'value': '0.92 Correlation Coefficient'},
            {'factor': 'Market Trends', 'value': '15% YoY Growth'},
            {'factor': 'Customer Sentiment', 'value': '85% Positive Feedback'}
        ]

        # Generate the factor rows as HTML/CSS grid items
        factor_rows_html = ""
        for i, item in enumerate(factors_data):
            border_style = "border-bottom: 1px solid rgba(255, 255, 255, 0.1);" if i < len(factors_data) - 1 else ""
            
            factor_rows_html += f"""<div style="display: grid; grid-template-columns: 1fr 1fr; align-items: center; padding: 4px 0; margin: 0; {border_style}"><div style="color: white; font-size: 16px; font-weight: 500; text-align: left; line-height: 1.2;">{item['factor']}</div><div style="color: #BBBBBB; font-size: 16px; font-weight: 400; text-align: right; line-height: 1.2;">{item['value']}</div></div>"""

        # Buttons HTML
        buttons_html = """
        <div style='display: flex; gap: 0; margin-top: 1.5rem; justify-content: flex-start;'>
            <div style='margin-right: 0.5rem;'>
                <button style='
                    background-color: #5580FF;
                    color: white;
                    border: none;
                    border-radius: 8px;
                    padding: 10px 30px;  <!-- Increased from 10px 20px to 14px 28px -->
                    font-weight: 500;
                    font-size: 18px;     <!-- Increased font size -->
                    cursor: pointer;
                    transition: all 0.2s;
                    white-space: nowrap;
                    min-width: 200px;    <!-- Added minimum width for consistency -->
                ' onmouseover="this.style.backgroundColor='#4A70D0'" 
                onmouseout="this.style.backgroundColor='#5580FF'">
                    View Details
                </button>
            </div>
            <div>
                <button style='
                    background-color: #5580FF;
                    color: white;
                    border: none;
                    border-radius: 8px;
                    padding: 10px 30px;  <!-- Increased from 10px 20px to 14px 28px -->
                    font-weight: 500;
                    font-size: 16px;     <!-- Increased font size -->
                    cursor: pointer;
                    transition: all 0.2s;
                    white-space: nowrap;
                    min-width: 200px;    <!-- Slightly wider for "Download Data" -->
                ' onmouseover="this.style.backgroundColor='#4A70D0'" 
                onmouseout="this.style.backgroundColor='#5580FF'">
                    Download Data
                </button>
            </div>
        </div>
        """


        # Single markdown block with table AND buttons in the same container
        st.markdown(f"""
        <div style="background-color: #395175; padding: 1.5rem; border-radius: 8px; margin: 1.5rem 0;">
            <div style="font-size: 18px; color: white; font-weight: 600; margin-bottom: 1rem;">Key Factors Influencing Q4 Sales</div>
            {factor_rows_html}
            {buttons_html}
        </div>
        """, unsafe_allow_html=True)

        # -----------------------------------------
        # NEW: Display forecast data table
        # -----------------------------------------
        # Horizontal separator
        # st.markdown("<hr style='border-top: 1px solid rgba(255, 255, 255, 0.2); margin: 2rem 0;'/>", unsafe_allow_html=True)
        # st.markdown("<h4 style='color: white; font-weight: 600; margin-bottom: 1rem;'>📋 Forecast Data Table</h4>", unsafe_allow_html=True)

        # # Placeholder data for demonstration (simulating the result from an API)
        # periods = ['Oct 2025', 'Nov 2025', 'Dec 2025', 'Jan 2026']
        # values = [520.50, 550.75, 580.90, 610.20] # Forecasted Sales (in thousands)
        # lower_bounds = [510.10, 535.05, 560.85, 580.15] # Lower 95% CI
        # upper_bounds = [530.90, 565.45, 600.95, 640.25] # Upper 95% CI

        # forecast_df = pd.DataFrame({
        #     'Period': periods,
        #     'Forecasted Sales (K)': values,
        #     'Lower 95% CI': lower_bounds,
        #     'Upper 95% CI': upper_bounds
        # })

        # # Formatting columns for better display (currency)
        # formatted_df = forecast_df.copy()
        # formatted_df['Forecasted Sales (K)'] = formatted_df['Forecasted Sales (K)'].apply(lambda x: f"${x:.2f}")
        # formatted_df['Lower 95% CI'] = formatted_df['Lower 95% CI'].apply(lambda x: f"${x:.2f}")
        # formatted_df['Upper 95% CI'] = formatted_df['Upper 95% CI'].apply(lambda x: f"${x:.2f}")

        # # Display the formatted DataFrame using the unique key based on the message index
        # st.dataframe(formatted_df, use_container_width=True, key=f"forecast_table_chat_{i}")

        # -----------------------------------------
        # END: Display forecast data table
        # -----------------------------------------
        # Action buttons
        # Action buttons with proper styling and alignment

        st.markdown("</div>", unsafe_allow_html=True)
    
    # Add clear after each message pair
    st.markdown('<div class="chat-clear"></div>', unsafe_allow_html=True)


st.markdown("</div>", unsafe_allow_html=True)

# 3. Follow-up Input Box with exact specifications
st.markdown("""
<div style='margin-top: 24px;'>
    <div class='input-container'>
""", unsafe_allow_html=True)

col1, col2 = st.columns([6, 1])
with col1:
    user_input = st.text_input(
        "Ask a follow-up question...",
        key="user_input",
        label_visibility="collapsed",
        placeholder="Ask a follow-up question..."
    )
with col2:
    if st.button("➤", key="send_btn", use_container_width=True):
        if user_input:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": user_input})
            
            # Simulate AI response
            with st.spinner("Analyzing..."):
                time.sleep(1)
                st.session_state.messages.append({"role": "assistant", "content": "dashboard"})
            
            st.rerun()

st.markdown("""
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------
# the end of the fixed chat
# --------------------------------
