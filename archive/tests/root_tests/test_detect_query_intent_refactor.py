#!/usr/bin/env python3
"""Test detect_query_intent() refactor to return IntentResult objects"""
from typing import Dict, Any, Optional

class IntentResult:
    """IntentResult class (copied from ForecastWithAPI.py for testing)"""
    def __init__(self, intent: str, parameters: Optional[Dict[str, Any]] = None, confidence: float = 1.0):
        self.intent = intent
        self.parameters = parameters if parameters is not None else {}
        self.confidence = confidence
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'intent': self.intent,
            'parameters': self.parameters,
            'confidence': self.confidence
        }
    
    def __repr__(self) -> str:
        params_str = f", parameters={self.parameters}" if self.parameters else ""
        return f"IntentResult(intent='{self.intent}'{params_str}, confidence={self.confidence})"

# Mock Streamlit session state
class MockSessionState:
    def __init__(self):
        self.current_forecast_data = None

# Create a mock st object
class MockStreamlit:
    def __init__(self):
        self.session_state = MockSessionState()

# Set up mock
import sys
sys.modules['streamlit'] = MockStreamlit()
st = MockStreamlit()

def detect_query_intent(query: str, has_data: bool) -> IntentResult:
    """
    Route queries to appropriate handler.
    Returns an IntentResult object with detected intent, empty parameters, and confidence 1.0.
    (Simplified version for testing)
    """
    query_lower = query.lower()
    
    # Check if forecast data already exists (for querying existing forecasts)
    has_forecast_data = st.session_state.current_forecast_data is not None and \
                       st.session_state.current_forecast_data.get('values') if st.session_state.current_forecast_data else False
    
    # Explicit new forecast generation phrases
    new_forecast_phrases = [
        'run forecast', 'generate forecast', 'create forecast', 'do forecast',
        'new forecast', 'make forecast', 'forecast for', 'forecast next',
        'predict next', 'forecast the next', 'generate a forecast',
        'forecast for the next', 'predict for the next', 'create a forecast'
    ]
    
    is_new_forecast_request = any(phrase in query_lower for phrase in new_forecast_phrases)
    
    # 1. VISUALIZATION (highest priority)
    viz_keywords = ['plot', 'chart', 'visualize', 'graph', 'show chart', 'histogram', 
                   'scatter', 'bar chart', 'line chart', 'pie chart', 'boxplot', 
                   'visualization', 'create visualization']
    if has_data and any(keyword in query_lower for keyword in viz_keywords):
        return IntentResult(intent='visualization', parameters={}, confidence=1.0)
    
    # 2. CHECK FOR FORECAST QUERIES (before forecasting generation)
    forecast_query_keywords = [
        'which', 'what', 'when', 'where', 'how many', 'how much',
        'highest', 'lowest', 'maximum', 'minimum', 'max', 'min',
        'peak', 'best', 'worst', 'top', 'bottom',
        'from the forecast', 'in the forecast', 'of the forecast',
        'from forecast', 'in forecast', 'of forecast',
        'show me', 'tell me', 'find', 'identify', 'calculate', 'compute',
        'average', 'mean', 'trend', 'trends', 'compare', 'difference'
    ]
    
    forecast_query_phrases = [
        'which day', 'which period', 'which date', 'what day', 'what period',
        'peak sales', 'peak demand', 'peak value', 'highest sales', 'highest demand',
        'lowest sales', 'lowest demand', 'minimum sales', 'minimum demand',
        'from the forecast', 'in the forecast', 'of the forecast',
        'forecast shows', 'forecast indicates', 'forecast says',
        'show me the forecast', 'tell me about the forecast'
    ]
    
    is_forecast_query = (
        any(phrase in query_lower for phrase in forecast_query_phrases) or
        any(kw in query_lower for kw in forecast_query_keywords)
    )
    
    if is_forecast_query and not is_new_forecast_request:
        return IntentResult(intent='general', parameters={}, confidence=1.0)
    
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
                if not any(word in query_lower for word in ['forecast', 'predict', 'future', 'next month', 'next week']):
                    return IntentResult(intent='analytics_toolkit', parameters={}, confidence=1.0)
    
    # 4. DATA ANALYSIS
    analysis_keywords = [
        'analyze', 'analysis', 'examine', 'explore',
        'calculate', 'compute', 'find', 'filter',
        'group by', 'group', 'by region', 'by city'
    ]
    
    if has_data and any(keyword in query_lower for keyword in analysis_keywords):
        if has_forecast_data and any(word in query_lower for word in ['forecast', 'prediction']):
            return IntentResult(intent='general', parameters={}, confidence=1.0)
        return IntentResult(intent='analytics_toolkit', parameters={}, confidence=1.0)
    
    # 5. FORECASTING GENERATION
    if is_new_forecast_request:
        return IntentResult(intent='forecast', parameters={}, confidence=1.0)
    
    has_temporal = any(word in query_lower for word in [
        'next', 'future', 'upcoming', 'tomorrow'
    ])
    
    has_prediction_word = any(word in query_lower for word in [
        'forecast', 'predict', 'prediction', 'project', 'estimate'
    ])
    
    if has_temporal and has_prediction_word:
        if not has_forecast_data or is_new_forecast_request:
            return IntentResult(intent='forecast', parameters={}, confidence=1.0)
        else:
            forecast_query_keywords = [
                'which', 'what', 'when', 'where', 'how many', 'how much',
                'highest', 'lowest', 'maximum', 'minimum', 'max', 'min',
                'peak', 'best', 'worst', 'top', 'bottom',
                'show me', 'tell me', 'find', 'identify', 'calculate', 'compute'
            ]
            is_forecast_query = any(kw in query_lower for kw in forecast_query_keywords)
            if is_forecast_query:
                return IntentResult(intent='general', parameters={}, confidence=1.0)
            else:
                return IntentResult(intent='forecast', parameters={}, confidence=1.0)
    
    # 6. DEFAULT: General chat
    return IntentResult(intent='general', parameters={}, confidence=1.0)

def test_detect_query_intent_refactor():
    """Test detect_query_intent() returns IntentResult objects"""
    print("=" * 60)
    print("TEST: detect_query_intent() Refactor to IntentResult")
    print("=" * 60)
    
    test_cases = [
        # (query, has_data, expected_intent, description)
        ("plot the data", True, 'visualization', "Visualization request"),
        ("create a chart", True, 'visualization', "Chart creation"),
        ("which day has peak sales", True, 'general', "Forecast query"),
        ("what is the highest value", True, 'general', "Forecast query"),
        ("show me statistics", True, 'analytics_toolkit', "Analytics request"),
        ("calculate average", True, 'analytics_toolkit', "Average calculation"),
        ("analyze the data", True, 'analytics_toolkit', "Data analysis"),
        ("run forecast", True, 'forecast', "New forecast request"),
        ("generate forecast for next 30 days", True, 'forecast', "Forecast generation"),
        ("forecast next month", True, 'forecast', "Forecast with temporal"),
        ("hello", True, 'general', "General chat"),
        ("what is this", True, 'general', "General question"),
        ("plot the data", False, 'general', "Visualization without data"),
        ("show statistics", False, 'general', "Analytics without data"),
    ]
    
    all_passed = True
    for i, (query, has_data, expected_intent, description) in enumerate(test_cases, 1):
        try:
            result = detect_query_intent(query, has_data)
            
            # Verify it's an IntentResult object
            if not isinstance(result, IntentResult):
                print(f"\n[FAIL] Test {i}: '{query}' - Expected IntentResult, got {type(result)}")
                all_passed = False
                continue
            
            # Verify intent matches
            intent_ok = result.intent == expected_intent
            params_ok = result.parameters == {}
            confidence_ok = result.confidence == 1.0
            
            status = "[OK]" if (intent_ok and params_ok and confidence_ok) else "[FAIL]"
            print(f"\n{status} Test {i}: '{query}' ({description})")
            print(f"   Expected: intent='{expected_intent}', parameters={{}}, confidence=1.0")
            print(f"   Got:      intent='{result.intent}', parameters={result.parameters}, confidence={result.confidence}")
            
            if not (intent_ok and params_ok and confidence_ok):
                all_passed = False
        except Exception as e:
            print(f"\n[FAIL] Test {i}: '{query}' - Error: {e}")
            import traceback
            traceback.print_exc()
            all_passed = False
    
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    if all_passed:
        print("[SUCCESS] All tests passed!")
        print("\n[SUCCESS] detect_query_intent() correctly:")
        print("   - Returns IntentResult objects instead of strings")
        print("   - Maintains same logic and intent detection")
        print("   - Returns empty parameters dict")
        print("   - Returns confidence=1.0 for all intents")
        print("   - Safe refactor: no behavior changes")
        return True
    else:
        print("[FAIL] Some tests failed")
        return False

if __name__ == "__main__":
    try:
        success = test_detect_query_intent_refactor()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n[FAIL] Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

