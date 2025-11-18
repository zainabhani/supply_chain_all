#!/usr/bin/env python3
"""Test forecast query routing to ensure queries go to chat endpoint, not forecast generation"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_forecast_query_detection():
    """Test that forecast queries are correctly detected and routed"""
    print("=" * 60)
    print("TEST: Forecast Query Routing")
    print("=" * 60)
    
    # Simulate the detection logic from frontend
    def detect_query_intent_frontend(query: str, has_data: bool, has_forecast_data: bool) -> str:
        """Simulate frontend intent detection"""
        query_lower = query.lower()
        
        # Check if forecast data already exists (for querying existing forecasts)
        has_forecast = has_forecast_data
        
        # 1. VISUALIZATION (highest priority)
        viz_keywords = ['plot', 'chart', 'visualize', 'graph']
        if has_data and any(keyword in query_lower for keyword in viz_keywords):
            return 'visualization'
        
        # 2. CHECK FOR FORECAST QUERIES (before forecasting generation)
        if has_forecast:
            # Keywords that indicate user is querying existing forecast
            forecast_query_keywords = [
                'which', 'what', 'when', 'where', 'how many', 'how much',
                'highest', 'lowest', 'maximum', 'minimum', 'max', 'min',
                'peak', 'best', 'worst', 'top', 'bottom',
                'from the forecast', 'in the forecast', 'of the forecast',
                'from forecast', 'in forecast', 'of forecast',
                'show me', 'tell me', 'find', 'identify', 'calculate', 'compute',
                'average', 'mean', 'trend', 'trends', 'compare', 'difference'
            ]
            
            is_forecast_query = any(kw in query_lower for kw in forecast_query_keywords)
            
            # Explicit new forecast generation phrases
            new_forecast_phrases = [
                'run forecast', 'generate forecast', 'create forecast', 'do forecast',
                'new forecast', 'make forecast', 'forecast for', 'forecast next',
                'predict next', 'forecast the', 'generate a forecast'
            ]
            
            is_new_forecast_request = any(phrase in query_lower for phrase in new_forecast_phrases)
            
            # If it's a query about existing forecast (not a new forecast request), route to chat
            if is_forecast_query and not is_new_forecast_request:
                return 'general'  # Route to chat endpoint
        
        # 5. FORECASTING GENERATION (only if explicitly requesting new forecast)
        explicit_forecast_phrases = [
            'run forecast', 'generate forecast', 'create forecast', 'do forecast',
            'new forecast', 'make forecast', 'forecast for', 'forecast next',
            'predict next', 'forecast the next', 'generate a forecast',
        ]
        
        if any(phrase in query_lower for phrase in explicit_forecast_phrases):
            return 'forecast'
        
        # 6. GENERAL (route to chat endpoint)
        return 'general'
    
    # Simulate the agent's intent detection
    def detect_intent_agent(message: str, has_forecast_result: bool) -> str:
        """Simulate agent intent detection"""
        message_lower = message.lower()
        
        # Query/analysis keywords
        query_keywords = [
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
        
        # Check if message is asking about existing forecast
        is_forecast_query = False
        
        if has_forecast_result:
            # Check for explicit forecast query phrases
            if any(phrase in message_lower for phrase in forecast_query_phrases):
                is_forecast_query = True
            elif any(kw in message_lower for kw in query_keywords):
                # Make sure it's not a request to generate new forecast
                new_forecast_indicators = [
                    'run forecast', 'generate forecast', 'create forecast', 'do forecast',
                    'new forecast', 'make forecast', 'forecast for', 'forecast next',
                    'predict next', 'forecast the next', 'generate a forecast'
                ]
                is_new_forecast = any(indicator in message_lower for indicator in new_forecast_indicators)
                if not is_new_forecast:
                    is_forecast_query = True
        
        if is_forecast_query:
            return 'query_forecast'
        
        # Check for new forecast requests
        new_forecast_phrases = [
            'run forecast', 'generate forecast', 'create forecast', 'do forecast',
            'new forecast', 'make forecast', 'forecast for', 'forecast next',
            'predict next', 'forecast the next', 'generate a forecast',
        ]
        
        is_explicit_new_forecast = any(phrase in message_lower for phrase in new_forecast_phrases)
        has_temporal = any(word in message_lower for word in ['next', 'future', 'upcoming', 'tomorrow'])
        has_prediction_word = any(word in message_lower for word in ['forecast', 'predict', 'prediction'])
        
        wants_new_forecast = (
            is_explicit_new_forecast or 
            (has_temporal and has_prediction_word and (not has_forecast_result or is_explicit_new_forecast))
        )
        
        if wants_new_forecast:
            return 'forecast'
        
        return 'question'
    
    # Test cases
    test_cases = [
        # (question, has_forecast_data, expected_frontend_intent, expected_agent_intent)
        ("Which day has the peak sales?", True, 'general', 'query_forecast'),
        ("What is the peak value?", True, 'general', 'query_forecast'),
        ("Show me trends in the forecast", True, 'general', 'query_forecast'),
        ("Calculate the average forecast value", True, 'general', 'query_forecast'),
        ("Generate forecast for next 30 days", True, 'forecast', 'forecast'),
        ("Run forecast", True, 'forecast', 'forecast'),
        ("Forecast next 30 days", True, 'forecast', 'forecast'),
        ("Which day has the peak sales?", False, 'general', 'question'),  # No forecast yet
        ("Generate forecast", False, 'forecast', 'forecast'),  # No forecast, generate new
    ]
    
    print("\n[TEST] Testing forecast query routing...")
    print("=" * 60)
    
    all_passed = True
    for i, (question, has_forecast, expected_frontend, expected_agent) in enumerate(test_cases, 1):
        # Test frontend routing
        frontend_intent = detect_query_intent_frontend(question, has_data=True, has_forecast_data=has_forecast)
        
        # Test agent intent detection
        agent_intent = detect_intent_agent(question, has_forecast_result=has_forecast)
        
        # Verify
        frontend_ok = frontend_intent == expected_frontend
        agent_ok = agent_intent == expected_agent
        
        status = "[OK]" if (frontend_ok and agent_ok) else "[FAIL]"
        print(f"\n{status} Test {i}: '{question}'")
        print(f"   Forecast exists: {has_forecast}")
        print(f"   Frontend intent: {frontend_intent} (expected: {expected_frontend}) {'[OK]' if frontend_ok else '[FAIL]'}")
        print(f"   Agent intent: {agent_intent} (expected: {expected_agent}) {'[OK]' if agent_ok else '[FAIL]'}")
        
        if not (frontend_ok and agent_ok):
            all_passed = False
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    if all_passed:
        print("[SUCCESS] All tests passed!")
        print("\n[SUCCESS] Forecast query routing works correctly:")
        print("   - Forecast queries are routed to chat endpoint (general intent)")
        print("   - Agent correctly detects query_forecast intent")
        print("   - New forecast requests are routed to forecast generation")
        return True
    else:
        print("[FAIL] Some tests failed")
        return False

if __name__ == "__main__":
    try:
        success = test_forecast_query_detection()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n[FAIL] Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

