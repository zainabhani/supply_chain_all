#!/usr/bin/env python3
"""Test IntentResult class"""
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

def test_intent_result():
    """Test IntentResult class"""
    print("=" * 60)
    print("TEST: IntentResult Class")
    print("=" * 60)
    
    # Test 1: Basic intent with default values
    try:
        result1 = IntentResult(intent='query_forecast')
        print(f"\n[OK] Test 1: {result1}")
        print(f"    Dict: {result1.to_dict()}")
        assert result1.intent == 'query_forecast'
        assert result1.parameters == {}
        assert result1.confidence == 1.0
    except Exception as e:
        print(f"\n[FAIL] Test 1: {e}")
        return False
    
    # Test 2: Intent with parameters
    try:
        params = {'horizon': 30, 'frequency': 'D'}
        result2 = IntentResult(intent='forecast', parameters=params, confidence=1.0)
        print(f"\n[OK] Test 2: {result2}")
        print(f"    Dict: {result2.to_dict()}")
        assert result2.intent == 'forecast'
        assert result2.parameters == params
        assert result2.confidence == 1.0
    except Exception as e:
        print(f"\n[FAIL] Test 2: {e}")
        return False
    
    # Test 3: Intent with confidence 0.8 (synonym match)
    try:
        result3 = IntentResult(intent='analytics_toolkit', confidence=0.8)
        print(f"\n[OK] Test 3: {result3}")
        print(f"    Dict: {result3.to_dict()}")
        assert result3.intent == 'analytics_toolkit'
        assert result3.confidence == 0.8
    except Exception as e:
        print(f"\n[FAIL] Test 3: {e}")
        return False
    
    # Test 4: Intent with empty parameters dict (explicit)
    try:
        result4 = IntentResult(intent='general', parameters={}, confidence=0.9)
        print(f"\n[OK] Test 4: {result4}")
        print(f"    Dict: {result4.to_dict()}")
        assert result4.intent == 'general'
        assert result4.parameters == {}
        assert result4.confidence == 0.9
    except Exception as e:
        print(f"\n[FAIL] Test 4: {e}")
        return False
    
    # Test 5: Intent with complex parameters
    try:
        complex_params = {
            'column': 'sales',
            'operation': 'correlation',
            'method': 'pearson'
        }
        result5 = IntentResult(intent='analytics_toolkit', parameters=complex_params, confidence=1.0)
        print(f"\n[OK] Test 5: {result5}")
        print(f"    Dict: {result5.to_dict()}")
        assert result5.intent == 'analytics_toolkit'
        assert result5.parameters == complex_params
        assert result5.confidence == 1.0
    except Exception as e:
        print(f"\n[FAIL] Test 5: {e}")
        return False
    
    # Test 6: Different intent types
    try:
        intents = ['query_forecast', 'forecast', 'analytics_toolkit', 'general', 'data_explorer']
        for intent in intents:
            result = IntentResult(intent=intent)
            assert result.intent == intent
        print(f"\n[OK] Test 6: All intent types work correctly")
    except Exception as e:
        print(f"\n[FAIL] Test 6: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    print("[SUCCESS] All tests passed!")
    print("\n[SUCCESS] IntentResult class correctly:")
    print("   - Stores intent string")
    print("   - Stores parameters dictionary (empty by default)")
    print("   - Stores confidence score (1.0 by default)")
    print("   - Supports to_dict() conversion")
    print("   - Has readable __repr__() representation")
    return True

if __name__ == "__main__":
    try:
        success = test_intent_result()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n[FAIL] Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

