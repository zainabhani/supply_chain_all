#!/usr/bin/env python3
"""Test extract_horizon_from_message() with frequency awareness"""
from typing import Dict, Any, Optional

class ForecastRequest:
    """ForecastRequest class (copied from ForecastWithAPI.py for testing)"""
    def __init__(self, horizon_periods: int, frequency: str = 'D', model_preference: Optional[str] = None):
        if frequency not in ['D', 'W', 'M']:
            raise ValueError(f"Invalid frequency: {frequency}. Must be 'D' (daily), 'W' (weekly), or 'M' (monthly)")
        if model_preference is not None and model_preference not in ['fastest', 'robust']:
            raise ValueError(f"Invalid model_preference: {model_preference}. Must be 'fastest', 'robust', or None")
        self.horizon_periods = horizon_periods
        self.frequency = frequency
        self.model_preference = model_preference
    
    def to_dict(self) -> Dict[str, Any]:
        result = {'horizon_periods': self.horizon_periods, 'frequency': self.frequency}
        if self.model_preference:
            result['model_preference'] = self.model_preference
        return result
    
    def __repr__(self) -> str:
        model_pref_str = f", model_preference='{self.model_preference}'" if self.model_preference else ""
        return f"ForecastRequest(horizon_periods={self.horizon_periods}, frequency='{self.frequency}'{model_pref_str})"

def extract_horizon_from_message(message: str) -> ForecastRequest:
    """Extract forecast horizon from user message with frequency awareness."""
    import re
    message_lower = message.lower()
    numbers = re.findall(r'\d+', message_lower)
    
    # Check for monthly frequency
    if 'month' in message_lower or 'monthly' in message_lower:
        periods = int(numbers[0]) if numbers else 1
        return ForecastRequest(horizon_periods=periods, frequency='M')
    
    # Check for weekly frequency
    elif 'week' in message_lower or 'weekly' in message_lower:
        periods = int(numbers[0]) if numbers else 1
        return ForecastRequest(horizon_periods=periods, frequency='W')
    
    # Check for daily frequency (explicit)
    elif 'day' in message_lower and numbers:
        periods = int(numbers[0])
        return ForecastRequest(horizon_periods=periods, frequency='D')
    
    # Check for quarterly (treat as monthly - 3 months = 3 periods)
    elif 'quarter' in message_lower or 'quarterly' in message_lower:
        periods = int(numbers[0]) * 3 if numbers else 3
        return ForecastRequest(horizon_periods=periods, frequency='M')
    
    # Check for yearly (treat as monthly - 12 months = 12 periods)
    elif 'year' in message_lower or 'yearly' in message_lower or 'annual' in message_lower:
        periods = int(numbers[0]) * 12 if numbers else 12
        return ForecastRequest(horizon_periods=periods, frequency='M')
    
    # If just a number without unit, assume daily (backward compatibility)
    elif numbers:
        periods = int(numbers[0])
        return ForecastRequest(horizon_periods=periods, frequency='D')
    
    # Default fallback: 30 days (backward compatibility)
    else:
        return ForecastRequest(horizon_periods=30, frequency='D')

def test_extract_horizon_frequency():
    """Test extract_horizon_from_message() with frequency awareness"""
    print("=" * 60)
    print("TEST: extract_horizon_from_message() with Frequency Awareness")
    print("=" * 60)
    
    test_cases = [
        # (message, expected_periods, expected_frequency, description)
        ("6-month prediction", 6, 'M', "6-month prediction"),
        ("monthly forecast", 1, 'M', "monthly forecast"),
        ("20-day forecast", 20, 'D', "20-day forecast"),
        ("10 weeks", 10, 'W', "10 weeks"),
        ("forecast for 3 months", 3, 'M', "3 months"),
        ("weekly forecast for 4 weeks", 4, 'W', "4 weeks"),
        ("30", 30, 'D', "Just number (default daily)"),
        ("", 30, 'D', "Empty message (default)"),
        ("quarterly forecast", 3, 'M', "quarterly (3 months)"),
        ("2 quarters", 6, 'M', "2 quarters (6 months)"),
        ("yearly forecast", 12, 'M', "yearly (12 months)"),
        ("2 years", 24, 'M', "2 years (24 months)"),
    ]
    
    all_passed = True
    for i, (message, expected_periods, expected_frequency, description) in enumerate(test_cases, 1):
        try:
            result = extract_horizon_from_message(message)
            periods_ok = result.horizon_periods == expected_periods
            freq_ok = result.frequency == expected_frequency
            
            status = "[OK]" if (periods_ok and freq_ok) else "[FAIL]"
            print(f"\n{status} Test {i}: '{message}' ({description})")
            print(f"   Expected: {expected_periods} periods, '{expected_frequency}' frequency")
            print(f"   Got:      {result.horizon_periods} periods, '{result.frequency}' frequency")
            
            if not (periods_ok and freq_ok):
                all_passed = False
        except Exception as e:
            print(f"\n[FAIL] Test {i}: '{message}' - Error: {e}")
            all_passed = False
    
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    if all_passed:
        print("[SUCCESS] All tests passed!")
        print("\n[SUCCESS] extract_horizon_from_message() correctly:")
        print("   - Returns ForecastRequest with horizon_periods and frequency")
        print("   - Understands monthly, weekly, and daily frequencies")
        print("   - Maintains backward compatibility (default: 30 days)")
        return True
    else:
        print("[FAIL] Some tests failed")
        return False

if __name__ == "__main__":
    try:
        success = test_extract_horizon_frequency()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n[FAIL] Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

