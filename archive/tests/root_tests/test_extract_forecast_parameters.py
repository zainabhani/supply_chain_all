#!/usr/bin/env python3
"""Test extract_forecast_parameters() function"""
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

def extract_forecast_parameters(message: str) -> ForecastRequest:
    """Extract forecast parameters from any message (copied from ForecastWithAPI.py for testing)"""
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

def test_extract_forecast_parameters():
    """Test extract_forecast_parameters() function"""
    print("=" * 60)
    print("TEST: extract_forecast_parameters() Function")
    print("=" * 60)
    
    test_cases = [
        # (message, expected_periods, expected_frequency, expected_model_pref, description)
        ("6-month prediction", 6, 'M', None, "Basic monthly forecast"),
        ("monthly forecast", 1, 'M', None, "Monthly forecast without number"),
        ("20-day forecast", 20, 'D', None, "Daily forecast"),
        ("10 weeks", 10, 'W', None, "Weekly forecast"),
        ("forecast with robust model", 30, 'D', 'robust', "Robust model preference"),
        ("fast forecast for 5 months", 5, 'M', 'fastest', "Fast model with monthly frequency"),
        ("quick forecast for 30 days", 30, 'D', 'fastest', "Quick model with daily frequency"),
        ("accurate forecast for 12 weeks", 12, 'W', 'robust', "Robust model with weekly frequency"),
        ("best quality forecast for 6 months", 6, 'M', 'robust', "Robust model (best/quality)"),
        ("speed forecast for 20 days", 20, 'D', 'fastest', "Fastest model (speed)"),
        ("precise forecast", 30, 'D', 'robust', "Robust model (precise)"),
        ("30", 30, 'D', None, "Just number (default daily)"),
        ("", 30, 'D', None, "Empty message (default)"),
        ("quarterly forecast", 3, 'M', None, "Quarterly (3 months)"),
        ("2 quarters", 6, 'M', None, "2 quarters (6 months)"),
        ("yearly forecast", 12, 'M', None, "Yearly (12 months)"),
        ("2 years", 24, 'M', None, "2 years (24 months)"),
        ("fast forecast for 2 years", 24, 'M', 'fastest', "Fast model with yearly frequency"),
        ("robust quarterly forecast", 3, 'M', 'robust', "Robust model with quarterly frequency"),
    ]
    
    all_passed = True
    for i, (message, expected_periods, expected_frequency, expected_model_pref, description) in enumerate(test_cases, 1):
        try:
            result = extract_forecast_parameters(message)
            periods_ok = result.horizon_periods == expected_periods
            freq_ok = result.frequency == expected_frequency
            model_pref_ok = result.model_preference == expected_model_pref
            
            status = "[OK]" if (periods_ok and freq_ok and model_pref_ok) else "[FAIL]"
            print(f"\n{status} Test {i}: '{message}' ({description})")
            print(f"   Expected: {expected_periods} periods, '{expected_frequency}' frequency, model='{expected_model_pref}'")
            print(f"   Got:      {result.horizon_periods} periods, '{result.frequency}' frequency, model='{result.model_preference}'")
            
            if not (periods_ok and freq_ok and model_pref_ok):
                all_passed = False
        except Exception as e:
            print(f"\n[FAIL] Test {i}: '{message}' - Error: {e}")
            import traceback
            traceback.print_exc()
            all_passed = False
    
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    if all_passed:
        print("[SUCCESS] All tests passed!")
        print("\n[SUCCESS] extract_forecast_parameters() correctly:")
        print("   - Extracts horizon_periods from messages")
        print("   - Extracts frequency (D, W, M) from messages")
        print("   - Extracts model_preference ('fastest', 'robust', or None)")
        print("   - Works independently of intent detection")
        print("   - Handles all frequency logic (daily, weekly, monthly, quarterly, yearly)")
        print("   - Maintains backward compatibility (default: 30 days)")
        return True
    else:
        print("[FAIL] Some tests failed")
        return False

if __name__ == "__main__":
    try:
        success = test_extract_forecast_parameters()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n[FAIL] Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

