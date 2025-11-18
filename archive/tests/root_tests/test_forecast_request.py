#!/usr/bin/env python3
"""Test ForecastRequest class"""
from typing import Dict, Any, Optional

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


def test_forecast_request():
    """Test ForecastRequest class"""
    print("=" * 60)
    print("TEST: ForecastRequest Class")
    print("=" * 60)
    
    # Test 1: Basic daily forecast
    try:
        req1 = ForecastRequest(horizon_periods=30, frequency='D', model_preference='fastest')
        print(f"\n[OK] Test 1: {req1}")
        print(f"    Dict: {req1.to_dict()}")
        assert req1.horizon_periods == 30
        assert req1.frequency == 'D'
        assert req1.model_preference == 'fastest'
    except Exception as e:
        print(f"\n[FAIL] Test 1: {e}")
        return False
    
    # Test 2: Weekly forecast with robust model
    try:
        req2 = ForecastRequest(horizon_periods=4, frequency='W', model_preference='robust')
        print(f"\n[OK] Test 2: {req2}")
        print(f"    Dict: {req2.to_dict()}")
        assert req2.horizon_periods == 4
        assert req2.frequency == 'W'
        assert req2.model_preference == 'robust'
    except Exception as e:
        print(f"\n[FAIL] Test 2: {e}")
        return False
    
    # Test 3: Monthly forecast without model preference
    try:
        req3 = ForecastRequest(horizon_periods=12, frequency='M', model_preference=None)
        print(f"\n[OK] Test 3: {req3}")
        print(f"    Dict: {req3.to_dict()}")
        assert req3.horizon_periods == 12
        assert req3.frequency == 'M'
        assert req3.model_preference is None
    except Exception as e:
        print(f"\n[FAIL] Test 3: {e}")
        return False
    
    # Test 4: Default frequency (daily)
    try:
        req4 = ForecastRequest(horizon_periods=30)
        print(f"\n[OK] Test 4: {req4}")
        print(f"    Dict: {req4.to_dict()}")
        assert req4.frequency == 'D'
        assert req4.model_preference is None
    except Exception as e:
        print(f"\n[FAIL] Test 4: {e}")
        return False
    
    # Test 5: Invalid frequency
    try:
        req5 = ForecastRequest(horizon_periods=30, frequency='Y')
        print(f"\n[FAIL] Test 5: Should have raised ValueError for invalid frequency")
        return False
    except ValueError as e:
        print(f"\n[OK] Test 5: Correctly raised ValueError: {e}")
    except Exception as e:
        print(f"\n[FAIL] Test 5: Raised unexpected error: {e}")
        return False
    
    # Test 6: Invalid model_preference
    try:
        req6 = ForecastRequest(horizon_periods=30, frequency='D', model_preference='invalid')
        print(f"\n[FAIL] Test 6: Should have raised ValueError for invalid model_preference")
        return False
    except ValueError as e:
        print(f"\n[OK] Test 6: Correctly raised ValueError: {e}")
    except Exception as e:
        print(f"\n[FAIL] Test 6: Raised unexpected error: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("[SUCCESS] All tests passed!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    try:
        success = test_forecast_request()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n[FAIL] Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

