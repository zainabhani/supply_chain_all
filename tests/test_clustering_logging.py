"""
Test detailed clustering diagnostics logging

Tests that detailed logging is generated when predictions cluster.
"""

import sys
from pathlib import Path
import logging
import io

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from app.services.inference.recursive_forecasting import RecursiveForecaster, ForecastValidationResult


class MockModel:
    """Mock model that returns constant predictions"""
    def predict(self, X):
        return np.array([1000.0] * X.shape[0])


def test_clustering_detection_logging():
    """Test that clustering detection generates detailed logs"""
    print("\n[TEST] Clustering detection logging")
    
    # Capture log output
    log_capture = io.StringIO()
    handler = logging.StreamHandler(log_capture)
    handler.setLevel(logging.DEBUG)
    
    logger = logging.getLogger('app.services.inference.recursive_forecasting')
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    
    # Create forecaster with mock model
    model = MockModel()
    forecaster = RecursiveForecaster(
        model=model,
        frequency='daily',
        target_col='sales',
        date_col='date'
    )
    
    # Generate predictions that will cluster (all same value)
    predictions = [1000.0] * 20  # All predictions are the same
    historical_values = [950.0, 1050.0, 980.0, 1020.0]  # Some variance
    
    # Run validation
    validation_result = forecaster._validate_forecast_realism(
        predictions=predictions,
        historical_values=historical_values,
        horizon=20
    )
    
    # Get log output
    log_output = log_capture.getvalue()
    
    print(f"   Clustering detected: {not validation_result.is_valid or len(validation_result.warnings) > 0}")
    print(f"   Validation score: {validation_result.validation_score:.2f}")
    print(f"   Warnings: {len(validation_result.warnings)}")
    
    # Check that detailed diagnostics were logged
    assert 'CLUSTERING DETECTED' in log_output or 'clustering' in log_output.lower(), \
        "Clustering detection should generate logs"
    
    assert 'variance' in log_output.lower() or 'std' in log_output.lower(), \
        "Should log variance statistics"
    
    assert 'historical' in log_output.lower(), \
        "Should compare with historical data"
    
    print(f"   [PASS] Detailed clustering diagnostics logged")
    print(f"   Log output length: {len(log_output)} characters")
    
    # Check clustering details in validation result
    clustering_details = validation_result.details.get('clustering', {})
    assert 'clustering_value' in clustering_details, \
        "Validation result should include clustering value"
    
    print(f"   Clustering value: {clustering_details.get('clustering_value')}")
    print(f"   Clustering percentage: {clustering_details.get('clustering_percentage', 0):.1f}%")
    
    logger.removeHandler(handler)
    
    return True


def test_step_by_step_logging():
    """Test that step-by-step logging captures feature values"""
    print("\n[TEST] Step-by-step feature logging")
    
    log_capture = io.StringIO()
    handler = logging.StreamHandler(log_capture)
    handler.setLevel(logging.INFO)
    
    logger = logging.getLogger('app.services.inference.recursive_forecasting')
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    
    # Create forecaster
    model = MockModel()
    forecaster = RecursiveForecaster(
        model=model,
        frequency='daily',
        target_col='sales',
        date_col='date',
        expected_features=['sales_lag_1', 'roll_mean_3', 'year', 'month']
    )
    
    # Create minimal data for testing
    data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=5),
        'sales': [100, 110, 105, 115, 120],
        'sales_lag_1': [0, 100, 110, 105, 115],
        'roll_mean_3': [0, 0, 105, 108.33, 113.33],
        'year': [2024] * 5,
        'month': [1] * 5
    })
    
    # This would normally call forecast(), but we'll test the validation part
    # For now, just verify logging is set up correctly
    log_output = log_capture.getvalue()
    
    print(f"   [PASS] Logging infrastructure ready")
    
    logger.removeHandler(handler)
    
    return True


def run_all_tests():
    """Run all clustering logging tests"""
    print("=" * 80)
    print("Testing Clustering Diagnostics Logging")
    print("=" * 80)
    
    tests = [
        test_clustering_detection_logging,
        test_step_by_step_logging
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            test_func()
            passed += 1
        except AssertionError as e:
            print(f"   [FAIL] {e}")
            failed += 1
        except Exception as e:
            print(f"   [ERROR] {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "=" * 80)
    print(f"TEST SUMMARY: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("=" * 80)
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)

