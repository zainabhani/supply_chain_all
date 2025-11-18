"""
Test target variable detection improvements

Tests:
1. Business-relevant prioritization (TotalRevenue over NumberOfPieces)
2. Explicit target mapping from model metadata
3. Model metadata integration
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
from app.services.shared_utils import infer_target_variable
from app.services.model_serving.smart_model_registry import SmartModelDiscovery
from app.services.transformation.feature_engineering import ForecastDataPreprocessor
import json


def test_business_relevant_prioritization():
    """Test that TotalRevenue is prioritized over NumberOfPieces"""
    print("\n[TEST 1] Business-relevant prioritization")
    
    # Create dataset with both TotalRevenue and NumberOfPieces
    dataset_info = {
        'columns': ['Date', 'Customer', 'Location', 'TotalRevenue', 'NumberOfPieces', 'OtherColumn']
    }
    
    target = infer_target_variable(dataset_info)
    
    print(f"   Dataset columns: {dataset_info['columns']}")
    print(f"   Detected target: {target}")
    
    assert target == 'TotalRevenue', f"Expected 'TotalRevenue', got '{target}'"
    print(f"   [PASS] TotalRevenue correctly prioritized over NumberOfPieces")
    
    # Test reverse order (should still prioritize TotalRevenue)
    dataset_info2 = {
        'columns': ['Date', 'NumberOfPieces', 'TotalRevenue', 'OtherColumn']
    }
    
    target2 = infer_target_variable(dataset_info2)
    assert target2 == 'TotalRevenue', f"Expected 'TotalRevenue', got '{target2}'"
    print(f"   [PASS] TotalRevenue prioritized regardless of column order")


def test_explicit_target_from_metadata():
    """Test that explicit target from model metadata is used"""
    print("\n[TEST 2] Explicit target from model metadata")
    
    # Test with LSTM TotalRevenue model metadata
    lstm_metadata = {
        'use_case_profile': {
            'target_variable': 'TotalRevenue',
            'forecasting_type': 'daily_revenue_prediction',
            'forecast_frequency': 'DAILY'
        }
    }
    
    dataset_info = {
        'columns': ['Date', 'Customer', 'TotalRevenue', 'NumberOfPieces', 'Sales']
    }
    
    target = infer_target_variable(dataset_info, model_metadata=lstm_metadata)
    
    print(f"   Model metadata target: {lstm_metadata['use_case_profile']['target_variable']}")
    print(f"   Detected target: {target}")
    
    assert target == 'TotalRevenue', f"Expected 'TotalRevenue' from metadata, got '{target}'"
    print(f"   [PASS] Explicit target from metadata used correctly")
    
    # Test with XGBoost NumberOfPieces model metadata
    xgboost_metadata = {
        'use_case_profile': {
            'target_variable': 'NumberOfPieces',
            'forecasting_type': 'monthly_pieces_prediction_per_location',
            'forecast_frequency': 'MONTHLY'
        }
    }
    
    target2 = infer_target_variable(dataset_info, model_metadata=xgboost_metadata)
    
    print(f"   Model metadata target: {xgboost_metadata['use_case_profile']['target_variable']}")
    print(f"   Detected target: {target2}")
    
    assert target2 == 'NumberOfPieces', f"Expected 'NumberOfPieces' from metadata, got '{target2}'"
    print(f"   [PASS] Explicit NumberOfPieces target from metadata used correctly")


def test_only_numberofpieces_available():
    """Test fallback when only NumberOfPieces is available"""
    print("\n[TEST 3] Fallback to NumberOfPieces when no business targets")
    
    dataset_info = {
        'columns': ['Date', 'NumberOfPieces', 'OtherColumn']
    }
    
    target = infer_target_variable(dataset_info)
    
    print(f"   Dataset columns: {dataset_info['columns']}")
    print(f"   Detected target: {target}")
    
    assert target == 'NumberOfPieces', f"Expected 'NumberOfPieces', got '{target}'"
    print(f"   [PASS] NumberOfPieces selected when only operational metric available")


def test_only_totalrevenue_available():
    """Test when only TotalRevenue is available"""
    print("\n[TEST 4] Only TotalRevenue available")
    
    dataset_info = {
        'columns': ['Date', 'TotalRevenue', 'OtherColumn']
    }
    
    target = infer_target_variable(dataset_info)
    
    print(f"   Dataset columns: {dataset_info['columns']}")
    print(f"   Detected target: {target}")
    
    assert target == 'TotalRevenue', f"Expected 'TotalRevenue', got '{target}'"
    print(f"   [PASS] TotalRevenue selected correctly")


def test_smart_model_registry_target_extraction():
    """Test SmartModelDiscovery target extraction"""
    print("\n[TEST 5] SmartModelDiscovery target extraction")
    
    # LSTM metadata with explicit target
    lstm_metadata = {
        'use_case_profile': {
            'target_variable': 'TotalRevenue'
        },
        'technical_specifications': {
            'input_requirements': {
                'required_columns': ['WorkDate', 'Customer', 'Location']
            }
        }
    }
    
    schema = {
        'target_variable': {
            'name': 'TotalRevenue',
            'type': 'numeric'
        }
    }
    
    # Create a mock knowledge base or pass a valid path
    from pathlib import Path
    models_path = Path('models/forecasting')
    discovery = SmartModelDiscovery(str(models_path) if models_path.exists() else 'models')
    target = discovery._extract_target_variable(lstm_metadata, schema, 'daily')
    
    print(f"   Extracted target: {target}")
    assert target == 'TotalRevenue', f"Expected 'TotalRevenue', got '{target}'"
    print(f"   [PASS] SmartModelDiscovery extracts explicit target correctly")


def test_partial_match_prioritization():
    """Test that partial matches prioritize business-relevant"""
    print("\n[TEST 6] Partial match prioritization")
    
    # Test with columns containing keywords
    dataset_info = {
        'columns': ['Date', 'total_revenue_amount', 'number_of_pieces_count', 'other']
    }
    
    target = infer_target_variable(dataset_info)
    
    print(f"   Dataset columns: {dataset_info['columns']}")
    print(f"   Detected target: {target}")
    
    assert 'revenue' in target.lower() or 'total' in target.lower(), \
        f"Expected revenue/total keyword, got '{target}'"
    print(f"   [PASS] Business-relevant partial matches prioritized")


def test_feature_engineering_target_detection():
    """Test ForecastDataPreprocessor target detection"""
    print("\n[TEST 7] ForecastDataPreprocessor target detection")
    
    import pandas as pd
    import numpy as np
    
    # Create test data with both TotalRevenue and NumberOfPieces
    data = pd.DataFrame({
        'Date': pd.date_range('2024-01-01', periods=10),
        'Customer': ['A', 'B'] * 5,
        'TotalRevenue': np.random.uniform(1000, 5000, 10),
        'NumberOfPieces': np.random.randint(100, 500, 10),
        'OtherColumn': np.random.randn(10)
    })
    
    requirements = {
        'model_name': 'Sales_Forecaster',
        'target_column': None  # Auto-detect
    }
    
    preprocessor = ForecastDataPreprocessor()
    target = preprocessor._find_target_candidate(data, requirements, 'Sales_Forecaster')
    
    print(f"   Model name: Sales_Forecaster")
    print(f"   Available columns: {list(data.columns)}")
    print(f"   Detected target: {target}")
    
    # Should prioritize business-relevant (TotalRevenue) for sales model
    assert target in ['TotalRevenue', 'totalrevenue', 'revenue', 'sales'], \
        f"Expected business-relevant target, got '{target}'"
    print(f"   [PASS] ForecastDataPreprocessor prioritizes business targets for sales models")


def test_xgboost_pieces_model_explicit():
    """Test that XGBoost pieces model explicitly uses NumberOfPieces"""
    print("\n[TEST 8] Explicit pieces model uses NumberOfPieces")
    
    import pandas as pd
    import numpy as np
    
    data = pd.DataFrame({
        'Date': pd.date_range('2024-01-01', periods=10),
        'Customer': ['A', 'B'] * 5,
        'TotalRevenue': np.random.uniform(1000, 5000, 10),
        'NumberOfPieces': np.random.randint(100, 500, 10),
        'OtherColumn': np.random.randn(10)
    })
    
    requirements = {
        'model_name': 'XGBoost Multi-Location NumberOfPieces Forecaster',
        'target_column': None
    }
    
    preprocessor = ForecastDataPreprocessor()
    target = preprocessor._find_target_candidate(data, requirements, 
                                                  'XGBoost Multi-Location NumberOfPieces Forecaster')
    
    print(f"   Model name: XGBoost Multi-Location NumberOfPieces Forecaster")
    print(f"   Detected target: {target}")
    
    # Explicit pieces model should use NumberOfPieces
    assert 'pieces' in target.lower() or 'number' in target.lower(), \
        f"Expected pieces/number keyword for explicit pieces model, got '{target}'"
    print(f"   [PASS] Explicit pieces model correctly selects NumberOfPieces")


def run_all_tests():
    """Run all tests"""
    print("=" * 80)
    print("Testing Target Variable Detection Improvements")
    print("=" * 80)
    
    tests = [
        test_business_relevant_prioritization,
        test_explicit_target_from_metadata,
        test_only_numberofpieces_available,
        test_only_totalrevenue_available,
        test_smart_model_registry_target_extraction,
        test_partial_match_prioritization,
        test_feature_engineering_target_detection,
        test_xgboost_pieces_model_explicit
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

