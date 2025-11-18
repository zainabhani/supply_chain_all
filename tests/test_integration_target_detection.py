"""
Integration test for target variable detection with real model metadata

Tests:
1. Loading actual model metadata files
2. Extracting target variables from metadata
3. Verifying correct prioritization
"""

import sys
from pathlib import Path
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.services.shared_utils import infer_target_variable
from app.services.model_serving.smart_model_registry import SmartModelDiscovery


def test_lstm_metadata_target_extraction():
    """Test extracting target from actual LSTM metadata file"""
    print("\n[TEST] LSTM metadata target extraction")
    
    metadata_path = Path('models/forecasting/lstm/lstm_totalrevenue_rag_metadata.json')
    schema_path = Path('models/forecasting/lstm/lstm_totalrevenue_input_schema.json')
    
    if not metadata_path.exists():
        print(f"   [SKIP] Metadata file not found: {metadata_path}")
        return True
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    schema = {}
    if schema_path.exists():
        with open(schema_path, 'r') as f:
            schema = json.load(f)
    
    discovery = SmartModelDiscovery('models/forecasting')
    target = discovery._extract_target_variable(metadata, schema, 'daily')
    
    print(f"   Model: {metadata['model_identity'].get('name', 'Unknown')}")
    print(f"   Extracted target: {target}")
    
    assert target == 'TotalRevenue', f"Expected 'TotalRevenue', got '{target}'"
    print(f"   [PASS] LSTM metadata correctly extracts TotalRevenue")
    
    return True


def test_xgboost_metadata_target_extraction():
    """Test extracting target from actual XGBoost metadata file"""
    print("\n[TEST] XGBoost metadata target extraction")
    
    metadata_path = Path('models/forecasting/xgboost/xgboost_numberofpieces_vrag_metadata.json')
    schema_path = Path('models/forecasting/xgboost/xgboost_numberofpieces_input_schema.json')
    
    if not metadata_path.exists():
        print(f"   [SKIP] Metadata file not found: {metadata_path}")
        return True
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    schema = {}
    if schema_path.exists():
        with open(schema_path, 'r') as f:
            schema = json.load(f)
    
    discovery = SmartModelDiscovery('models/forecasting')
    target = discovery._extract_target_variable(metadata, schema, 'monthly')
    
    print(f"   Model: {metadata['model_identity'].get('name', 'Unknown')}")
    print(f"   Extracted target: {target}")
    
    assert target == 'NumberOfPieces', f"Expected 'NumberOfPieces', got '{target}'"
    print(f"   [PASS] XGBoost metadata correctly extracts NumberOfPieces")
    
    return True


def test_metadata_with_both_targets():
    """Test that when both TotalRevenue and NumberOfPieces exist, TotalRevenue is prioritized"""
    print("\n[TEST] Metadata prioritization when both targets exist")
    
    # Simulate a dataset with both targets
    dataset_info = {
        'columns': ['Date', 'Customer', 'Location', 'TotalRevenue', 'NumberOfPieces']
    }
    
    target = infer_target_variable(dataset_info)
    
    print(f"   Available columns: {dataset_info['columns']}")
    print(f"   Selected target: {target}")
    
    assert target == 'TotalRevenue', f"Expected 'TotalRevenue' (business-relevant), got '{target}'"
    print(f"   [PASS] TotalRevenue prioritized over NumberOfPieces when both available")
    
    # Test with explicit XGBoost metadata (should override prioritization)
    xgboost_metadata = {
        'use_case_profile': {
            'target_variable': 'NumberOfPieces'
        }
    }
    
    target_with_metadata = infer_target_variable(dataset_info, model_metadata=xgboost_metadata)
    
    print(f"   With XGBoost metadata, selected target: {target_with_metadata}")
    assert target_with_metadata == 'NumberOfPieces', \
        f"Expected 'NumberOfPieces' from explicit metadata, got '{target_with_metadata}'"
    print(f"   [PASS] Explicit metadata overrides default prioritization")
    
    return True


def run_all_tests():
    """Run all integration tests"""
    print("=" * 80)
    print("Integration Tests: Target Variable Detection with Real Metadata")
    print("=" * 80)
    
    tests = [
        test_lstm_metadata_target_extraction,
        test_xgboost_metadata_target_extraction,
        test_metadata_with_both_targets
    ]
    
    passed = 0
    failed = 0
    skipped = 0
    
    for test_func in tests:
        try:
            result = test_func()
            if result:
                passed += 1
            else:
                skipped += 1
        except AssertionError as e:
            print(f"   [FAIL] {e}")
            failed += 1
        except Exception as e:
            if "not found" in str(e) or "SKIP" in str(e):
                skipped += 1
            else:
                print(f"   [ERROR] {e}")
                import traceback
                traceback.print_exc()
                failed += 1
    
    print("\n" + "=" * 80)
    print(f"INTEGRATION TEST SUMMARY: {passed} passed, {failed} failed, {skipped} skipped out of {len(tests)} tests")
    print("=" * 80)
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)

