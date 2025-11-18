#!/usr/bin/env python3
"""Test shop detection fix for monthly_lightgbm_forecasting rule"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import logging
import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(__name__)

def test_shop_detection():
    """Test that shop columns are detected correctly"""
    logger.info("=" * 80)
    logger.info("TEST: Shop Detection Fix for monthly_lightgbm_forecasting")
    logger.info("=" * 80)
    
    try:
        from app.knowledge_base.rule_layer.rule_engine import RuleEngine
        
        engine = RuleEngine()
        
        # Test cases with different shop column name variations
        test_cases = [
            {
                'name': 'shop_id column',
                'columns': ['date', 'shop_id', 'sales'],
                'expected_match': True
            },
            {
                'name': 'shop column',
                'columns': ['date', 'shop', 'sales'],
                'expected_match': True
            },
            {
                'name': 'Shop column (capital S)',
                'columns': ['date', 'Shop', 'sales'],
                'expected_match': True
            },
            {
                'name': 'store_id column',
                'columns': ['date', 'store_id', 'sales'],
                'expected_match': True
            },
            {
                'name': 'store column',
                'columns': ['date', 'store', 'sales'],
                'expected_match': True
            },
            {
                'name': 'No shop/store column',
                'columns': ['date', 'location', 'sales'],
                'expected_match': False
            }
        ]
        
        # Create monthly data for all tests
        dates = pd.date_range('2023-01-01', periods=24, freq='MS')
        
        results = []
        for test_case in test_cases:
            logger.info(f"\nTesting: {test_case['name']}")
            logger.info(f"   Columns: {test_case['columns']}")
            
            # Create test data
            test_data = pd.DataFrame({
                'date': dates,
                test_case['columns'][1]: ['shop_1', 'shop_2'] * 12 if 'shop' in test_case['columns'][1].lower() or 'store' in test_case['columns'][1].lower() else ['loc_1', 'loc_2'] * 12,
                test_case['columns'][2]: np.random.normal(1000, 100, 24)
            })
            
            dataset_info = {
                'name': f"test_{test_case['name'].lower().replace(' ', '_')}",
                'columns': list(test_data.columns),
                'row_count': len(test_data),
                'data': test_data,
                'requested_frequency': 'M',
                'missing_percentage': 0.0
            }
            
            # Test rule evaluation
            result = engine.select_model(dataset_info)
            matched = result.get('model_name') == 'Monthly_Shop_Sales_Forecaster'
            
            match_status = "MATCH" if matched == test_case['expected_match'] else "MISMATCH"
            logger.info(f"   {match_status}: Model selected = {result.get('model_name', 'unknown')}, Expected match = {test_case['expected_match']}")
            
            results.append({
                'test': test_case['name'],
                'matched': matched,
                'expected': test_case['expected_match'],
                'passed': matched == test_case['expected_match'],
                'model': result.get('model_name', 'unknown')
            })
        
        # Summary
        logger.info("\n" + "=" * 80)
        logger.info("TEST SUMMARY:")
        logger.info("=" * 80)
        passed = sum(1 for r in results if r['passed'])
        total = len(results)
        logger.info(f"Passed: {passed}/{total}")
        
        for result in results:
            status = "OK" if result['passed'] else "FAIL"
            logger.info(f"  {status} {result['test']}: matched={result['matched']}, expected={result['expected']}, model={result['model']}")
        
        logger.info("=" * 80)
        
        return all(r['passed'] for r in results)
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    success = test_shop_detection()
    sys.exit(0 if success else 1)

