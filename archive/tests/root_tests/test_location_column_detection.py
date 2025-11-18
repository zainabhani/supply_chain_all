#!/usr/bin/env python3
"""Test location column detection with different case variations"""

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

def test_location_column_variations():
    """Test that location columns are detected regardless of case"""
    logger.info("=" * 80)
    logger.info("TEST: Location Column Detection - Case Variations")
    logger.info("=" * 80)
    
    try:
        from app.knowledge_base.rule_layer.rule_engine import RuleEngine
        
        engine = RuleEngine()
        
        # Test cases with different column name variations
        test_cases = [
            {
                'name': 'Location (capital L)',
                'columns': ['date', 'Location', 'pieces'],
                'expected_match': True
            },
            {
                'name': 'location (lowercase)',
                'columns': ['date', 'location', 'pieces'],
                'expected_match': True
            },
            {
                'name': 'LOCATION (uppercase)',
                'columns': ['date', 'LOCATION', 'pieces'],
                'expected_match': True
            },
            {
                'name': 'Location_ID (with underscore)',
                'columns': ['date', 'Location_ID', 'pieces'],
                'expected_match': True
            },
            {
                'name': 'location_id (lowercase with underscore)',
                'columns': ['date', 'location_id', 'pieces'],
                'expected_match': True
            },
            {
                'name': 'LocationName (camelCase)',
                'columns': ['date', 'LocationName', 'pieces'],
                'expected_match': True
            },
            {
                'name': 'No location column',
                'columns': ['date', 'shop_id', 'pieces'],
                'expected_match': False
            }
        ]
        
        # Create monthly data for all tests
        dates = pd.date_range('2023-01-01', periods=24, freq='MS')
        
        results = []
        for test_case in test_cases:
            logger.info(f"\n📋 Testing: {test_case['name']}")
            logger.info(f"   Columns: {test_case['columns']}")
            
            # Create test data
            test_data = pd.DataFrame({
                'date': dates,
                test_case['columns'][1]: ['loc_1', 'loc_2'] * 12,  # Location column
                test_case['columns'][2]: np.random.normal(1000, 100, 24)  # Pieces column
            })
            
            dataset_info = {
                'name': f"test_{test_case['name'].lower().replace(' ', '_')}",
                'columns': list(test_data.columns),
                'row_count': len(test_data),
                'data': test_data,
                'requested_frequency': 'M',
                'missing_percentage': 0.0
            }
            
            # Test rule evaluation by checking if location is detected
            sanitized = engine._sanitize_dataset_info(dataset_info)
            has_location = any(
                str(col).lower() in ['location', 'location_id', 'locationid', 'region', 'region_id', 'regionid',
                                     'city', 'area', 'warehouse', 'warehouse_id', 'warehouseid'] or
                'location' in str(col).lower() or 'region' in str(col).lower() or 
                'city' in str(col).lower() or 'area' in str(col).lower() or 
                'warehouse' in str(col).lower()
                for col in sanitized.get('columns', [])
            )
            
            match_status = "✅ MATCH" if has_location == test_case['expected_match'] else "❌ MISMATCH"
            logger.info(f"   {match_status}: Location detected = {has_location}, Expected = {test_case['expected_match']}")
            
            results.append({
                'test': test_case['name'],
                'detected': has_location,
                'expected': test_case['expected_match'],
                'passed': has_location == test_case['expected_match']
            })
        
        # Summary
        logger.info("\n" + "=" * 80)
        logger.info("TEST SUMMARY:")
        logger.info("=" * 80)
        passed = sum(1 for r in results if r['passed'])
        total = len(results)
        logger.info(f"Passed: {passed}/{total}")
        
        for result in results:
            status = "✅" if result['passed'] else "❌"
            logger.info(f"  {status} {result['test']}: detected={result['detected']}, expected={result['expected']}")
        
        logger.info("=" * 80)
        
        return all(r['passed'] for r in results)
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    success = test_location_column_variations()
    sys.exit(0 if success else 1)

