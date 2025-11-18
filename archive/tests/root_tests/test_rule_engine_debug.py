#!/usr/bin/env python3
"""Test rule engine directly to capture model selection debug logs"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import logging
import pandas as pd
import numpy as np

# Configure logging to see all INFO level logs
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

def test_rule_engine_direct():
    """Test rule engine directly to see model selection debug logs"""
    logger.info("=" * 80)
    logger.info("TEST: Rule Engine Model Selection Debug Logging")
    logger.info("=" * 80)
    
    try:
        from app.knowledge_base.rule_layer.rule_engine import RuleEngine
        
        # Create test dataset with shop-level monthly data
        logger.info("\n📊 Creating test dataset...")
        dates = pd.date_range('2023-01-01', periods=24, freq='MS')  # 24 months
        test_data = pd.DataFrame({
            'date': dates,
            'shop_id': ['shop_1', 'shop_2'] * 12,
            'sales': np.random.normal(1000, 100, 24).cumsum() + 10000
        })
        
        logger.info(f"   Dataset shape: {test_data.shape}")
        logger.info(f"   Columns: {list(test_data.columns)}")
        logger.info(f"   Date range: {test_data['date'].min()} to {test_data['date'].max()}")
        
        # Initialize rule engine
        logger.info("\n🔧 Initializing RuleEngine...")
        engine = RuleEngine()
        
        # Prepare dataset_info with various scenarios
        logger.info("\n🚀 Testing model selection with different dataset_info configurations...")
        logger.info("=" * 80)
        
        # Test 1: With frequency and granularity in business_context
        logger.info("\n📋 TEST 1: With requested_frequency and model_preference in dataset_info")
        dataset_info_1 = {
            'name': 'test_monthly_shop_sales',
            'columns': list(test_data.columns),
            'row_count': len(test_data),
            'data': test_data,
            'requested_frequency': 'M',  # Monthly
            'model_preference': None,
            'horizon_periods': 6,
            'missing_percentage': 0.0,
            'description': 'Test monthly shop-level sales data'
        }
        
        logger.info("   Calling engine.select_model()...")
        result_1 = engine.select_model(dataset_info_1)
        logger.info(f"   Result: {result_1.get('model_name', 'unknown')}")
        logger.info("=" * 80)
        
        # Test 2: Without frequency/granularity (should be detected)
        logger.info("\n📋 TEST 2: Without frequency/granularity (should be auto-detected)")
        dataset_info_2 = {
            'name': 'test_monthly_shop_sales',
            'columns': list(test_data.columns),
            'row_count': len(test_data),
            'data': test_data,
            'missing_percentage': 0.0,
            'description': 'Test monthly shop-level sales data'
        }
        
        logger.info("   Calling engine.select_model()...")
        result_2 = engine.select_model(dataset_info_2)
        logger.info(f"   Result: {result_2.get('model_name', 'unknown')}")
        logger.info("=" * 80)
        
        # Test 3: Daily data
        logger.info("\n📋 TEST 3: Daily shop-level data")
        dates_daily = pd.date_range('2023-01-01', periods=100, freq='D')
        test_data_daily = pd.DataFrame({
            'date': dates_daily,
            'shop_id': ['shop_1', 'shop_2'] * 50,
            'sales': np.random.normal(100, 10, 100).cumsum() + 1000
        })
        
        dataset_info_3 = {
            'name': 'test_daily_shop_sales',
            'columns': list(test_data_daily.columns),
            'row_count': len(test_data_daily),
            'data': test_data_daily,
            'requested_frequency': 'D',  # Daily
            'missing_percentage': 0.0
        }
        
        logger.info("   Calling engine.select_model()...")
        result_3 = engine.select_model(dataset_info_3)
        logger.info(f"   Result: {result_3.get('model_name', 'unknown')}")
        logger.info("=" * 80)
        
        logger.info("\n" + "=" * 80)
        logger.info("TEST COMPLETE - Check logs above for 🎯 MODEL SELECTION debug output")
        logger.info("=" * 80)
        
        return {
            'test1': result_1,
            'test2': result_2,
            'test3': result_3
        }
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

if __name__ == "__main__":
    test_rule_engine_direct()

