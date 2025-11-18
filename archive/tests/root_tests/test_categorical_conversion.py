#!/usr/bin/env python3
"""Test categorical feature conversion in LightGBM executor"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import logging
import pandas as pd
import numpy as np
from pathlib import Path

# Configure logging to see all INFO level logs
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(__name__)

def test_categorical_conversion():
    """Test categorical conversion with real data"""
    logger.info("=" * 80)
    logger.info("TEST: Categorical Feature Conversion")
    logger.info("=" * 80)
    
    try:
        # Create test data with int64 features that need conversion
        logger.info("\n📊 Creating test data with int64 categorical features...")
        dates = pd.date_range('2023-01-01', periods=24, freq='MS')
        shop_ids = ['shop_1', 'shop_2']
        
        test_data = []
        for shop_id in shop_ids:
            for date in dates:
                test_data.append({
                    'date': date,
                    'shop_id': shop_id,
                    'sales': np.random.randint(10000, 15000),
                    'quarter': (date.month - 1) // 3 + 1,  # int64 - needs conversion
                    'is_q4': 1 if date.month >= 10 else 0,  # int64 - needs conversion
                    'is_year_end': 1 if date.month >= 11 else 0,  # int64 - needs conversion
                    'is_year_start': 1 if date.month <= 2 else 0,  # int64 - needs conversion
                    'month': date.month,
                    'year': date.year,
                    'month_sin': np.sin(2 * np.pi * date.month / 12),
                    'month_cos': np.cos(2 * np.pi * date.month / 12),
                })
        
        test_df = pd.DataFrame(test_data)
        test_df['shop_id'] = test_df['shop_id'].astype('category')
        
        # Explicitly set int64 dtypes for the boolean features
        test_df['quarter'] = test_df['quarter'].astype('int64')
        test_df['is_q4'] = test_df['is_q4'].astype('int64')
        test_df['is_year_end'] = test_df['is_year_end'].astype('int64')
        test_df['is_year_start'] = test_df['is_year_start'].astype('int64')
        
        logger.info(f"   Created dataset: {test_df.shape}")
        logger.info(f"\n📋 Initial dtypes:")
        logger.info(f"   quarter: {test_df['quarter'].dtype}")
        logger.info(f"   is_q4: {test_df['is_q4'].dtype}")
        logger.info(f"   is_year_end: {test_df['is_year_end'].dtype}")
        logger.info(f"   is_year_start: {test_df['is_year_start'].dtype}")
        logger.info(f"   shop_id: {test_df['shop_id'].dtype}")
        
        # Test the conversion logic directly
        logger.info("\n" + "=" * 80)
        logger.info("TESTING CATEGORICAL CONVERSION LOGIC")
        logger.info("=" * 80)
        
        # Simulate what the predict() method does
        preprocessed_ordered = test_df.copy()
        
        # Get categorical features (as the executor would)
        categorical_features = ['shop_id', 'quarter', 'is_q4', 'is_year_end', 'is_year_start']
        found_categorical = [col for col in categorical_features if col in preprocessed_ordered.columns]
        
        logger.info(f"\n🔧 Converting {len(found_categorical)} categorical features...")
        logger.info(f"   Categorical features: {found_categorical}")
        
        for col in found_categorical:
            if col in preprocessed_ordered.columns:
                current_dtype = preprocessed_ordered[col].dtype
                logger.info(f"\n   Converting {col}: {current_dtype} -> category")
                
                # ✅ CRITICAL FIX: Force in-place assignment using .loc
                preprocessed_ordered.loc[:, col] = preprocessed_ordered[col].astype('category')
                
                # ✅ VERIFY conversion persisted
                new_dtype = preprocessed_ordered[col].dtype
                if pd.api.types.is_categorical_dtype(new_dtype):
                    num_categories = len(preprocessed_ordered[col].cat.categories)
                    logger.info(f"   ✅ SUCCESS: {col} is now categorical: {new_dtype} ({num_categories} categories)")
                    logger.info(f"      Categories: {preprocessed_ordered[col].cat.categories.tolist()}")
                else:
                    logger.error(f"   ❌ FAILED: {col} is still {new_dtype}")
        
        # Final verification
        logger.info("\n" + "=" * 80)
        logger.info("FINAL DTYPE VERIFICATION")
        logger.info("=" * 80)
        critical_features = ['quarter', 'is_q4', 'is_year_end', 'is_year_start', 'shop_id']
        for feat in critical_features:
            if feat in preprocessed_ordered.columns:
                dtype = preprocessed_ordered[feat].dtype
                is_cat = pd.api.types.is_categorical_dtype(dtype)
                status = "✅ CATEGORICAL" if is_cat else f"❌ {dtype} (NOT CATEGORICAL!)"
                logger.info(f"   {feat}: {status}")
        
        logger.info("\n" + "=" * 80)
        logger.info("TEST COMPLETE")
        logger.info("=" * 80)
        
        return preprocessed_ordered
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

if __name__ == "__main__":
    test_categorical_conversion()

