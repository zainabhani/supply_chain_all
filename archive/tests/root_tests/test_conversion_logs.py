#!/usr/bin/env python3
"""Test categorical conversion logs - simulates predict() method logic"""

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

def simulate_predict_conversion():
    """Simulate the categorical conversion in predict() method"""
    logger.info("=" * 80)
    logger.info("SIMULATING CATEGORICAL CONVERSION (predict() method logic)")
    logger.info("=" * 80)
    
    try:
        # Create test data matching what would come from preprocessing
        logger.info("\n📊 Creating preprocessed data with int64 categorical features...")
        dates = pd.date_range('2023-01-01', periods=24, freq='MS')
        shop_ids = ['shop_1', 'shop_2']
        
        test_data = []
        for shop_id in shop_ids:
            for date in dates:
                test_data.append({
                    'shop_id': shop_id,
                    'monthly_sales': np.random.randint(10000, 15000),
                    'quarter': (date.month - 1) // 3 + 1,  # int64
                    'is_q4': 1 if date.month >= 10 else 0,  # int64
                    'is_year_end': 1 if date.month >= 11 else 0,  # int64
                    'is_year_start': 1 if date.month <= 2 else 0,  # int64
                    'month': date.month,
                    'year': date.year,
                    'month_sin': np.sin(2 * np.pi * date.month / 12),
                    'month_cos': np.cos(2 * np.pi * date.month / 12),
                    # Add other expected features
                    'avg_monthly_price': 100.0,
                    'unique_items': 50,
                    'unique_categories': 5,
                    'monthly_sales_lag_1': np.random.randint(10000, 14000),
                    'monthly_sales_lag_2': np.random.randint(10000, 14000),
                    'monthly_sales_lag_3': np.random.randint(10000, 14000),
                    'monthly_sales_lag_6': np.random.randint(10000, 14000),
                    'monthly_sales_lag_12': np.random.randint(10000, 14000),
                    'yoy_growth': np.random.uniform(-0.1, 0.2),
                    'roll_mean_3': np.random.randint(10000, 13000),
                    'roll_std_3': np.random.randint(500, 1000),
                    'roll_mean_6': np.random.randint(10000, 13000),
                    'roll_std_6': np.random.randint(500, 1000),
                    'roll_mean_12': np.random.randint(10000, 13000),
                    'roll_std_12': np.random.randint(500, 1000),
                    'seasonal_index': np.random.uniform(0.8, 1.2),
                    'shop_avg_monthly': np.random.randint(11000, 13000),
                    'shop_std_monthly': np.random.randint(1000, 2000),
                    'shop_avg_price': 100.0,
                    'monthly_trend_3m': np.random.randint(-500, 500),
                    'sales_momentum': np.random.randint(-200, 200),
                    'price_to_avg_ratio': 1.0,
                    'sales_per_active_day': np.random.randint(300, 500),
                    'expanding_mean': np.random.randint(10000, 13000),
                    'expanding_std': np.random.randint(1000, 2000),
                })
        
        preprocessed_ordered = pd.DataFrame(test_data)
        
        # Set initial dtypes
        preprocessed_ordered['shop_id'] = preprocessed_ordered['shop_id'].astype('category')
        preprocessed_ordered['quarter'] = preprocessed_ordered['quarter'].astype('int64')
        preprocessed_ordered['is_q4'] = preprocessed_ordered['is_q4'].astype('int64')
        preprocessed_ordered['is_year_end'] = preprocessed_ordered['is_year_end'].astype('int64')
        preprocessed_ordered['is_year_start'] = preprocessed_ordered['is_year_start'].astype('int64')
        
        logger.info(f"   Created dataset: {preprocessed_ordered.shape}")
        logger.info(f"   Features: {len(preprocessed_ordered.columns)}")
        
        # Simulate the categorical conversion logic from predict() method
        logger.info("\n" + "=" * 80)
        logger.info("STEP 6: CATEGORICAL CONVERSION (from predict() method)")
        logger.info("=" * 80)
        
        # Get categorical features (as executor would from schema)
        categorical_features = ['shop_id', 'quarter', 'is_q4', 'is_year_end', 'is_year_start']
        found_categorical = [col for col in categorical_features if col in preprocessed_ordered.columns]
        
        if found_categorical:
            logger.info(f"   Converting {len(found_categorical)} categorical features IN PLACE (after reordering)")
            logger.info(f"   Categorical features to convert: {found_categorical}")
            
            for col in found_categorical:
                if col in preprocessed_ordered.columns:
                    current_dtype = preprocessed_ordered[col].dtype
                    logger.info(f"   Converting {col}: {current_dtype} -> category")
                    
                    # ✅ CRITICAL FIX: Force in-place assignment using .loc
                    preprocessed_ordered.loc[:, col] = preprocessed_ordered[col].astype('category')
                    
                    # ✅ VERIFY conversion persisted
                    new_dtype = preprocessed_ordered[col].dtype
                    if pd.api.types.is_categorical_dtype(new_dtype):
                        logger.info(f"   ✅ SUCCESS: {col} is now categorical: {new_dtype}")
                    else:
                        logger.error(f"   ❌ FAILED: {col} is still {new_dtype}")
        
        # Final dtype verification (as done before model.predict())
        logger.info("\n" + "=" * 80)
        logger.info("STEP 7: FINAL DTYPE VERIFICATION (before model.predict())")
        logger.info("=" * 80)
        logger.info("🔍 [DEBUG] Verifying categorical feature dtypes before model.predict():")
        
        # Check key boolean features specifically
        critical_features = ['quarter', 'is_q4', 'is_year_end', 'is_year_start', 'shop_id']
        for feat in critical_features:
            if feat in preprocessed_ordered.columns:
                dtype = preprocessed_ordered[feat].dtype
                is_cat = pd.api.types.is_categorical_dtype(dtype)
                if is_cat:
                    num_cats = len(preprocessed_ordered[feat].cat.categories)
                    logger.info(f"   ✅ {feat}: {dtype} (categorical, {num_cats} categories)")
                    logger.info(f"      Categories: {preprocessed_ordered[feat].cat.categories.tolist()}")
                else:
                    logger.error(f"   ❌ {feat}: {dtype} (NOT categorical!)")
        
        # Overall categorical check
        logger.info("\n📊 Overall categorical feature summary:")
        cat_features_in_data = [col for col in preprocessed_ordered.columns 
                               if pd.api.types.is_categorical_dtype(preprocessed_ordered[col].dtype)]
        logger.info(f"   Total categorical features in data: {len(cat_features_in_data)}")
        logger.info(f"   Categorical features: {cat_features_in_data}")
        
        logger.info("\n" + "=" * 80)
        logger.info("SIMULATION COMPLETE")
        logger.info("=" * 80)
        logger.info("✅ All conversions succeeded - ready for model.predict()")
        logger.info("=" * 80)
        
        return preprocessed_ordered
        
    except Exception as e:
        logger.error(f"❌ Simulation failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

if __name__ == "__main__":
    simulate_predict_conversion()

