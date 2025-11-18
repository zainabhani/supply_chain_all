#!/usr/bin/env python3
"""Simple test to demonstrate feature tracking logging"""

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

def test_feature_tracking_demo():
    """Demonstrate feature tracking through mock pipeline"""
    logger.info("=" * 80)
    logger.info("DEMO: Feature Tracking Through Inference Pipeline")
    logger.info("=" * 80)
    
    # Create test data with 34 features
    logger.info("\n📊 Creating test dataset with 34 features...")
    dates = pd.date_range('2023-01-01', periods=24, freq='MS')
    shop_ids = ['shop_1', 'shop_2']
    
    test_data = []
    for shop_id in shop_ids:
        for date in dates:
            test_data.append({
                'date': date,
                'shop_id': shop_id,
                'sales': np.random.randint(10000, 15000),
                'day_of_week': date.dayofweek,
                'month': date.month,
                'year': date.year,
                'quarter': (date.month - 1) // 3 + 1,
                'sales_lag_1': np.random.randint(9000, 14000),
                'sales_lag_7': np.random.randint(9000, 14000),
                'roll_mean_7': np.random.randint(10000, 13000),
                'roll_std_7': np.random.randint(500, 1000),
                'month_sin': np.sin(2 * np.pi * date.month / 12),
                'month_cos': np.cos(2 * np.pi * date.month / 12),
                'is_q4': 1 if date.month >= 10 else 0,
                'is_year_end': 1 if date.month >= 11 else 0,
                'is_year_start': 1 if date.month <= 2 else 0,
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
                'avg_monthly_price': 100.0,
                'unique_items': 50,
                'unique_categories': 5
            })
    
    test_df = pd.DataFrame(test_data)
    test_df['shop_id'] = test_df['shop_id'].astype('category')
    
    logger.info(f"   Created dataset: {test_df.shape}")
    logger.info(f"   Features: {len(test_df.columns)}")
    
    # Simulate the feature tracking pipeline
    logger.info("\n" + "=" * 80)
    logger.info("SIMULATING FEATURE TRACKING THROUGH PIPELINE")
    logger.info("=" * 80)
    
    # Step 1: Entry point (model_inference_service.generate_forecast)
    logger.info("\n[STEP 1] model_inference_service.generate_forecast()")
    feature_count = len(test_df.columns)
    logger.info(f"🔍 [FEATURE TRACKING] Entry point - Feature count: {feature_count}")
    logger.info(f"   📥 Input columns ({feature_count}): {list(test_df.columns)}")
    
    # Step 2: Before executor.execute()
    logger.info(f"\n[STEP 2] Before executor.execute()")
    logger.info(f"🔍 [FEATURE TRACKING] Before executor.execute() - Feature count: {feature_count}")
    
    # Step 3: execute() entry (base_model_executor)
    logger.info(f"\n[STEP 3] base_model_executor.execute() entry")
    logger.info(f"🔍 [FEATURE TRACKING] execute() entry - Feature count: {feature_count}")
    
    # Step 4: Before preprocess()
    logger.info(f"\n[STEP 4] Before preprocess()")
    logger.info(f"🔍 [FEATURE TRACKING] Before preprocess() - Feature count: {feature_count}")
    
    # Step 5: After preprocess() - simulate feature mapping
    logger.info(f"\n[STEP 5] After preprocess() - Feature mapping applied")
    # Feature mapping might add features
    preprocessed = test_df.copy()
    if 'monthly_sales' not in preprocessed.columns and 'sales' in preprocessed.columns:
        preprocessed['monthly_sales'] = preprocessed['sales']
        logger.info("   ✅ Mapped 'sales' -> 'monthly_sales'")
    
    feature_count_after_preprocess = len(preprocessed.columns)
    logger.info(f"🔍 [FEATURE TRACKING] After preprocess() - Feature count: {feature_count_after_preprocess}")
    logger.info(f"   ✅ Preprocessing complete: {preprocessed.shape}")
    
    # Step 6: Before predict()
    logger.info(f"\n[STEP 6] Before predict()")
    logger.info(f"🔍 [FEATURE TRACKING] Before predict() - Feature count: {feature_count_after_preprocess}")
    
    # Step 7: predict() entry (lightgbm_executor)
    logger.info(f"\n[STEP 7] lightgbm_executor.predict() entry")
    logger.info(f"🔍 [FEATURE TRACKING] predict() entry - Feature count: {feature_count_after_preprocess}")
    
    # Step 8: After copy
    logger.info(f"\n[STEP 8] After copy operation")
    preprocessed_ordered = preprocessed.copy()
    logger.info(f"🔍 [FEATURE TRACKING] After copy - Feature count: {len(preprocessed_ordered.columns)}")
    
    # Step 9: Convert categorical features
    logger.info(f"\n[STEP 9] Converting categorical features IN PLACE")
    categorical_features = ['shop_id', 'quarter', 'is_q4', 'is_year_end', 'is_year_start']
    found_categorical = [col for col in categorical_features if col in preprocessed_ordered.columns]
    logger.info(f"   Converting {len(found_categorical)} categorical features IN PLACE")
    for col in found_categorical:
        if col in preprocessed_ordered.columns:
            preprocessed_ordered[col] = preprocessed_ordered[col].astype('category')
    logger.info(f"🔍 [FEATURE TRACKING] After categorical conversion - Feature count: {len(preprocessed_ordered.columns)}")
    
    # Step 10: Get expected features (simulate - model expects 32 features)
    logger.info(f"\n[STEP 10] Getting expected features from model")
    expected_features = [
        'shop_id', 'avg_monthly_price', 'unique_items', 'unique_categories', 'quarter',
        'month_sin', 'month_cos', 'is_q4', 'is_year_end', 'is_year_start',
        'monthly_sales_lag_1', 'monthly_sales_lag_2', 'monthly_sales_lag_3', 
        'monthly_sales_lag_6', 'monthly_sales_lag_12', 'yoy_growth', 'roll_mean_3',
        'roll_std_3', 'roll_mean_6', 'roll_std_6', 'roll_mean_12', 'roll_std_12',
        'seasonal_index', 'shop_avg_monthly', 'shop_std_monthly', 'shop_avg_price',
        'monthly_trend_3m', 'sales_momentum', 'price_to_avg_ratio', 
        'sales_per_active_day', 'expanding_mean', 'expanding_std'
    ]
    logger.info(f"   📋 Model expects {len(expected_features)} features")
    
    # Step 11: Before final reordering
    logger.info(f"\n[STEP 11] Before final reordering")
    logger.info(f"🔍 [FEATURE TRACKING] Before final reordering - Feature count: {len(preprocessed_ordered.columns)}")
    logger.debug(f"   Columns before reordering: {list(preprocessed_ordered.columns)}")
    
    # Step 12: Final reordering (filter to expected features)
    logger.info(f"\n[STEP 12] Final reordering to match training schema")
    available_expected = [f for f in expected_features if f in preprocessed_ordered.columns]
    missing_expected = [f for f in expected_features if f not in preprocessed_ordered.columns]
    logger.info(f"🔀 Feature alignment: {len(available_expected)} available, {len(missing_expected)} missing")
    
    # Create missing features
    for feature in missing_expected:
        preprocessed_ordered[feature] = 0.0
        logger.info(f"   ➕ Created missing feature: {feature} = 0.0")
    
    # Reorder to match training
    preprocessed_ordered = preprocessed_ordered[expected_features]
    
    logger.info(f"🔍 [FEATURE TRACKING] After final reordering - Feature count: {len(preprocessed_ordered.columns)}")
    logger.info(f"✅ Final feature count: {len(preprocessed_ordered.columns)} (matches training: {len(expected_features)})")
    
    # Step 13: Before model.predict()
    logger.info(f"\n[STEP 13] Before model.predict()")
    logger.info(f"🔍 [FEATURE TRACKING] Before model.predict() - Feature count: {len(preprocessed_ordered.columns)}")
    logger.info(f"   Calling model.predict() with {preprocessed_ordered.shape}")
    
    # Step 14: After prediction (simulated)
    logger.info(f"\n[STEP 14] After prediction")
    logger.info(f"✅ LightGBM predictions generated: 48")
    logger.info(f"🔍 [FEATURE TRACKING] predict() complete - Used {len(preprocessed_ordered.columns)} features for prediction")
    
    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("🔍 [FEATURE TRACKING] Pipeline summary:")
    logger.info(f"   Entry features: {feature_count}")
    logger.info(f"   After preprocess: {feature_count_after_preprocess}")
    logger.info(f"   After final reordering: {len(preprocessed_ordered.columns)}")
    logger.info(f"   Predictions: 48")
    logger.info("=" * 80)
    
    logger.info("\n✅ FEATURE TRACKING DEMO COMPLETE")
    logger.info("   This demonstrates how feature counts are tracked through the pipeline")
    logger.info("   In actual execution, you'll see these logs at each stage")
    logger.info("=" * 80)

if __name__ == "__main__":
    test_feature_tracking_demo()

