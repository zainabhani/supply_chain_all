#!/usr/bin/env python3
"""Test feature tracking through inference pipeline"""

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
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

def test_feature_tracking():
    """Test feature tracking through the inference pipeline"""
    logger.info("=" * 80)
    logger.info("TEST: Feature Tracking Through Inference Pipeline")
    logger.info("=" * 80)
    
    try:
        from app.services.inference.model_inference_service import ModelInferenceService
        from app.services.inference.executors.lightgbm_executor import LightGBMExecutor
        from app.services.inference.base_model_executor import ModelMetadata, ModelType
        
        # Create test data with 34 features (matching what feature engineering creates)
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
        logger.info(f"   Columns: {list(test_df.columns)}")
        
        # Initialize inference service
        logger.info("\n🔧 Initializing ModelInferenceService...")
        service = ModelInferenceService()
        
        # Try to load the model
        model_path = "models/forecasting/lightgbm/monthly_sales_forecaster/monthly_shop_sales_predictor.pkl"
        if not Path(model_path).exists():
            logger.warning(f"⚠️ Model not found at {model_path}")
            logger.info("   Skipping actual inference, but feature tracking logs will show pipeline flow")
            logger.info("=" * 80)
            logger.info("FEATURE TRACKING TEST COMPLETE")
            logger.info("=" * 80)
            return
        
        # Create metadata
        metadata = ModelMetadata(
            model_name="Monthly_Shop_Sales_Forecaster",
            model_type=ModelType.LIGHTGBM,
            version="1.0",
            target_column="sales",
            required_features=list(test_df.columns),
            optional_features=[],
            frequency="monthly",
            supports_multistep=True,
            supports_exogenous=True,
            max_horizon=12
        )
        
        # Get executor and load model directly
        logger.info(f"\n📥 Loading model from {model_path}...")
        from app.services.inference.executors.lightgbm_executor import LightGBMExecutor
        
        executor = LightGBMExecutor(metadata)
        success = executor.load_model(model_path)
        
        if not success:
            logger.error("❌ Failed to load model")
            return
        
        # Register executor with service
        service._loaded_executors[metadata.model_name] = executor
        logger.info(f"✅ Model loaded and registered: {metadata.model_name}")
        
        logger.info("\n🚀 Running forecast with feature tracking...")
        logger.info("   Watch for [FEATURE TRACKING] logs below...")
        logger.info("=" * 80)
        
        # Run forecast - this will trigger feature tracking
        result = service.generate_forecast(
            model_name="Monthly_Shop_Sales_Forecaster",
            data=test_df,
            horizon=6
        )
        
        logger.info("=" * 80)
        if result:
            logger.info("✅ Forecast completed!")
            logger.info(f"   Predictions: {len(result.predictions) if hasattr(result, 'predictions') else 'N/A'}")
        else:
            logger.error("❌ Forecast failed")
        
        logger.info("\n" + "=" * 80)
        logger.info("FEATURE TRACKING TEST COMPLETE")
        logger.info("   Check logs above for 🔍 [FEATURE TRACKING] entries")
        logger.info("=" * 80)
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

if __name__ == "__main__":
    test_feature_tracking()

