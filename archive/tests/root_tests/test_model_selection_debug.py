#!/usr/bin/env python3
"""Test forecast to capture model selection debug logs"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import logging
import pandas as pd
import numpy as np
from datetime import datetime

# Configure logging to see all INFO level logs
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

def create_lightgbm_test_dataset():
    """
    Create a test dataset that matches LightGBM model's basic requirements:
    1. Basic data: date, shop_id, sales
    2. Basic temporal features: day_of_week, month, year
    3. Minimal lag features: sales_lag_1, sales_lag_7
    4. Basic rolling stats: roll_mean_7, roll_std_7
    5. Keep shop_id as categorical
    """
    # Create base data: 24 months of data for 2 shops
    dates = pd.date_range('2023-01-01', periods=24, freq='MS')  # 24 months
    
    # Create data for multiple shops
    shop_ids = ['shop_1', 'shop_2']
    all_data = []
    
    # Set seed once for reproducibility, but vary by shop
    np.random.seed(42)
    
    for idx, shop_id in enumerate(shop_ids):
        # Generate sales data with some trend and seasonality
        # Vary base sales and trend per shop
        base_sales = 10000 + idx * 2000
        trend = np.linspace(0, 2000 + idx * 500, 24)
        seasonality = 500 * np.sin(2 * np.pi * np.arange(24) / 12)  # Annual seasonality
        noise = np.random.normal(0, 200, 24)
        sales = base_sales + trend + seasonality + noise
        sales = np.maximum(sales, 1000)  # Ensure positive values
        
        shop_data = pd.DataFrame({
            'date': dates,
            'shop_id': shop_id,
            'sales': sales
        })
        all_data.append(shop_data)
    
    # Combine all shops
    test_data = pd.concat(all_data, ignore_index=True)
    
    # Sort by shop_id and date (important for lag and rolling calculations)
    test_data = test_data.sort_values(['shop_id', 'date']).reset_index(drop=True)
    
    # 1. Add basic temporal features
    test_data['day_of_week'] = test_data['date'].dt.dayofweek
    test_data['month'] = test_data['date'].dt.month
    test_data['year'] = test_data['date'].dt.year
    
    # 2. Add minimal lag features (calculated per shop)
    test_data['sales_lag_1'] = test_data.groupby('shop_id')['sales'].shift(1)
    test_data['sales_lag_7'] = test_data.groupby('shop_id')['sales'].shift(7)
    
    # 3. Add basic rolling statistics (calculated per shop)
    test_data['roll_mean_7'] = test_data.groupby('shop_id')['sales'].transform(
        lambda x: x.rolling(window=7, min_periods=1).mean().shift(1)
    )
    test_data['roll_std_7'] = test_data.groupby('shop_id')['sales'].transform(
        lambda x: x.rolling(window=7, min_periods=1).std().shift(1)
    )
    
    # 4. Keep shop_id as categorical
    test_data['shop_id'] = test_data['shop_id'].astype('category')
    
    # Fill NaN values from lag and rolling features (first few rows)
    numeric_cols = ['sales_lag_1', 'sales_lag_7', 'roll_mean_7', 'roll_std_7']
    test_data[numeric_cols] = test_data[numeric_cols].fillna(0)
    
    return test_data

def test_forecast_with_debug():
    """Run a forecast and capture model selection logs"""
    logger.info("=" * 80)
    logger.info("TEST: Forecast with Model Selection Debug Logging")
    logger.info("=" * 80)
    
    try:
        from app.services.knowledge_base_services.core.supply_chain_service import SupplyChainForecastingService
        
        # Create test dataset with shop-level monthly data and required features
        logger.info("\n📊 Creating test dataset with LightGBM-compatible features...")
        test_data = create_lightgbm_test_dataset()
        
        logger.info(f"   Dataset shape: {test_data.shape}")
        logger.info(f"   Columns: {list(test_data.columns)}")
        logger.info(f"   Date range: {test_data['date'].min()} to {test_data['date'].max()}")
        logger.info(f"   Shops: {test_data['shop_id'].unique()}")
        logger.info(f"   Feature summary:")
        logger.info(f"     - Temporal: day_of_week, month, year")
        logger.info(f"     - Lags: sales_lag_1, sales_lag_7")
        logger.info(f"     - Rolling: roll_mean_7, roll_std_7")
        logger.info(f"     - Categorical: shop_id")
        
        # Initialize service
        logger.info("\n🔧 Initializing SupplyChainForecastingService...")
        service = SupplyChainForecastingService()
        
        # Prepare dataset_info
        dataset_info = {
            'name': 'test_monthly_shop_sales',
            'columns': list(test_data.columns),
            'row_count': len(test_data),
            'data': test_data,
            'frequency': None,  # Let it be detected
            'granularity': None,  # Let it be detected
            'missing_percentage': 0.0,
            'description': 'Test monthly shop-level sales data'
        }
        
        # Add business context with frequency request
        business_context = {
            'source': 'test',
            'frequency': 'M',  # Request monthly
            'model_preference': None,
            'horizon_periods': 6
        }
        
        logger.info("\n🚀 Running forecast request...")
        logger.info("   This will trigger model selection with debug logging...")
        logger.info("=" * 80)
        
        # Run forecast - this will trigger model selection
        result = service.process_forecasting_request(
            dataset_info=dataset_info,
            forecast_horizon=6,
            business_context=business_context
        )
        
        logger.info("=" * 80)
        logger.info("\n📊 FORECAST RESULT:")
        logger.info(f"   Status: {result.get('status', 'unknown')}")
        
        if result.get('status') == 'success':
            logger.info("   ✅ Forecast completed successfully!")
            selected_model = result.get('selected_model', {})
            logger.info(f"   Selected Model: {selected_model.get('model_name', 'unknown')}")
            logger.info(f"   Forecast values: {len(result.get('forecast', {}).get('values', []))} points")
        else:
            logger.error(f"   ❌ Forecast failed: {result.get('error', 'unknown error')}")
        
        logger.info("\n" + "=" * 80)
        logger.info("TEST COMPLETE - Check logs above for 🎯 MODEL SELECTION debug output")
        logger.info("=" * 80)
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

if __name__ == "__main__":
    test_forecast_with_debug()

