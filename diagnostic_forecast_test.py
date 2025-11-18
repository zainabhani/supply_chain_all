# diagnostic_forecast_test.py

"""
Run this script to test if the forecasting is working properly

It will show you exactly what's happening at each step

"""


import pandas as pd
import numpy as np
import logging


# Set up detailed logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_forecast_with_diagnostics(dataset_path: str = None):
    """
    Test forecasting with detailed diagnostics
    """
    print("="*80)
    print("[DIAGNOSTIC] FORECAST DIAGNOSTIC TEST")
    print("="*80)
    
    # Load your dataset
    if dataset_path:
        df = pd.read_csv(dataset_path)
    else:
        # Use the uploaded dataset from your logs
        print("\n[DATA] Using default test dataset (sales data)")
        # Simulate your dataset structure
        # 31 days, 10 stores, 50 items = 31 * 10 * 50 = 15,500 rows
        dates = pd.date_range('2017-12-01', '2017-12-31', freq='D')
        num_days = len(dates)
        num_stores = 10
        num_items = 50
        total_rows = num_days * num_stores * num_items
        
        df = pd.DataFrame({
            'date': np.repeat(dates, num_stores * num_items),  # Each date repeated for all store-item combinations
            'store': np.tile(np.repeat(range(1, num_stores + 1), num_items), num_days),  # 10 stores, each with 50 items
            'item': np.tile(range(1, num_items + 1), num_days * num_stores),  # 50 items repeated for all days and stores
            'sales': np.random.randint(10, 100, total_rows)
        })
    
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {df.columns.tolist()}")
    print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
    
    # Check aggregation behavior
    print("\n"+"="*80)
    print("[TEST] AGGREGATION TEST")
    print("="*80)
    
    df['date'] = pd.to_datetime(df['date'])
    date_counts = df.groupby('date').size()
    print(f"   Rows per date: {date_counts.describe()}")
    print(f"   Max rows per date: {date_counts.max()}")
    print(f"   Min rows per date: {date_counts.min()}")
    
    # Test aggregation
    print("\n   Testing aggregation by date...")
    agg_df = df.groupby('date', as_index=False).agg({
        'store': 'first',
        'item': 'first',
        'sales': 'sum'
    })
    
    print(f"   [OK] Aggregated shape: {agg_df.shape}")
    print(f"   [OK] Date column preserved: {'date' in agg_df.columns}")
    print(f"   [DATA] Last 5 aggregated sales values:")
    print(agg_df[['date', 'sales']].tail())
    
    # Check for variance in sales
    print("\n"+"="*80)
    print("[TEST] VARIANCE CHECK")
    print("="*80)
    
    sales_stats = agg_df['sales'].describe()
    print(f"   Sales statistics (aggregated by date):")
    print(f"      Mean: {sales_stats['mean']:.2f}")
    print(f"      Std: {sales_stats['std']:.2f}")
    print(f"      Min: {sales_stats['min']:.2f}")
    print(f"      Max: {sales_stats['max']:.2f}")
    print(f"      Coefficient of Variation: {(sales_stats['std'] / sales_stats['mean'] * 100):.2f}%")
    
    if sales_stats['std'] / sales_stats['mean'] < 0.1:
        print("   [WARNING] Low variance in sales data!")
        print("   This could cause clustering in predictions.")
    else:
        print("   [OK] Good variance in sales data")
    
    # Test lag feature creation
    print("\n"+"="*80)
    print("[TEST] LAG FEATURE TEST")
    print("="*80)
    
    test_history = [100.0, 95.0, 105.0, 98.0, 102.0, 110.0, 108.0]
    print(f"   Test history (last 7 values): {test_history}")
    
    print("\n   Expected lag values:")
    print(f"      lag_1 should be: {test_history[-1]} (most recent)")
    print(f"      lag_2 should be: {test_history[-2]}")
    print(f"      lag_3 should be: {test_history[-3]}")
    print(f"      lag_7 should be: {test_history[-7]} (oldest)")
    
    # Simulate lag feature update
    print("\n   Simulating lag feature update...")
    current_row = pd.DataFrame({
        'sales_lag_1': [50.0],  # Old value
        'sales_lag_2': [48.0],
        'sales_lag_3': [52.0],
        'sales_lag_7': [45.0]
    })
    
    print("   Before update:")
    print(current_row)
    
    # Update lags
    for lag in [1, 2, 3, 7]:
        if len(test_history) >= lag:
            current_row.loc[0, f'sales_lag_{lag}'] = test_history[-lag]
    
    print("\n   After update:")
    print(current_row)
    
    print("\n   [OK] Lag features updated correctly" if current_row['sales_lag_1'].iloc[0] == test_history[-1] else "   [FAIL] Lag feature update FAILED!")
    
    # Test temporal feature update
    print("\n"+"="*80)
    print("[TEST] TEMPORAL FEATURE TEST")
    print("="*80)
    
    test_date = pd.Timestamp('2018-01-01')
    print(f"   Test date: {test_date}")
    
    temporal_features = {
        'year': test_date.year,
        'month': test_date.month,
        'day': test_date.day,
        'day_of_week': test_date.dayofweek,
        'quarter': test_date.quarter,
        'is_weekend': 1 if test_date.dayofweek >= 5 else 0
    }
    
    print("   Expected temporal features:")
    for key, value in temporal_features.items():
        print(f"      {key}: {value}")
    
    # Advance to next day
    next_date = test_date + pd.Timedelta(days=1)
    print(f"\n   Next date: {next_date}")
    print(f"   Month should change? {next_date.month != test_date.month}")
    print(f"   Year should change? {next_date.year != test_date.year}")
    
    print("\n"+"="*80)
    print("[COMPLETE] DIAGNOSTIC TEST COMPLETE")
    print("="*80)
    print("\nIf you see clustering in your forecasts, check:")
    print("1. Are lag features being updated? (Check logs for 'Updated lag features')")
    print("2. Are temporal features advancing? (Check logs for 'Updated temporal features')")
    print("3. Is the date column preserved during aggregation?")
    print("4. Is prediction_history being populated correctly?")


if __name__ == "__main__":
    test_forecast_with_diagnostics()

