# test_lightgbm_features.py
"""
Quick diagnostic to identify LightGBM feature mismatch
Run this to see EXACTLY what's wrong
"""

import pandas as pd
import json
import joblib
import lightgbm as lgb
from pathlib import Path

# Paths
MODEL_PATH = "models/forecasting/lightgbm/monthly_sales_forecaster/monthly_shop_sales_predictor.pkl"
SCHEMA_PATH = "models/forecasting/lightgbm/monthly_sales_forecaster/monthly_shop_sales_predictor_feature_schema.json"

print("="*80)
print("🔍 LIGHTGBM FEATURE DIAGNOSTIC")
print("="*80)

# 1. Load model
print("\n1️⃣ Loading LightGBM model...")
try:
    # Load model - try joblib first (scikit-learn wrapper), then native LightGBM
    model = None
    try:
        model = joblib.load(MODEL_PATH)
        print(f"   ✅ Model loaded with joblib (likely scikit-learn wrapper)")
        
        # Extract feature names - check multiple possible locations
        expected_features = []
        
        # Check scikit-learn wrapper (most common)
        if hasattr(model, 'feature_names_in_'):
            expected_features = list(model.feature_names_in_)
            print(f"   Found features via feature_names_in_ (scikit-learn)")
        elif hasattr(model, 'booster_') and hasattr(model.booster_, 'feature_name'):
            # LGBMRegressor/LGBMClassifier have booster_ attribute
            expected_features = model.booster_.feature_name()
            print(f"   Found features via booster_.feature_name() (LightGBM wrapper)")
        elif hasattr(model, 'feature_name_'):
            # Native LightGBM Booster (less common in pickle files)
            expected_features = model.feature_name_
            print(f"   Found features via feature_name_ (native LightGBM)")
        elif hasattr(model, 'feature_names_'):
            # Alternative attribute name
            expected_features = model.feature_names_
            print(f"   Found features via feature_names_")
        else:
            print("   ⚠️ Could not extract feature names from model")
            print(f"   Model type: {type(model)}")
            print(f"   Model class: {model.__class__.__name__}")
            print(f"   Available attributes: {[attr for attr in dir(model) if 'feature' in attr.lower() or 'name' in attr.lower()][:15]}")
            expected_features = []
            
    except Exception as joblib_error:
        # Fallback: try native LightGBM Booster format
        try:
            model = lgb.Booster(model_file=MODEL_PATH)
            expected_features = model.feature_name()
            print(f"   ✅ Model loaded with native LightGBM Booster")
        except Exception as lgb_error:
            print(f"   ❌ Failed to load with joblib: {joblib_error}")
            print(f"   ❌ Failed to load with LightGBM Booster: {lgb_error}")
            raise joblib_error  # Raise the original error
    
    if not expected_features:
        print(f"   ⚠️ No feature names found, checking model type...")
        print(f"   Model type: {type(model)}")
        print(f"   Model attributes: {[attr for attr in dir(model) if not attr.startswith('_')][:20]}")
    
    print(f"   ✅ Model loaded: {len(expected_features)} features expected")
except Exception as e:
    print(f"   ❌ Failed to load model: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 2. Load schema
print("\n2️⃣ Loading feature schema...")
try:
    with open(SCHEMA_PATH, 'r') as f:
        schema = json.load(f)
    
    categorical_features = schema.get('categorical_features', [])
    print(f"   ✅ Schema loaded: {len(categorical_features)} categorical features")
    print(f"   Categorical: {categorical_features}")
except Exception as e:
    print(f"   ⚠️ No schema found: {e}")
    categorical_features = []

# 3. Show expected features
print(f"\n3️⃣ Expected Features ({len(expected_features)}):")
print("   " + "-"*76)
for i, feat in enumerate(expected_features, 1):
    is_cat = "🏷️" if feat in categorical_features else "🔢"
    print(f"   {i:2d}. {is_cat} {feat}")

# 4. Simulate your test data
print("\n4️⃣ Simulating test data (what feature_engineering creates)...")
test_features = [
    'date', 'shop_id', 'sales', 'day_of_week', 'month', 'year',
    'sales_lag_1', 'sales_lag_7', 'roll_mean_7', 'roll_std_7',
    'quarter', 'month_sin', 'month_cos', 'is_q4', 'is_year_end', 'is_year_start',
    'monthly_sales_lag_1', 'monthly_sales_lag_2', 'monthly_sales_lag_3',
    'monthly_sales_lag_6', 'monthly_sales_lag_12',
    'yoy_growth', 'roll_mean_3', 'roll_std_3', 'roll_mean_6', 'roll_std_6',
    'roll_mean_12', 'roll_std_12',
    'shop_avg_monthly', 'shop_std_monthly',
    'expanding_mean', 'expanding_std',
    'monthly_trend_3m', 'sales_momentum'
]

print(f"   Created {len(test_features)} features")

# 5. Compare
print("\n5️⃣ Feature Comparison:")
print("   " + "-"*76)

missing_in_test = [f for f in expected_features if f not in test_features]
extra_in_test = [f for f in test_features if f not in expected_features]

if missing_in_test:
    print(f"\n   ❌ MISSING FEATURES ({len(missing_in_test)}):")
    for feat in missing_in_test:
        is_cat = "🏷️" if feat in categorical_features else "🔢"
        print(f"      {is_cat} {feat}")
else:
    print("\n   ✅ No missing features!")

if extra_in_test:
    print(f"\n   ⚠️ EXTRA FEATURES ({len(extra_in_test)}):")
    for feat in extra_in_test:
        print(f"      🔹 {feat}")
else:
    print("\n   ✅ No extra features!")

# 6. The actual issue from your logs
print("\n6️⃣ Reproducing your error:")
print("   " + "-"*76)
print("   Your error: 'The number of features in data (6) is not the same as'")
print("               'it was in training data (32)'")
print()
print("   This means only categorical features were passed:")
print(f"   Categorical features count: {len(categorical_features)}")
print(f"   Your error count: 6")
print()
if len(categorical_features) == 6:
    print("   ✅ CONFIRMED: Only categorical features reached the model!")
    print("   🔧 FIX: LightGBM executor is dropping all non-categorical columns")
else:
    print(f"   ⚠️ Mismatch: Expected 6 but schema has {len(categorical_features)}")

# 7. Solution
print("\n7️⃣ SOLUTION:")
print("   " + "-"*76)
print("   The fix is in lightgbm_executor.py:")
print()
print("   WRONG (current code):")
print("   ```python")
print("   # This creates NEW dataframe with ONLY categorical columns")
print("   preprocessed_ordered = data[categorical_features].copy()")
print("   ```")
print()
print("   CORRECT (fixed code):")
print("   ```python")
print("   # Convert categorical columns IN PLACE, keep ALL columns")
print("   for cat_col in categorical_features:")
print("       data[cat_col] = data[cat_col].astype('category')")
print("   ")
print("   # Then reorder ALL columns to match training")
print("   expected_features = self.model.feature_name()")
print("   preprocessed_ordered = data[expected_features].copy()")
print("   ```")

print("\n" + "="*80)
print("🎯 ACTION ITEMS:")
print("="*80)
print("1. Replace lightgbm_executor.py with the fixed version from artifact")
print("2. Update _prepare_monthly_shop_sales_features() with missing features")
print("3. Re-run your test")
print("="*80 + "\n")