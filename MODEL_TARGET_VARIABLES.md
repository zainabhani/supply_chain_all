# Model Target Variable Reference

This document summarizes what each trained model was actually designed to predict, based on their metadata files.

## Summary Table

| Model Name | Target Variable | Frequency | Confidence | Source | Metadata Location |
|------------|----------------|-----------|------------|--------|-------------------|
| **LSTM TotalRevenue Forecaster** | `TotalRevenue` | Daily | **HIGH** | `use_case_profile.target_variable` | `lstm_totalrevenue_rag_metadata.json` |
| **XGBoost NumberOfPieces Forecaster** | `NumberOfPieces` | Monthly | **HIGH** | `use_case_profile.target_variable` | `xgboost_numberofpieces_vrag_metadata.json` |
| **Prophet Forecaster** | `y` (daily order volume) | Daily | **MEDIUM** | `technical_specifications.input_requirements.required_columns` | `prophet_forecaster_rag_metadata.json` |
| **LightGBM Daily Sales Forecaster** | `sales` (daily) | Daily | **MEDIUM** | Inferred from `forecasting_type` | `daily_shop_sales_predictor_rag_metadata.json` |
| **LightGBM Monthly Sales Forecaster** | `sales` (monthly) | Monthly | **MEDIUM** | Inferred from `forecasting_type` | `monthly_shop_sales_predictor_rag_metadata.json` |
| **CatBoost Monthly Sales Forecaster** | `sales` (monthly) | Monthly | **MEDIUM** | Inferred from `forecasting_type` | `monthly_shop_sales_predictor_catboost_20251110_223524_metadata.json` |
| **HistGradientBoosting Weekly Sales** | `Sales` (weekly) | Weekly | **MEDIUM** | Inferred from `forecasting_type` | `superstore_weekly_sales_20251114_015623_metadata.json` |

**Note:** Confidence levels:
- **HIGH**: Explicit `target_variable` in `use_case_profile` (most reliable)
- **MEDIUM**: Inferred from context (forecasting_type, required_columns, or schema)
- **LOW**: Not found (should be added)

---

## Detailed Model Information

### 1. LSTM TotalRevenue Forecaster

**Metadata File:** `models/forecasting/lstm/lstm_totalrevenue_rag_metadata.json`

**Target Variable:** `TotalRevenue` ✅ **EXPLICIT**

```json
"use_case_profile": {
  "target_variable": "TotalRevenue",
  "forecasting_type": "daily_revenue_prediction",
  "forecast_frequency": "DAILY",
  "model_category": "supervised_single_output_regression",
  "granularity": "transaction_level"
}
```

**Training Details:**
- **Training Period:** 2020-01-01 to 2023-12-31 (4 years)
- **Test Period:** 2024-01-01 to 2024-12-31 (1 year)
- **Training Samples:** 91,948
- **Test Samples:** 22,851
- **Performance:** R² = 0.967 (train), 0.965 (test), MAPE = 11.39%
- **Target Transformation:** Log-transform applied (predictions need `np.exp()`)

**Key Features:**
- Customer, Location, BusinessType (categorical)
- OrderCount, temporal features (year, month, day, dayofweek, quarter)

**Schema File:** `models/forecasting/lstm/lstm_totalrevenue_input_schema.json`
```json
"target_variable": {
  "name": "TotalRevenue",
  "type": "numeric (float/integer)",
  "purpose": "prediction_target",
  "transformation": "log_transform_applied_internally"
}
```

---

### 2. XGBoost NumberOfPieces Forecaster

**Metadata File:** `models/forecasting/xgboost/xgboost_numberofpieces_vrag_metadata.json`

**Target Variable:** `NumberOfPieces` ✅ **EXPLICIT**

```json
"use_case_profile": {
  "target_variable": "NumberOfPieces",
  "forecasting_type": "monthly_pieces_prediction_per_location",
  "forecast_frequency": "MONTHLY",
  "model_category": "supervised_multi_location_regression",
  "granularity": "location_level_after_monthly_aggregation"
}
```

**Training Details:**
- **Model Type:** XGBoost with sklearn Pipeline
- **Frequency:** Monthly (after aggregation)
- **Performance:** R² = 0.88-0.94 (test), MAPE = 10-15%
- **Aggregation:** Groups by Customer + Location + BusinessType + YearMonth
- **Target Transformation:** None (raw values used)

**Key Features:**
- Customer, Location, BusinessType (categorical)
- TotalRevenue (exogenous feature)
- Lag features: lag_1, lag_3, lag_6
- Rolling statistics: roll_mean_3/6/12, roll_std_3/6/12
- Temporal: month, quarter, year

**Schema File:** `models/forecasting/xgboost/xgboost_numberofpieces_input_schema.json`
```json
"target_variable": {
  "name": "NumberOfPieces",
  "type": "integer",
  "purpose": "prediction_target",
  "transformation": "none_raw_values_used"
}
```

---

### 3. Prophet Forecaster

**Metadata File:** `models/forecasting/prophet/prophet_forecaster_rag_metadata.json`

**Target Variable:** `y` (daily order volume) ⚠️ **IMPLICIT**

```json
"use_case_profile": {
  "forecasting_type": "daily_order_volume",
  "target_entity": "total_daily_orders",
  "granularity": "daily_aggregate",
  "horizon": "multi_day"
}
```

**Training Details:**
- **Frequency:** Daily
- **Performance:** R² = 0.980, RMSE = 110.5, MAPE = 7.64%
- **Prophet Convention:** Uses `y` column for target (Prophet standard)

**Input Requirements:**
```json
"required_columns": ["ds", "y"],
"required_regressors": ["is_saturday", "is_sunday"],
"optional_regressors": ["unique_customers", "avg_revenue"]
```

**Note:** Prophet models use `y` as the standard target column name. The actual business metric is "daily order volume" or "total_daily_orders" based on `target_entity`.

---

### 4. LightGBM Monthly Sales Forecaster

**Metadata File:** `models/forecasting/lightgbm/monthly_sales_forecaster/monthly_shop_sales_predictor_rag_metadata.json`

**Target Variable:** Sales (monthly) ⚠️ **IMPLICIT**

```json
"use_case_profile": {
  "forecasting_type": "monthly_sales",
  "granularity": "shop_level",
  "horizon": "single_month",
  "target_entity": "individual_shops"
}
```

**Training Details:**
- **Frequency:** Monthly
- **Performance:** R² = 0.885, RMSE = 458.3, MAPE = 12.93%
- **Granularity:** Shop-level monthly sales

**Key Features:**
- Top feature importance: `sales_per_active_day`, `unique_items`, `monthly_sales_lag_1`
- Temporal lags: monthly_sales_lag_1/2/3/6/12
- Rolling stats: roll_mean_3/6/12, roll_std_3/6/12
- Derived: monthly_trend_3m, yoy_growth, seasonal_index

**Note:** Target variable name is inferred from context - likely `sales` or `monthly_sales` based on feature names.

---

### 5. LightGBM Daily Sales Forecaster

**Metadata File:** `models/forecasting/lightgbm/daily_sales_forecaster/daily_shop_sales_predictor_rag_metadata.json`

**Target Variable:** Sales (daily) ⚠️ **IMPLICIT**

```json
"use_case_profile": {
  "forecasting_type": "daily_sales",
  "granularity": "shop_level",
  "horizon": "single_day",
  "target_entity": "individual_shops"
}
```

**Training Details:**
- **Frequency:** Daily
- **Performance:** R² = 0.781, RMSE = 29.8, MAPE = 1.51%
- **Granularity:** Shop-level daily sales

**Key Features:**
- Top feature importance: `unique_items`, `items_per_transaction`, `unique_categories`
- Temporal lags: sales_lag_1/2/3/7/14/21/30
- Rolling stats: roll_mean_3/7/14/30/60, roll_std_3/7/14/30/60

**Note:** Target variable name is inferred from context - likely `sales` based on feature names.

---

### 6. CatBoost Monthly Sales Forecaster

**Metadata File:** `models/forecasting/catboost/monthly_shop_sales_predictor_catboost_20251110_223524_metadata.json`

**Target Variable:** Sales (monthly) ⚠️ **IMPLICIT**

```json
"use_case_profile": {
  "forecasting_type": "monthly_sales",
  "granularity": "shop_level",
  "horizon": "single_month",
  "target_entity": "individual_shops"
}
```

**Training Details:**
- **Frequency:** Monthly
- **Performance:** R² = 0.945, RMSE = 301.0, MAPE = 665.2% (likely outlier)
- **Granularity:** Shop-level monthly sales

**Key Features:**
- Top feature importance: `sales_per_active_day`, `seasonal_index`, `unique_items`, `monthly_sales_lag_12`

**Note:** Target variable name is inferred from context - likely `sales` or `monthly_sales`.

---

### 7. HistGradientBoosting Weekly Sales Forecaster

**Metadata File:** `models/forecasting/HistGradientBoostingRegressor/superstore_weekly_sales_20251114_015623_metadata.json`

**Target Variable:** Sales (weekly) ⚠️ **IMPLICIT**

```json
"use_case_profile": {
  "forecasting_type": "weekly_sales",
  "granularity": "category_region_segment_level",
  "horizon": "single_week",
  "target_entity": "product_categories_by_region_segment"
}
```

**Training Details:**
- **Frequency:** Weekly
- **Performance:** R² = 0.800, RMSE = 670.6, MAPE = 38.29%
- **Granularity:** Category-Region-Segment level weekly sales

**Key Features:**
- Temporal lags: sales_lag_1/2/4/8/13/52
- Seasonal: seasonal_index, yoy_growth

**Note:** Target variable name is inferred from context - likely `Sales` (capitalized, Superstore dataset convention).

---

## Key Findings

### ✅ Models with Explicit Target Variables

1. **LSTM TotalRevenue Forecaster** → `TotalRevenue` (explicit in metadata)
2. **XGBoost NumberOfPieces Forecaster** → `NumberOfPieces` (explicit in metadata)

### ⚠️ Models with Implicit Target Variables

These models don't have explicit `target_variable` in `use_case_profile`, but it can be inferred:

3. **Prophet Forecaster** → `y` (Prophet convention) or "daily order volume"
4. **LightGBM Monthly Sales** → `sales` or `monthly_sales` (inferred from context)
5. **LightGBM Daily Sales** → `sales` (inferred from context)
6. **CatBoost Monthly Sales** → `sales` or `monthly_sales` (inferred from context)
7. **HistGradientBoosting Weekly Sales** → `Sales` (inferred from Superstore convention)

---

## Metadata Storage Locations

### Primary Storage
1. **JSON Metadata Files:** `models/forecasting/{model_type}/{model_name}_rag_metadata.json`
   - Contains `use_case_profile.target_variable` (explicit target)
   - Contains `use_case_profile.forecasting_type` (context for inference)

2. **Schema Files:** `models/forecasting/{model_type}/{model_name}_input_schema.json`
   - Contains `target_variable` section with explicit target name
   - Documents target transformation (log, none, etc.)

### Database Storage
- **Table:** `ML_Models`
- **Column:** `target_variable` (stored as string)
- **Service:** `app/services/model_serving/model_registry_service.py`
  - Method: `_register_single_model()` extracts target from metadata
- **Service:** `app/services/knowledge_base_services/core/model_upload_service.py`
  - Method: `_add_model_to_database()` stores target_variable

### Code Extraction
- **Service:** `app/services/model_serving/smart_model_registry.py`
  - Method: `_extract_target_variable()` reads from:
    1. `metadata['use_case_profile']['target_variable']` (highest priority)
    2. `metadata['technical_specifications']['input_requirements']['required_columns']` (fallback)
    3. `schema['target_variable']` (fallback)

---

## Recommendations

### 1. Standardize Target Variable Storage
All models should have explicit `target_variable` in `use_case_profile`:
```json
"use_case_profile": {
  "target_variable": "TotalRevenue",  // Always include this
  ...
}
```

### 2. Update Implicit Models
Add explicit target variables to:
- Prophet Forecaster: Add `"target_variable": "y"` or `"daily_order_volume"`
- LightGBM models: Add `"target_variable": "sales"` or `"monthly_sales"`/`"daily_sales"`
- CatBoost: Add `"target_variable": "sales"` or `"monthly_sales"`
- HistGradientBoosting: Add `"target_variable": "Sales"`

### 3. Use Schema Files for Validation
Schema files (`*_input_schema.json`) should always include:
```json
"target_variable": {
  "name": "TotalRevenue",
  "type": "numeric",
  "purpose": "prediction_target",
  "transformation": "log_transform"
}
```

---

## How to Access Target Variable Information

### From Code:

```python
# 1. From metadata file
import json
with open('models/forecasting/lstm/lstm_totalrevenue_rag_metadata.json') as f:
    metadata = json.load(f)
target = metadata['use_case_profile']['target_variable']  # "TotalRevenue"

# 2. From schema file
with open('models/forecasting/lstm/lstm_totalrevenue_input_schema.json') as f:
    schema = json.load(f)
target = schema['target_variable']['name']  # "TotalRevenue"

# 3. From database
from app.repositories.model_repository import ModelRepository
repo = ModelRepository(db_connection)
models = repo.get_models_for_target('TotalRevenue')

# 4. From smart model registry
from app.services.model_serving.smart_model_registry import SmartModelDiscovery
discovery = SmartModelDiscovery(knowledge_base)
target = discovery._extract_target_variable(metadata, schema, frequency)
```

---

## Target Variable Priority (Current Implementation)

Based on `app/services/model_serving/smart_model_registry.py`:

1. ✅ **Highest Priority:** `metadata['use_case_profile']['target_variable']` (explicit training objective)
2. ✅ **Second Priority:** `metadata['technical_specifications']['input_requirements']['required_columns']` (check for target-like columns)
3. ✅ **Third Priority:** `schema['target_variable']` (from schema file)
4. ⚠️ **Fallback:** Frequency-based defaults (not recommended)

This matches the enhanced target detection logic we implemented earlier.

