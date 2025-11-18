# Rule Engine - Archived Models Documentation

## Overview

This document tracks models that have been archived and their references in rule engine YAML files.

## Archived Models

### LSTM Daily TotalRevenue Forecaster

**Status:** ARCHIVED (2025-11-16)

**Database Status:**
- Model ID: 7
- Model Name: "LSTM Daily TotalRevenue Forecaster"
- `is_active`: 0 (inactive)
- Model Path: `models/forecasting/lstm/lstm_totalrevenue_v1.h5`

**Executor Status:**
- Executor archived: `archive/executors/deprecated/lstm_executor_2025-11-16.py`
- Not imported in `app/services/inference/__init__.py`
- `ModelType.LSTM` commented out in `base_model_executor.py`

**Rule Engine Changes:**

1. **model_selection_rules.yaml:**
   - Rule `lstm_transaction_revenue_forecasting` is commented out (lines 167-202)
   - Comment updated: "LSTM ARCHIVED: LSTM executor moved to archive/executors/deprecated/ and model marked inactive in database"
   - Model characteristics section for LSTM is commented out (lines 412-417)
   - Comment updated: "LSTM ARCHIVED: LSTM support removed - executor archived"

2. **rule_engine.py:**
   - LSTM aliases commented out in `_resolve_model_name()` method (lines 1073-1076)
   - Comment updated: "ARCHIVED: LSTM executor moved to archive/executors/deprecated/"

## Active Models Referenced in Rules

All rules currently reference only active models:

1. ✅ **Monthly_Shop_Sales_Forecaster_CatBoost** (CatBoost)
2. ✅ **Superstore_Weekly_Sales_Forecaster** (Sklearn/HistGradientBoosting)
3. ✅ **Monthly_Shop_Sales_Forecaster** (LightGBM)
4. ✅ **Daily_Shop_Sales_Forecaster** (LightGBM)
5. ✅ **XGBoost Multi-Location NumberOfPieces Forecaster** (XGBoost)
6. ✅ **Supply_Chain_Prophet_Forecaster** (Prophet)

## Verification

To verify all rules reference active models:

```bash
# Extract all model names from rules
grep -E "model_name = " app/knowledge_base/rule_layer/model_selection_rules.yaml

# Check database for active models
python scripts/update_archived_models.py
```

## Restoration

If LSTM support is restored in the future:

1. Uncomment LSTM rules in `model_selection_rules.yaml`
2. Uncomment LSTM aliases in `rule_engine.py`
3. Restore executor from archive
4. Re-enable `ModelType.LSTM` in `base_model_executor.py`
5. Set `is_active = 1` in database for model_id 7
6. Test with LSTM model files

## Date

Last Updated: 2025-11-16

