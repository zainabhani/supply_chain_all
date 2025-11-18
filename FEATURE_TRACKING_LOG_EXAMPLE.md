# Feature Tracking Log Example

When you run the inference pipeline, you'll see feature tracking logs like this:

## Expected Log Output

```
2025-11-13 20:59:10 - app.services.inference.model_inference_service - INFO - 📊 Generating forecast: Monthly_Shop_Sales_Forecaster
2025-11-13 20:59:10 - app.services.inference.model_inference_service - INFO -    📥 Input data shape: (48, 34)
2025-11-13 20:59:10 - app.services.inference.model_inference_service - INFO - 🔍 [FEATURE TRACKING] Entry point - Feature count: 34
2025-11-13 20:59:10 - app.services.inference.model_inference_service - INFO -    📥 Input columns (34): ['date', 'shop_id', 'sales', 'day_of_week', ...]
2025-11-13 20:59:10 - app.services.inference.model_inference_service - INFO - 🔍 [FEATURE TRACKING] Before executor.execute() - Feature count: 34
2025-11-13 20:59:10 - app.services.inference.model_inference_service - INFO - 🚀 Calling executor.execute() with data shape: (48, 34), horizon: 6

2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO - 🚀 Executing Monthly_Shop_Sales_Forecaster for 6 periods
2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO - 🔍 [FEATURE TRACKING] execute() entry - Feature count: 34
2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO - 🔍 [FEATURE TRACKING] Before preprocess() - Feature count: 34

2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - 🔧 LightGBM preprocessing start
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - 🔀 Mapping features to training schema...
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO -    ✅ Feature mapping complete: 34 features
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO -    Processed shape: (48, 34)
2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO - 🔍 [FEATURE TRACKING] After preprocess() - Feature count: 34
2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO -    ✅ Preprocessing complete: (48, 34)
2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO - 🔍 [FEATURE TRACKING] Before predict() - Feature count: 34

2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - 🤖 LightGBM predicting 6 periods for model Monthly_Shop_Sales_Forecaster
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - 🔍 [FEATURE TRACKING] predict() entry - Feature count: 34
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO -    📊 Starting with 34 features
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - 🔍 [FEATURE TRACKING] After copy - Feature count: 34
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO -    Converting 5 categorical features IN PLACE
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO -    📋 Model expects 32 features
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - 🔀 Feature alignment: 32 available, 0 missing
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - 🔍 [FEATURE TRACKING] Before final reordering - Feature count: 34
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - 🔍 [FEATURE TRACKING] After final reordering - Feature count: 32
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - ✅ Final feature count: 32 (matches training: 32)
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - 🔍 [FEATURE TRACKING] Before model.predict() - Feature count: 32
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO -    Calling model.predict() with (48, 32)
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - ✅ LightGBM predictions generated: 48
2025-11-13 20:59:10 - app.services.inference.executors.lightgbm_executor - INFO - 🔍 [FEATURE TRACKING] predict() complete - Used 32 features for prediction

2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO -    ✅ Inference complete: 48 predictions
2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO -    ✅ Postprocessing complete
2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO - 🔍 [FEATURE TRACKING] Pipeline summary:
2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO -    Entry features: 34
2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO -    After preprocess: 34
2025-11-13 20:59:10 - app.services.inference.base_model_executor - INFO -    Predictions: 48
```

## Key Tracking Points

1. **Entry Point** (`model_inference_service.py`):
   - Feature count when data enters the service
   - Before calling `executor.execute()`

2. **Execute Entry** (`base_model_executor.py`):
   - Feature count at the start of the execution pipeline
   - Before preprocessing

3. **After Preprocessing** (`base_model_executor.py`):
   - Feature count after `preprocess()` completes
   - This is where feature mapping happens

4. **Before Predict** (`base_model_executor.py`):
   - Feature count before calling `predict()`
   - Should match after preprocess count

5. **Predict Entry** (`lightgbm_executor.py`):
   - Feature count when `predict()` starts
   - After making a copy of the data

6. **After Copy** (`lightgbm_executor.py`):
   - Feature count after copying (should be same)

7. **Before Final Reordering** (`lightgbm_executor.py`):
   - Feature count before reordering to match training schema
   - This is where features might be filtered

8. **After Final Reordering** (`lightgbm_executor.py`):
   - Feature count after reordering (should be 32 for Monthly_Shop_Sales_Forecaster)
   - This is the final count sent to the model

9. **Before model.predict()** (`lightgbm_executor.py`):
   - Final verification before calling the model
   - Should match expected feature count

10. **Pipeline Summary** (`base_model_executor.py`):
    - Summary of feature counts at each stage
    - Helps identify where features are lost

## How to Use

1. Run your forecast request
2. Search logs for `[FEATURE TRACKING]` to see all tracking points
3. Compare feature counts at each stage to identify where features are lost
4. If you see a drop in features, check the logs right before that point

## Example: Finding Feature Loss

If you see:
```
🔍 [FEATURE TRACKING] Before final reordering - Feature count: 34
🔍 [FEATURE TRACKING] After final reordering - Feature count: 32
```

This is expected - the reordering filters to only the 32 features the model expects.

But if you see:
```
🔍 [FEATURE TRACKING] After preprocess() - Feature count: 34
🔍 [FEATURE TRACKING] Before predict() - Feature count: 6  ❌ PROBLEM!
```

Then features are being lost between preprocessing and prediction, and you need to check the preprocessing step.

