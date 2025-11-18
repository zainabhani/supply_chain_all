# Inference Debug Analysis: Prophet Model Prediction Flow

## Current Code Flow

### 1. Model Inference Service (`model_inference_service.py`)

**Method:** `generate_forecast()` (lines 177-217)

```python
def generate_forecast(self, model_name: str, data: pd.DataFrame, horizon: int = None):
    # Get executor
    executor = self._loaded_executors.get(model_name)
    
    if not executor:
        logger.error(f"❌ Model {model_name} not loaded")
        return None
    
    # Execute the forecast
    result = executor.execute(data, horizon)  # ⭐ Calls execute()
    
    return result
```

**Key Point:** No caching here - directly calls `executor.execute()`

---

### 2. Base Model Executor (`base_model_executor.py`)

**Method:** `execute()` (lines 98-130)

```python
def execute(self, data: pd.DataFrame, horizon: int) -> ForecastResult:
    logger.info(f"🚀 Executing {self.metadata.model_name} for {horizon} periods")
    
    # Validation
    if not self._is_loaded:
        raise RuntimeError(f"Model {self.metadata.model_name} not loaded")
    
    if not self.validate_input(data):
        raise ValueError(f"Input validation failed")
    
    # Execute pipeline
    preprocessed = self.preprocess(data, horizon)      # ⭐ Step 1
    raw_predictions = self.predict(preprocessed, horizon)  # ⭐ Step 2
    result = self.postprocess(raw_predictions)         # ⭐ Step 3
    
    return result
```

**Key Point:** No caching - calls `preprocess()`, `predict()`, `postprocess()` in sequence

---

### 3. Prophet Executor (`prophet_executor.py`)

**Method:** `predict()` (lines 171-245)

```python
def predict(self, preprocessed_data: pd.DataFrame, horizon: int):
    logger.info("📊 Prophet model predicting with real data")
    
    # Create future dataframe using Prophet's built-in method
    future = self.model.make_future_dataframe(periods=horizon)  # ⚠️ POTENTIAL ISSUE
    
    # Add regressors
    future = self._add_real_date_regressors(future)
    future = self._add_extra_regressors_to_future(future, preprocessed_data)
    
    # Limit historical data if too large
    if len(preprocessed_data) > 5000:
        preprocessed_data = preprocessed_data.tail(5000).copy()  # ⚠️ NOT USED!
    
    # Make real prediction
    forecast = self.model.predict(future)  # ⭐ ACTUAL INFERENCE CALL
    
    forecast_tail = forecast.tail(horizon).copy()
    return forecast_tail
```

---

## ⚠️ CRITICAL ISSUE IDENTIFIED

### Problem: Prophet's `make_future_dataframe()` Uses Training Data, Not New Data

**Line 188:** `future = self.model.make_future_dataframe(periods=horizon)`

**Issue:** 
- `make_future_dataframe()` creates a future dataframe based on the **model's training data**, not the new `preprocessed_data`
- The model was trained on different historical data
- When we call `self.model.predict(future)`, Prophet uses:
  1. Historical periods from its training data (not the new data)
  2. Future periods we're adding

**This means:**
- The model is NOT using the new user data for prediction
- It's using the old training data's historical periods
- Only the future periods are "new"

### Solution Required:

Prophet models need to be re-fitted with new data OR we need to ensure the future dataframe includes the new historical data.

---

## Debugging Steps

### Add Enhanced Logging

1. **In `prophet_executor.py` `predict()` method:**
   - Log the shape and date range of `preprocessed_data`
   - Log the shape and date range of `future` dataframe
   - Log what data Prophet is actually using

2. **In `model_inference_service.py` `generate_forecast()` method:**
   - Log data shape and columns before calling execute
   - Log executor type and model state

3. **Verify model is actually calling predict:**
   - Add logging right before `self.model.predict(future)`
   - Add logging right after to confirm it executed

---

## Potential Root Causes

1. **Model Not Using New Data:** Prophet's `make_future_dataframe()` uses training data
2. **Silent Failures:** Exceptions might be caught and not logged properly
3. **Data Mismatch:** New data format doesn't match what model expects
4. **Model State:** Model might be in wrong state (not fitted, etc.)

---

## Recommended Fixes

1. **Ensure Prophet uses new historical data:**
   - Need to either re-fit model OR
   - Manually construct future dataframe with new historical data

2. **Add comprehensive logging:**
   - Log all data shapes and types at each step
   - Log before/after model.predict() call
   - Log any exceptions with full traceback

3. **Verify model state:**
   - Check if model is properly fitted
   - Verify model has required components

