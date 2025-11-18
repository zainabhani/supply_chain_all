# Horizon Parameter Flow - Complete Trace

## Flow Summary

```
User: "Forecast next 15 days"
    ↓
[1] Streamlit: extract_horizon_from_message() → horizon = 15
    ↓
[2] Streamlit: POST /api/v1/forecast {"horizon": 15}
    ↓
[3] FastAPI: ForecastRequest(horizon=15) → validates 1-365
    ↓
[4] FastAPI: run_forecast_job(horizon=15)
    ↓
[5] Agent: _run_forecast(horizon=15)
    ↓
[6] Service: process_forecasting_request(forecast_horizon=15)
    ↓
[7] Preprocessor: prepare_data_for_model(forecast_horizon=15)
    ↓
[8] Inference: generate_forecast(horizon=15)
    ↓
✅ Forecast with 15 predictions
```

---

## Detailed Trace

### [1] Streamlit Frontend (`ForecastWithAPI.py`)

**Function:** `extract_horizon_from_message()` (lines 173-199)
- Extracts horizon from user message
- **Example:** "Forecast next 15 days" → `horizon = 15`
- **Fallback:** Returns `30` if no number found

**API Call:** (lines 597-603)
```python
horizon = extract_horizon_from_message(prompt)  # horizon = 15
result = api_request("POST", "/api/v1/forecast", {
    "session_id": st.session_state.session_id,
    "horizon": horizon  # ✅ Passes 15
})
```

**Status:** ✅ **CORRECT** - Extracts and passes user's horizon

---

### [2] FastAPI Endpoint (`app/api/main.py`)

**Request Model:** (lines 108-111)
```python
class ForecastRequest(BaseModel):
    session_id: str
    horizon: int = Field(..., ge=1, le=365)  # ✅ Validates 1-365
    business_context: Optional[Dict[str, Any]] = None
```

**Endpoint Handler:** (lines 545-570)
```python
@app.post("/api/v1/forecast", response_model=ForecastResponse)
async def create_forecast(request: ForecastRequest, ...):
    # ...
    background_tasks.add_task(
        run_forecast_job,
        job_id,
        request.session_id,
        request.horizon  # ✅ Passes 15
    )
```

**Status:** ✅ **CORRECT** - Validates and passes horizon

---

### [3] Background Job (`app/api/main.py`)

**Function:** `run_forecast_job()` (lines 655-666)
```python
async def run_forecast_job(job_id: str, session_id: str, horizon: int):
    # ...
    response = agent._run_forecast(horizon)  # ✅ Passes 15
```

**Status:** ✅ **CORRECT** - Passes horizon to agent

---

### [4] Simplified Forecast Agent (`simplified_forecast_agent.py`)

**Function:** `_run_forecast()` (lines 1033-1059)
```python
def _run_forecast(self, horizon: int) -> str:
    # ...
    result = self.forecasting_service.process_forecasting_request(
        dataset_info=dataset_info,
        forecast_horizon=horizon,  # ✅ Passes 15 explicitly
        business_context={'source': 'chatbot_interface'}
    )
```

**Status:** ✅ **CORRECT** - Passes horizon explicitly (not using default)

---

### [5] Supply Chain Service (`supply_chain_service.py`)

**Method Signature:** (lines 142-145)
```python
def process_forecasting_request(self,
                          dataset_info: Dict[str, Any],
                          forecast_horizon: int = 30,  # ⚠️ Default parameter
                          business_context: Dict[str, Any] = None):
```

**Usage:** (line 199)
```python
processed_data = self.data_preprocessor.prepare_data_for_model(
    user_data=user_data,
    model_name=model_name,
    forecast_horizon=forecast_horizon  # ✅ Uses provided value (15)
)
```

**Status:** ⚠️ **HAS DEFAULT BUT USES PROVIDED VALUE** - Default parameter exists but horizon is passed explicitly, so default is not used

---

### [6] Feature Engineering (`feature_engineering.py`)

**Method Signature:** (lines 339-340)
```python
def prepare_data_for_model(self, user_data: pd.DataFrame, model_name: str, 
                      forecast_horizon: int = None) -> Optional[pd.DataFrame]:
```

**Horizon Handling:** (lines 356-360)
```python
# STEP 2: Determine optimal forecast horizon if not provided
if forecast_horizon is None:
    forecast_horizon = self._determine_optimal_horizon(mapped_data, requirements)
    # ⚠️ This would override to 30 if None is passed

logger.info(f"📅 Using forecast horizon: {forecast_horizon} periods")
```

**Status:** ⚠️ **ONLY OVERRIDES IF None** - Since horizon is passed explicitly (15), this check doesn't trigger

**Fallback Method:** `_determine_optimal_horizon()` (lines 401-438)
```python
def _determine_optimal_horizon(self, data: pd.DataFrame, requirements: Dict[str, Any]) -> int:
    horizon_map = {
        "daily": 30,      # ⚠️ Hardcoded default
        "weekly": 13,
        "monthly": 12,
        "quarterly": 8,
        "yearly": 3
    }
    base_horizon = horizon_map.get(frequency, 30)  # ⚠️ Defaults to 30
    return base_horizon
```

**Status:** ⚠️ **FALLBACK ONLY** - Only used if horizon is None

---

### [7] Model Inference Service (`model_inference_service.py`)

**Method Signature:** (lines 177-178)
```python
def generate_forecast(self, model_name: str, data: pd.DataFrame, 
                 horizon: int = None) -> Optional[ForecastResult]:
```

**Horizon Handling:** (lines 197-201)
```python
# Determine optimal horizon if not provided
if horizon is None:
    horizon = self._determine_optimal_forecast_horizon(model_name, data)
    # ⚠️ This would override to 30 if None is passed

logger.info(f"📅 Using forecast horizon: {horizon} periods")
```

**Status:** ⚠️ **ONLY OVERRIDES IF None** - Since horizon is passed explicitly (15), this check doesn't trigger

**Fallback Method:** `_determine_optimal_forecast_horizon()` (lines 229-265)
```python
def _determine_optimal_forecast_horizon(self, model_name: str, data: pd.DataFrame) -> int:
    if not executor:
        return 30  # ⚠️ Default fallback
    
    horizon_map = {
        "daily": 30,      # ⚠️ Hardcoded default
        "weekly": 13,
        "monthly": 12,
        "quarterly": 8,
        "yearly": 3
    }
    base_horizon = horizon_map.get(frequency, 30)  # ⚠️ Defaults to 30
    return base_horizon
```

**Status:** ⚠️ **FALLBACK ONLY** - Only used if horizon is None

---

## Hardcoded '30' Values Found

### 1. Streamlit Frontend
- **Line 184:** `return int(numbers[0]) * 30 if numbers else 30` - Month conversion (correct)
- **Line 199:** `return 30` - Default fallback (acceptable)

### 2. Feature Engineering
- **Line 408:** `"daily": 30` - Default for daily frequency (fallback only)
- **Line 415:** `horizon_map.get(frequency, 30)` - Default fallback (acceptable)

### 3. Model Inference Service
- **Line 235:** `return 30` - Default fallback if executor not found (acceptable)
- **Line 243:** `"daily": 30` - Default for daily frequency (fallback only)
- **Line 250:** `horizon_map.get(frequency, 30)` - Default fallback (acceptable)

### 4. Supply Chain Service
- **Line 144:** `forecast_horizon: int = 30` - Default parameter (not used when explicitly passed)

### 5. Simplified Forecast Agent
- **Line 932:** `horizon = int(numbers[0]) * 30 if numbers else 30` - Month conversion (correct)
- **Line 942:** `horizon = 30` - Default fallback (acceptable)

---

## Conclusion

✅ **The horizon parameter flows correctly from frontend to backend**

**All hardcoded '30' values are:**
1. **Fallback defaults** - Only used when user doesn't specify a horizon
2. **Month conversions** - Correctly converts "1 month" to 30 days
3. **Default parameters** - Not used when horizon is explicitly passed

**The user's requested horizon (15) should be preserved throughout the pipeline.**

---

## Potential Issues (If Horizon Becomes None)

If `horizon` somehow becomes `None` at any point:

1. **Feature Engineering** would call `_determine_optimal_horizon()` → returns 30
2. **Model Inference** would call `_determine_optimal_forecast_horizon()` → returns 30

**Recommendation:** Add logging to detect when horizon is being overridden:
```python
if forecast_horizon is None:
    logger.warning("⚠️ Horizon is None, using default 30")
    forecast_horizon = self._determine_optimal_horizon(...)
```

