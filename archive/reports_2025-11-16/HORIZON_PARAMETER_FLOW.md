# Horizon Parameter Flow Trace

## Complete Flow Diagram

```
User Message: "Forecast next 15 days"
    ↓
[1] Streamlit Frontend (ForecastWithAPI.py)
    ↓
[2] FastAPI Endpoint (main.py)
    ↓
[3] Background Job (main.py)
    ↓
[4] Simplified Forecast Agent (simplified_forecast_agent.py)
    ↓
[5] Supply Chain Service (supply_chain_service.py)
    ↓
[6] Feature Engineering (feature_engineering.py)
    ↓
[7] Model Inference Service (model_inference_service.py)
```

---

## Step-by-Step Trace

### [1] Streamlit Frontend (`ForecastWithAPI.py`)

**Line 173-199:** `extract_horizon_from_message()`
```python
def extract_horizon_from_message(message: str) -> int:
    # Extracts horizon from user message
    # Returns 30 as default fallback if no number found
    return 30  # ⚠️ DEFAULT FALLBACK
```

**Line 597-602:** Forecast API Call
```python
horizon = extract_horizon_from_message(prompt)  # Extracts 15 from "Forecast next 15 days"
result = api_request("POST", "/api/v1/forecast", {
    "session_id": st.session_state.session_id,
    "horizon": horizon  # ✅ Passes 15 to API
})
```

**Status:** ✅ Correctly extracts and passes horizon

---

### [2] FastAPI Endpoint (`app/api/main.py`)

**Line 108-111:** Request Model Definition
```python
class ForecastRequest(BaseModel):
    session_id: str
    horizon: int = Field(..., ge=1, le=365)  # ✅ Validates 1-365 range
    business_context: Optional[Dict[str, Any]] = None
```

**Line 569:** Receives Horizon
```python
background_tasks.add_task(
    run_forecast_job,
    job_id,
    request.session_id,
    request.horizon  # ✅ Passes user-provided horizon (15)
)
```

**Status:** ✅ Correctly receives and validates horizon

---

### [3] Background Job (`app/api/main.py`)

**Line 655-666:** Background Task
```python
async def run_forecast_job(job_id: str, session_id: str, horizon: int):
    # ...
    response = agent._run_forecast(horizon)  # ✅ Passes horizon to agent
```

**Status:** ✅ Correctly passes horizon to agent

---

### [4] Simplified Forecast Agent (`simplified_forecast_agent.py`)

**Line 1033-1059:** `_run_forecast()` Method
```python
def _run_forecast(self, horizon: int) -> str:
    # ...
    result = self.forecasting_service.process_forecasting_request(
        dataset_info=dataset_info,
        forecast_horizon=horizon,  # ✅ Passes horizon (15) to service
        business_context={'source': 'chatbot_interface'}
    )
```

**Status:** ✅ Correctly passes horizon to service

---

### [5] Supply Chain Service (`supply_chain_service.py`)

**Line 142-145:** Method Signature
```python
def process_forecasting_request(self,
                          dataset_info: Dict[str, Any],
                          forecast_horizon: int = 30,  # ⚠️ DEFAULT PARAMETER
                          business_context: Dict[str, Any] = None) -> Dict[str, Any]:
```

**Line 199:** Passes to Data Preprocessor
```python
processed_data = self.data_preprocessor.prepare_data_for_model(
    user_data=user_data,
    model_name=model_name,
    forecast_horizon=forecast_horizon  # ✅ Passes horizon (15) if provided
)
```

**Line 216:** Passes to Inference Service
```python
forecast_result = self.inference_service.generate_forecast(
    model_name=model_name,
    data=processed_data,
    horizon=forecast_horizon  # ✅ Passes horizon (15) if provided
)
```

**Status:** ⚠️ Has default parameter `= 30`, but should use provided value

---

### [6] Feature Engineering (`feature_engineering.py`)

**Line 339-340:** Method Signature
```python
def prepare_data_for_model(self, user_data: pd.DataFrame, model_name: str, 
                      forecast_horizon: int = None) -> Optional[pd.DataFrame]:
```

**Line 356-360:** Horizon Determination
```python
# STEP 2: Determine optimal forecast horizon if not provided
if forecast_horizon is None:
    forecast_horizon = self._determine_optimal_horizon(mapped_data, requirements)

logger.info(f"📅 Using forecast horizon: {forecast_horizon} periods")
```

**Line 401-438:** `_determine_optimal_horizon()` Method
```python
def _determine_optimal_horizon(self, data: pd.DataFrame, requirements: Dict[str, Any]) -> int:
    frequency = requirements.get("frequency", "daily")
    horizon_map = {
        "daily": 30,      # ⚠️ HARDCODED DEFAULT
        "weekly": 13,
        "monthly": 12,
        "quarterly": 8,
        "yearly": 3
    }
    
    base_horizon = horizon_map.get(frequency, 30)  # ⚠️ DEFAULTS TO 30
    return base_horizon
```

**Status:** ⚠️ Only uses provided horizon if not None, otherwise defaults to 30

---

### [7] Model Inference Service (`model_inference_service.py`)

**Line 177-199:** `generate_forecast()` Method
```python
def generate_forecast(self, model_name: str, data: pd.DataFrame, 
                 horizon: int = None) -> Optional[ForecastResult]:
    # ...
    # Determine optimal horizon if not provided
    if horizon is None:
        horizon = self._determine_optimal_forecast_horizon(model_name, data)
```

**Line 229-265:** `_determine_optimal_forecast_horizon()` Method
```python
def _determine_optimal_forecast_horizon(self, model_name: str, data: pd.DataFrame) -> int:
    executor = self._loaded_executors.get(model_name)
    if not executor:
        return 30  # ⚠️ DEFAULT FALLBACK
    
    # ...
    horizon_map = {
        "daily": 30,      # ⚠️ HARDCODED DEFAULT
        "weekly": 13,
        "monthly": 12,
        "quarterly": 8,
        "yearly": 3
    }
    
    base_horizon = horizon_map.get(frequency, 30)  # ⚠️ DEFAULTS TO 30
    return base_horizon
```

**Status:** ⚠️ Only uses provided horizon if not None, otherwise defaults to 30

---

## Issues Found

### Issue 1: Default Parameter in Supply Chain Service
**Location:** `supply_chain_service.py` line 144
```python
forecast_horizon: int = 30  # ⚠️ Default parameter
```
**Impact:** If horizon is not explicitly passed, defaults to 30
**Fix:** Should be `forecast_horizon: int` (no default) or ensure it's always passed

### Issue 2: Feature Engineering Override Logic
**Location:** `feature_engineering.py` line 357-358
```python
if forecast_horizon is None:
    forecast_horizon = self._determine_optimal_horizon(...)  # Overrides to 30
```
**Impact:** If None is passed, overrides user input with default 30
**Fix:** Should only determine if truly not provided (not None)

### Issue 3: Multiple Hardcoded 30 Values
**Locations:**
- `feature_engineering.py` line 408: `"daily": 30`
- `feature_engineering.py` line 415: `horizon_map.get(frequency, 30)`
- `model_inference_service.py` line 235: `return 30`
- `model_inference_service.py` line 243: `"daily": 30`
- `model_inference_service.py` line 250: `horizon_map.get(frequency, 30)`
- `simplified_forecast_agent.py` line 932: `horizon = int(numbers[0]) * 30 if numbers else 30`
- `simplified_forecast_agent.py` line 942: `horizon = 30`

**Impact:** These are fallback defaults, which is acceptable, but should be documented

---

## Verification Points

✅ **Streamlit → API:** Horizon correctly extracted and passed
✅ **API → Agent:** Horizon correctly passed to background job
✅ **Agent → Service:** Horizon correctly passed to forecasting service
⚠️ **Service → Preprocessor:** Default parameter could override if not passed
⚠️ **Preprocessor:** Override logic could replace None with 30
⚠️ **Inference Service:** Override logic could replace None with 30

---

## Recommendations

1. **Remove default parameter** from `supply_chain_service.py` or ensure it's always passed
2. **Add logging** to show when horizon is being overridden
3. **Document** that 30 is the default fallback value
4. **Add validation** to ensure horizon is never None when it reaches feature engineering

