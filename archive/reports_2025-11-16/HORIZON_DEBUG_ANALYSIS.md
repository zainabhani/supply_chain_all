# Horizon Parameter Flow Debug Analysis

## Issue: Horizon Hardcoded to 30 Days

**Problem:** User requests 15 days, but system uses 30 days.

## Parameter Flow Trace

### 1. **Streamlit Frontend** (`ForecastWithAPI.py`)

**Line 570:** ❌ **HARDCODED VALUE**
```python
result = api_request("POST", "/api/v1/forecast", {
    "session_id": st.session_state.session_id,
    "horizon": 30  # ❌ HARDCODED - IGNORES USER REQUEST
})
```

**Issue:** The horizon is hardcoded to 30, completely ignoring the user's message.

**Fix Required:** Extract horizon from user message before making API call.

---

### 2. **API Endpoint** (`app/api/main.py`)

**Line 110:** ✅ Correctly accepts horizon parameter
```python
class ForecastRequest(BaseModel):
    session_id: str
    horizon: int = Field(..., ge=1, le=365)  # ✅ Accepts user-provided horizon
```

**Line 569:** ✅ Correctly passes horizon to background job
```python
background_tasks.add_task(
    run_forecast_job,
    job_id,
    request.session_id,
    request.horizon  # ✅ Passes user-provided horizon
)
```

**Line 666:** ✅ Correctly passes horizon to agent
```python
response = agent._run_forecast(horizon)  # ✅ Uses provided horizon
```

**Status:** API correctly handles horizon parameter - no issues here.

---

### 3. **Simplified Forecast Agent** (`simplified_forecast_agent.py`)

**Lines 926-944:** ✅ Has logic to extract horizon from message
```python
if wants_new_forecast:
    import re
    numbers = re.findall(r'\d+', message)
    
    # Determine horizon
    if 'month' in message_lower:
        horizon = int(numbers[0]) * 30 if numbers else 30
    elif 'quarter' in message_lower:
        horizon = int(numbers[0]) * 90 if numbers else 90
    elif 'week' in message_lower:
        horizon = int(numbers[0]) * 7 if numbers else 7
    elif 'year' in message_lower:
        horizon = int(numbers[0]) * 365 if numbers else 365
    elif numbers:
        horizon = int(numbers[0])  # ✅ Extracts number from message
    else:
        horizon = 30  # Default fallback
    
    return {'intent': 'forecast', 'params': {'horizon': horizon}}
```

**Line 1033-1059:** ✅ Uses horizon parameter correctly
```python
def _run_forecast(self, horizon: int) -> str:
    # ...
    result = self.forecasting_service.process_forecasting_request(
        dataset_info=dataset_info,
        forecast_horizon=horizon,  # ✅ Uses provided horizon
        business_context={'source': 'chatbot_interface'}
    )
```

**Status:** Agent correctly extracts and uses horizon - but this logic is NOT being called from the Streamlit frontend!

---

### 4. **Model Inference Service** (`model_inference_service.py`)

**Lines 197-199:** ⚠️ Overrides horizon if None
```python
# Determine optimal horizon if not provided
if horizon is None:
    horizon = self._determine_optimal_forecast_horizon(model_name, data)
```

**Lines 229-265:** Defaults to 30 if horizon not provided
```python
def _determine_optimal_forecast_horizon(self, model_name: str, data: pd.DataFrame) -> int:
    executor = self._loaded_executors.get(model_name)
    if not executor:
        return 30  # Default fallback
    
    # ...
    horizon_map = {
        "daily": 30,      # ❌ Defaults to 30 for daily
        "weekly": 13,
        "monthly": 12,
        "quarterly": 8,
        "yearly": 3
    }
    
    base_horizon = horizon_map.get(frequency, 30)  # ❌ Defaults to 30
    return base_horizon
```

**Status:** This is a fallback mechanism - only used if horizon is None. Should not be the issue if horizon is properly passed.

---

## Root Cause

**The problem is in `ForecastWithAPI.py` line 570:**

The Streamlit frontend is **hardcoding** `horizon: 30` instead of:
1. Extracting the horizon from the user's message
2. Using the `detect_query_intent` function's horizon extraction logic
3. Passing the extracted horizon to the API

---

## Solution

### Fix 1: Extract Horizon from User Message in Streamlit

Add a function to extract horizon from the user's message, similar to what `simplified_forecast_agent.py` does:

```python
def extract_horizon_from_message(message: str) -> int:
    """Extract forecast horizon from user message"""
    import re
    message_lower = message.lower()
    numbers = re.findall(r'\d+', message_lower)
    
    if 'month' in message_lower:
        return int(numbers[0]) * 30 if numbers else 30
    elif 'quarter' in message_lower:
        return int(numbers[0]) * 90 if numbers else 90
    elif 'week' in message_lower:
        return int(numbers[0]) * 7 if numbers else 7
    elif 'year' in message_lower:
        return int(numbers[0]) * 365 if numbers else 365
    elif numbers:
        return int(numbers[0])  # Extract first number
    else:
        return 30  # Default fallback
```

### Fix 2: Use Extracted Horizon in API Call

Replace line 570:
```python
# BEFORE (WRONG):
result = api_request("POST", "/api/v1/forecast", {
    "session_id": st.session_state.session_id,
    "horizon": 30  # ❌ Hardcoded
})

# AFTER (CORRECT):
horizon = extract_horizon_from_message(prompt)  # Extract from user message
result = api_request("POST", "/api/v1/forecast", {
    "session_id": st.session_state.session_id,
    "horizon": horizon  # ✅ Use extracted value
})
```

---

## Summary

| Location | Status | Issue |
|----------|--------|-------|
| **Streamlit Frontend** | ❌ **BROKEN** | Hardcoded `horizon: 30` |
| **API Endpoint** | ✅ OK | Correctly accepts and passes horizon |
| **Simplified Agent** | ✅ OK | Has extraction logic (not used by frontend) |
| **Model Inference** | ⚠️ FALLBACK | Only overrides if horizon is None |

**Fix Required:** Update `ForecastWithAPI.py` to extract horizon from user message before API call.

