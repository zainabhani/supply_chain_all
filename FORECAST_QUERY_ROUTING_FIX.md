# Forecast Query Routing Fix

## Problem
When users asked follow-up questions about forecast results (e.g., "Which day has the peak sales?"), the system was incorrectly generating a new forecast for the next 30 days instead of answering the question about the existing forecast.

## Root Cause
The frontend's `detect_query_intent()` function was routing forecast-related questions to the 'forecast' intent (forecast generation) instead of routing them to the chat endpoint where the agent could properly detect `query_forecast` intent.

## Solution

### 1. Frontend Changes (`streamlit_app/pages/ForecastWithAPI.py`)

**Updated `detect_query_intent()` function:**
- Added explicit forecast query phrase detection (e.g., "which day", "peak sales", "highest demand")
- Routes forecast queries to 'general' intent (chat endpoint) instead of 'forecast' intent
- Only routes to 'forecast' intent for explicit new forecast requests (e.g., "Generate forecast", "Run forecast")

**Key Changes:**
- Checks for forecast query keywords/phrases BEFORE checking for forecast generation
- Distinguishes between:
  - Forecast queries: "Which day has peak sales?" → routes to chat endpoint
  - New forecast requests: "Generate forecast for next 30 days" → routes to forecast generation

### 2. Backend Changes (`app/services/llm/simplified_forecast_agent.py`)

**Updated `_detect_intent()` method:**
- Now accepts `forecast_context` parameter from session
- Checks both `current_result` and `forecast_context` for existing forecasts
- Enhanced forecast query detection with explicit phrases:
  - "which day", "peak sales", "highest demand", etc.
- Only generates new forecast if explicitly requested

**Updated `ask_question()` method:**
- Passes `forecast_context` to `_detect_intent()` so it can check for existing forecasts
- This ensures proper intent detection even when forecast_context is in session but not in current_result

## Flow After Fix

### Scenario 1: Follow-up Question After Forecast
1. User runs forecast → Forecast completes → `forecast_context` stored in session
2. User asks: "Which day has the peak sales?"
3. Frontend detects: Forecast query keywords → Routes to 'general' (chat endpoint)
4. Backend receives message → Gets `forecast_context` from session → Passes to agent
5. Agent detects: `query_forecast` intent (forecast exists + query keywords)
6. Agent uses code generation to answer: `max_value = max(forecast_values); peak_day = forecast_values.index(max_value) + 1`
7. Returns answer: "Peak sales occur on Day 30 with a value of 1550.00"

### Scenario 2: New Forecast Request
1. User asks: "Generate forecast for next 30 days"
2. Frontend detects: Explicit new forecast request → Routes to 'forecast' intent
3. Backend generates new forecast
4. Forecast completes → `forecast_context` stored in session

## Test Results

All tests pass:
- ✅ "Which day has the peak sales?" → Routes to chat, detects `query_forecast`
- ✅ "What is the peak value?" → Routes to chat, detects `query_forecast`
- ✅ "Show me trends" → Routes to chat, detects `query_forecast`
- ✅ "Generate forecast" → Routes to forecast generation
- ✅ "Forecast next 30 days" → Routes to forecast generation

## Key Improvements

1. **Better Intent Detection**: Frontend and backend both check for forecast queries
2. **Proper Routing**: Forecast queries go to chat endpoint, not forecast generation
3. **Session Awareness**: Backend checks `forecast_context` from session
4. **Code Generation**: Forecast queries use code generation for accurate answers
5. **Fallback Safety**: If code generation fails, falls back to regular query methods

## Verification

Run the test:
```bash
python test_forecast_query_routing.py
```

All tests should pass, confirming that:
- Forecast queries are correctly routed to chat endpoint
- Agent correctly detects `query_forecast` intent
- New forecast requests are correctly routed to forecast generation
- Code generation works for forecast queries

