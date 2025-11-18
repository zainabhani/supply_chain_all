# Complete Data Flow: ForecastWithAPI.py → Prophet Model

## Overview
This document traces the complete data flow from the Streamlit frontend through the inference service to the Prophet model execution.

---

## 1. Frontend: ForecastWithAPI.py

**Location:** `streamlit_app/pages/ForecastWithAPI.py`

**Entry Point:** User triggers forecast (lines 566-571)

```python
# User sends forecast request
result = api_request("POST", "/api/v1/forecast", {
    "session_id": st.session_state.session_id,
    "horizon": 30
})
```

**Data Sent:**
- `session_id`: Current session identifier
- `horizon`: Forecast horizon (default: 30 periods)

**Response Handling:** (lines 599-640)
- Polls `/api/v1/forecast/status/{job_id}` until completion
- Extracts `forecast_data` from result
- Displays business interpretation and data table

---

## 2. API Endpoint: /api/v1/forecast

**Location:** `app/api/main.py`

**Endpoint:** `POST /api/v1/forecast` (lines 550-585)

```python
@app.post("/api/v1/forecast", response_model=ForecastResponse)
async def create_forecast(request: ForecastRequest, ...):
    session = get_session(request.session_id)  # Get session with agent
    job_id = str(uuid.uuid4())
    
    # Create background job
    background_tasks.add_task(
        run_forecast_job,
        job_id,
        request.session_id,
        request.horizon
    )
```

**Background Task:** `run_forecast_job` (lines 655-717)

```python
async def run_forecast_job(job_id: str, session_id: str, horizon: int):
    session = sessions[session_id]
    agent = session['agent']  # SimplifiedForecastAgent instance
    
    # Run forecast through agent
    response = agent._run_forecast(horizon)
    
    # Extract forecast data
    forecast_data = agent.get_current_forecast_data()
```

**Key Points:**
- Retrieves `SimplifiedForecastAgent` from session
- Calls `agent._run_forecast(horizon)` in background
- Extracts results from `agent.get_current_forecast_data()`

---

## 3. Forecast Agent: SimplifiedForecastAgent

**Location:** `app/services/llm/simplified_forecast_agent.py`

**Method:** `_run_forecast()` (lines 1033-1187)

```python
def _run_forecast(self, horizon: int) -> str:
    # Step 1: Prepare dataset info
    dataset_info = {
        'name': dataset_name,  # e.g., "temp_session_493219e3-..."
        'columns': list(self.current_dataset_df.columns),
        'row_count': len(self.current_dataset_df),
        'frequency': self._detect_frequency(),
        'data': self.current_dataset_df  # ⭐ DataFrame passed here
    }
    
    # Step 2: Call forecasting service
    result = self.forecasting_service.process_forecasting_request(
        dataset_info=dataset_info,
        forecast_horizon=horizon,
        business_context={'source': 'chatbot_interface'}
    )
    
    # Step 3: Store result
    self.current_result = result
```

**Data Structure:**
```python
dataset_info = {
    'name': 'temp_session_493219e3-0297-4abc-ad97-e125f7675c62',
    'columns': ['date', 'date_block_num', 'shop_id', 'item_id', 'item_price', 'item_cnt_day'],
    'row_count': 2935849,
    'frequency': 'daily',
    'data': <pd.DataFrame>  # ⭐ Original user data
}
```

---

## 4. Forecasting Service: SupplyChainForecastingService

**Location:** `app/services/knowledge_base_services/core/supply_chain_service.py`

**Method:** `process_forecasting_request()` (lines 142-244)

### Step 1: Validation (line 152)
```python
validation_result = self.validate_forecasting_request(dataset_info)
sanitized_dataset = validation_result['sanitized_data']
```

### Step 2: Analysis (line 159)
```python
analysis_result = self.analyze_dataset_with_knowledge_base(sanitized_dataset)
```

### Step 3: Model Selection (line 164)
```python
selected_model = self._select_best_model(analysis_result, sanitized_dataset)
# Returns: {'model_name': 'Supply_Chain_Prophet_Forecaster', ...}
```

### Step 4: Load Model (lines 177-185)
```python
model_name = selected_model['model_name']
if not self.inference_service.is_model_loaded(model_name):
    loaded = self.inference_service.load_model_from_registry(model_name, self.knowledge_base)
```

### Step 5: Prepare Data (lines 191-200) ⭐ KEY STEP
```python
user_data = sanitized_dataset.get('data')  # ⭐ DataFrame from agent

# 🔍 DEBUG OUTPUT:
# User data type: <class 'pandas.core.frame.DataFrame'>
# User data shape: (2935849, 6)
# User data columns: Index(['date', 'date_block_num', 'shop_id', 'item_id', 'item_price', 'item_cnt_day'])

processed_data = self.data_preprocessor.prepare_data_for_model(
    user_data=user_data,           # ⭐ Original DataFrame
    model_name=model_name,          # 'Supply_Chain_Prophet_Forecaster'
    forecast_horizon=forecast_horizon  # 30
)
```

**Data Transformation:**
- Input: Raw DataFrame with user columns
- Output: Processed DataFrame ready for Prophet

### Step 6: Generate Forecast (lines 213-217)
```python
forecast_result = self.inference_service.generate_forecast(
    model_name=model_name,
    data=processed_data,  # ⭐ Processed DataFrame from feature_engineering
    horizon=forecast_horizon
)
```

---

## 5. Feature Engineering: ForecastDataPreprocessor

**Location:** `app/services/transformation/feature_engineering.py`

**Method:** `prepare_data_for_model()` (lines 330-379)

### Entry Point (line 196 in supply_chain_service.py)
```python
processed_data = self.data_preprocessor.prepare_data_for_model(
    user_data=user_data,      # DataFrame: (2935849, 6)
    model_name=model_name,    # 'Supply_Chain_Prophet_Forecaster'
    forecast_horizon=30
)
```

### Internal Flow (lines 350-373)

**Step 1: Load Model Requirements (line 347)**
```python
requirements = self._load_model_requirements(model_name)
# Returns: {
#     'type': 'prophet',
#     'required_columns': ['ds', 'y'],
#     'target_column': None,
#     'frequency': 'daily',
#     ...
# }
```

**Step 2: Apply Semantic Mapping (line 354)**
```python
mapped_data = self._apply_semantic_mapping(user_data, model_name)
# Maps: 'date' → 'ds' (if detected as date column)
# Result: DataFrame with 'ds' column instead of 'date'
```

**Step 3: Model-Specific Transformation (line 364)**
```python
if requirements["type"] == "prophet":
    return self._prepare_prophet_data(mapped_data, requirements, forecast_horizon)
```

---

## 6. Prophet Data Preparation: _prepare_prophet_data

**Location:** `app/services/transformation/feature_engineering.py`

**Method:** `_prepare_prophet_data()` (lines 724-846)

### Input:
- `user_data`: DataFrame with columns `['date', 'date_block_num', 'shop_id', 'item_id', 'item_price', 'item_cnt_day']`
- `requirements`: Model requirements dict
- `forecast_horizon`: 30

### Transformation Steps:

#### Step 1: Apply Semantic Mapping (line 734)
```python
mapped_data = self._apply_semantic_mapping(data, 'Supply_Chain_Prophet_Forecaster')
# Result: 'date' → 'ds'
```

#### Step 2: Find Date and Target Columns (lines 737-738)
```python
date_col = self._find_date_column(mapped_data)      # Returns: 'date' (mapped to 'ds')
target_col = self._find_target_candidate(mapped_data, requirements)  # Returns: 'item_cnt_day'
```

**Target Detection Logic:**
1. Checks requirements for `target_column`
2. Checks common targets: `['sales', 'revenue', 'demand', 'item_cnt_day', 'cnt', ...]`
3. Pattern matching: Looks for 'cnt', 'count', 'qty' in column names
4. **Result:** `'item_cnt_day'` detected (contains 'cnt')

#### Step 3: Rename Columns (lines 745-746)
```python
prophet_data = mapped_data[[date_col, target_col]].copy()
prophet_data = prophet_data.rename(columns={date_col: 'ds', target_col: 'y'})
# Result: DataFrame with columns ['ds', 'y']
```

#### Step 4: Parse Dates (lines 753-773) ⭐ CRITICAL
```python
# Try European format first (DD.MM.YYYY)
prophet_data['ds'] = pd.to_datetime(prophet_data['ds'], dayfirst=True, errors='coerce')

# If fails, try format='mixed'
if prophet_data['ds'].isna().any():
    prophet_data['ds'] = pd.to_datetime(original_ds, format='mixed', errors='coerce', dayfirst=True)

# Final fallback: standard parsing
if prophet_data['ds'].isna().any():
    prophet_data['ds'] = pd.to_datetime(original_ds, errors='coerce')

# Remove invalid dates
prophet_data = prophet_data.dropna(subset=['ds'])
```

**Example:**
- Input: `"15.01.2013"` (DD.MM.YYYY format)
- Parsed with `dayfirst=True` → `2013-01-15` ✅

#### Step 5: Add Regressors (lines 784-832)
```python
# Day of week features
prophet_data['day_of_week'] = prophet_data['ds'].dt.day_name()
for day in ['Monday', 'Tuesday', ...]:
    prophet_data[f'is_{day.lower()}'] = (prophet_data['day_of_week'] == day).astype(int)

# unique_customers regressor (if Customer column exists)
if 'Customer' in user_data.columns:
    unique_customers = user_data.groupby(date_col)['Customer'].nunique()
    prophet_data = prophet_data.merge(unique_customers, ...)

# avg_revenue regressor (if TotalRevenue/NumberOfPieces exist)
if 'TotalRevenue' in user_data.columns:
    daily_revenue = user_data.groupby(date_col).agg({...})
    prophet_data = prophet_data.merge(daily_revenue, ...)

# Time features
prophet_data['year'] = prophet_data['ds'].dt.year
prophet_data['month'] = prophet_data['ds'].dt.month
prophet_data['quarter'] = prophet_data['ds'].dt.quarter
```

#### Step 6: Store Metadata (lines 840-843)
```python
prophet_data.attrs['forecast_horizon'] = forecast_horizon
prophet_data.attrs['model_frequency'] = requirements.get("frequency", "daily")
prophet_data.attrs['preprocessing_required'] = False
prophet_data.attrs['model_type'] = 'prophet'
```

### Output DataFrame Structure:
```python
prophet_data = pd.DataFrame({
    'ds': [datetime objects],           # Parsed dates
    'y': [float values],                # Target values (item_cnt_day)
    'is_monday': [0/1],                 # Day of week features
    'is_tuesday': [0/1],
    ...
    'unique_customers': [int],          # Regressor (if available)
    'avg_revenue': [float],             # Regressor (if available)
    'year': [int],
    'month': [int],
    'quarter': [int]
})
```

**Shape:** `(N, M)` where N = number of valid date rows, M = number of features

---

## 7. Inference Service: ModelInferenceService

**Location:** `app/services/inference/model_inference_service.py`

**Method:** `generate_forecast()` (lines 180-217)

```python
def generate_forecast(self, model_name: str, data: pd.DataFrame, horizon: int):
    # Get executor
    executor = self._loaded_executors.get(model_name)  # ProphetExecutor instance
    
    # Execute forecast pipeline
    result = executor.execute(data, horizon)
    # This calls: preprocess() → predict() → postprocess()
```

**Executor Pipeline:**
1. `executor.preprocess(data, horizon)` → Preprocessed DataFrame
2. `executor.predict(preprocessed_data, horizon)` → Raw predictions
3. `executor.postprocess(raw_predictions, horizon)` → ForecastResult

---

## 8. Prophet Executor: ProphetExecutor

**Location:** `app/services/inference/executors/prophet_executor.py`

### Step 1: Preprocess (lines 101-169)

**Input:** DataFrame from `_prepare_prophet_data()` with columns `['ds', 'y', ...regressors]`

**Processing:**
```python
def preprocess(self, data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    processed_data = data.copy()
    
    # Ensure 'ds' is datetime and sorted
    processed_data['ds'] = pd.to_datetime(processed_data['ds'])
    processed_data = processed_data.sort_values('ds').reset_index(drop=True)
    
    # ⭐ AGGREGATION: If > 10,000 rows, aggregate by date
    if len(processed_data) > 10000:
        # Group by date, sum numeric columns
        agg_dict = {'y': 'sum'}
        for col in regressor_cols:
            agg_dict[col] = 'sum'
        
        processed_data['ds_date'] = processed_data['ds'].dt.date
        aggregated = processed_data.groupby('ds_date').agg(agg_dict).reset_index()
        aggregated['ds'] = pd.to_datetime(aggregated['ds_date'])
        processed_data = aggregated
    
    return processed_data
```

**Output:** Aggregated DataFrame (one row per date)

### Step 2: Predict (lines 171-245)

**Input:** Preprocessed DataFrame with `['ds', 'y', ...regressors]`

**Processing:**
```python
def predict(self, preprocessed_data: pd.DataFrame, horizon: int):
    # Create future dataframe
    future = self.model.make_future_dataframe(periods=horizon)
    
    # Add regressors to future dataframe
    future = self._add_real_date_regressors(future)
    future = self._add_extra_regressors_to_future(future, preprocessed_data)
    
    # ⭐ MEMORY FIX: Limit historical data if too large
    if len(preprocessed_data) > 5000:
        preprocessed_data = preprocessed_data.tail(5000).copy()
    
    # Make prediction
    forecast = self.model.predict(future)
    
    # Return only future predictions (tail with horizon)
    forecast_tail = forecast.tail(horizon).copy()
    return forecast_tail
```

**Output:** DataFrame with columns `['ds', 'yhat', 'yhat_lower', 'yhat_upper', ...]` (horizon rows)

### Step 3: Postprocess (lines 280-330)

**Input:** Forecast DataFrame from `predict()`

**Processing:**
```python
def postprocess(self, raw_predictions: pd.DataFrame, horizon: int) -> ForecastResult:
    # Extract predictions
    predictions = raw_predictions['yhat'].tolist()  # List[float]
    
    # Extract confidence intervals
    confidence_intervals = [
        (row['yhat_lower'], row['yhat_upper'])
        for _, row in raw_predictions.iterrows()
    ]  # List[Tuple[float, float]]
    
    # Create ForecastResult
    return ForecastResult(
        predictions=predictions,
        confidence_intervals=confidence_intervals,
        model_name=self.metadata.model_name,
        metadata={...}
    )
```

**Output:** `ForecastResult` object with:
- `predictions`: List[float] (30 values)
- `confidence_intervals`: List[Tuple[float, float]] (30 tuples)
- `model_name`: 'Supply_Chain_Prophet_Forecaster'
- `metadata`: {...}

---

## 9. Return Path: ForecastResult → Frontend

### Step 1: Convert to Dict (supply_chain_service.py, line 223)
```python
forecast_dict = self._forecast_result_to_dict(forecast_result)
# Returns: {
#     'values': [float, ...],
#     'confidence_intervals': {'lower': [...], 'upper': [...]},
#     'horizon': 30,
#     'model_used': 'Supply_Chain_Prophet_Forecaster',
#     ...
# }
```

### Step 2: Create Success Response (line 233)
```python
result = self._create_success_response(
    analysis_result, selected_model, forecast_dict, interpretation
)
# Returns: {
#     'status': 'success',
#     'forecast': forecast_dict,
#     'selected_model': {...},
#     'interpretation': {...},
#     ...
# }
```

### Step 3: Store in Agent (simplified_forecast_agent.py, line 1061)
```python
self.current_result = result
```

### Step 4: Extract for API (main.py, line 670)
```python
forecast_data = agent.get_current_forecast_data()
# Returns: {
#     'values': [float, ...],
#     'confidence_intervals': {...},
#     'business_report': {...},
#     ...
# }
```

### Step 5: Return to Frontend (main.py, line 710)
```python
forecast_jobs[job_id]['result'] = {
    'response': response,
    'forecast_data': forecast_data,
    'business_report': business_report
}
```

### Step 6: Display in Streamlit (ForecastWithAPI.py, lines 605-640)
```python
if forecast_data and forecast_data.get('values'):
    # Show business interpretation
    business_report = result_data.get('business_report', {})
    st.markdown("### 📊 Business Forecast Report")
    st.markdown(business_report.get('executive_summary', ''))
    
    # Show data table
    forecast_df = pd.DataFrame({
        'period': range(1, len(forecast_data['values']) + 1),
        'prediction': forecast_data['values']
    })
    st.dataframe(forecast_df)
```

---

## Summary: Complete Data Flow

```
1. ForecastWithAPI.py
   └─> POST /api/v1/forecast
       └─> {session_id, horizon: 30}

2. app/api/main.py
   └─> run_forecast_job(background)
       └─> agent._run_forecast(horizon)

3. simplified_forecast_agent.py
   └─> _run_forecast()
       └─> dataset_info = {
           'data': <DataFrame>,  # Original user data
           'columns': [...],
           ...
       }
       └─> forecasting_service.process_forecasting_request()

4. supply_chain_service.py
   └─> process_forecasting_request()
       ├─> Validate dataset
       ├─> Analyze dataset
       ├─> Select model: 'Supply_Chain_Prophet_Forecaster'
       ├─> Load model
       └─> data_preprocessor.prepare_data_for_model()
           └─> user_data: DataFrame (2935849, 6)

5. feature_engineering.py
   └─> prepare_data_for_model()
       ├─> _apply_semantic_mapping()
       │   └─> 'date' → 'ds'
       └─> _prepare_prophet_data()
           ├─> Find date_col: 'date' → 'ds'
           ├─> Find target_col: 'item_cnt_day' → 'y'
           ├─> Parse dates: dayfirst=True (DD.MM.YYYY)
           ├─> Add regressors: day_of_week, unique_customers, avg_revenue
           └─> Return: DataFrame with ['ds', 'y', ...regressors]

6. model_inference_service.py
   └─> generate_forecast()
       └─> executor.execute(data, horizon)

7. prophet_executor.py
   └─> execute()
       ├─> preprocess()
       │   ├─> Sort by date
       │   └─> Aggregate if > 10,000 rows
       ├─> predict()
       │   ├─> model.make_future_dataframe(periods=30)
       │   ├─> _add_extra_regressors_to_future()
       │   └─> model.predict(future)
       │       └─> Returns: forecast DataFrame
       └─> postprocess()
           └─> ForecastResult(
               predictions=[...],
               confidence_intervals=[...]
           )

8. Return Path
   └─> ForecastResult → forecast_dict → current_result → forecast_data
       └─> Frontend displays business report + data table
```

---

## Key Data Transformations

| Stage | Input | Output | Key Operations |
|-------|-------|--------|----------------|
| **Frontend** | User request | API call | `{session_id, horizon}` |
| **Agent** | DataFrame | dataset_info | Wrap DataFrame in dict |
| **Service** | dataset_info | sanitized_dataset | Validation + sanitization |
| **Feature Eng** | Raw DataFrame | Prophet DataFrame | Semantic mapping, date parsing, regressors |
| **Prophet Exec** | Prophet DataFrame | ForecastResult | Aggregation, prediction, postprocessing |
| **Return** | ForecastResult | forecast_dict | Convert to dict format |

---

## Critical Transformation Points

1. **Date Parsing** (feature_engineering.py:755)
   - Handles DD.MM.YYYY format with `dayfirst=True`
   - Falls back to `format='mixed'` if needed

2. **Target Detection** (feature_engineering.py:623-722)
   - Pattern matching: 'cnt' in 'item_cnt_day'
   - Skips ID columns (ending with '_id')

3. **Data Aggregation** (prophet_executor.py:134-160)
   - Aggregates transaction-level data to daily level
   - Sums numeric columns by date

4. **Regressor Addition** (prophet_executor.py:194)
   - Adds required regressors to future dataframe
   - Uses last known values for future periods

