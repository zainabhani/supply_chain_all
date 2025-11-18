# API Documentation

## Base URL

```
http://localhost:8000
```

## Authentication

All endpoints require JWT authentication via Bearer token in the Authorization header:

```http
Authorization: Bearer <your-jwt-token>
```

### Getting a Token

Tokens are generated automatically when creating a session or can be obtained via authentication endpoint.

---

## Endpoints

### 1. Health Check

**GET** `/` or `/health`

Returns API health status.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2025-01-16T10:30:00",
  "services": {
    "api": "running",
    "database": "connected",
    "llm": "available"
  }
}
```

---

### 2. List Available Models

**GET** `/api/v1/models`

Returns list of all active forecasting models.

**Response:**
```json
{
  "models": [
    {
      "model_id": 1,
      "model_name": "Daily_Shop_Sales_Forecaster",
      "model_type": "lightgbm",
      "description": "Daily shop sales forecasting",
      "is_active": true
    },
    {
      "model_id": 2,
      "model_name": "Monthly_Shop_Sales_Forecaster",
      "model_type": "lightgbm",
      "description": "Monthly shop sales forecasting",
      "is_active": true
    },
    {
      "model_id": 3,
      "model_name": "Supply_Chain_Prophet_Forecaster",
      "model_type": "prophet",
      "description": "Supply chain forecasting with seasonality",
      "is_active": true
    },
    {
      "model_id": 4,
      "model_name": "XGBoost Multi-Location NumberOfPieces Forecaster",
      "model_type": "xgboost",
      "description": "Multi-location quantity forecasting",
      "is_active": true
    },
    {
      "model_id": 5,
      "model_name": "Monthly_Shop_Sales_Forecaster_CatBoost",
      "model_type": "catboost",
      "description": "Monthly sales with automatic categorical handling",
      "is_active": true
    },
    {
      "model_id": 6,
      "model_name": "HistGradientBoostingRegressor",
      "model_type": "sklearn",
      "description": "Weekly sales forecasting (Superstore model)",
      "is_active": true
    }
  ]
}
```

---

### 3. Upload Dataset

**POST** `/api/v1/upload`

Upload a CSV or Excel file for forecasting.

**Content-Type:** `multipart/form-data`

**Request:**
- `file` (required): CSV or Excel file

**Response:**
```json
{
  "status": "success",
  "session_id": "uuid-here",
  "message": "Dataset uploaded successfully",
  "dataset_info": {
    "row_count": 1000,
    "column_count": 5,
    "columns": ["date", "shop_id", "sales", "category", "region"]
  }
}
```

---

### 4. Analyze Dataset

**POST** `/api/v1/analyze`

Analyze uploaded dataset and get model recommendations.

**Request Body:**
```json
{
  "session_id": "uuid-here"
}
```

**Response:**
```json
{
  "status": "success",
  "validation": {
    "is_valid": true,
    "warnings": [],
    "errors": []
  },
  "compatible_models": [
    {
      "model_name": "Daily_Shop_Sales_Forecaster",
      "model_type": "lightgbm",
      "confidence": 0.85,
      "reasons": ["Daily frequency detected", "Shop ID present"]
    }
  ],
  "selected_model": {
    "model_name": "Daily_Shop_Sales_Forecaster",
    "model_type": "lightgbm",
    "confidence": 0.85
  },
  "recommendations": [
    "Ensure date column is properly formatted",
    "Check for missing values in target column"
  ]
}
```

---

### 5. Generate Forecast

**POST** `/api/v1/forecast`

Generate forecast using the selected model.

**Request Body:**
```json
{
  "session_id": "uuid-here",
  "horizon": 30,
  "frequency": "D",
  "model_preference": "fastest",
  "business_context": {
    "goal": "sales_forecast",
    "time_period": "next_month"
  }
}
```

**Parameters:**
- `session_id` (required): Session ID from upload
- `horizon` (optional): Number of periods to forecast (1-365). Default: 30
- `horizon_periods` (optional): Frequency-aware periods (1-365)
- `frequency` (optional): 'D' (daily), 'W' (weekly), or 'M' (monthly). Default: 'D'
- `model_preference` (optional): 'fastest' or 'robust'. Default: None (auto-select)
- `business_context` (optional): Additional context for model selection

**Response:**
```json
{
  "job_id": "job-uuid-here",
  "status": "processing",
  "message": "Forecast job started"
}
```

**Poll for Results:**
```http
GET /api/v1/forecast/status/{job_id}
```

**Completed Response:**
```json
{
  "job_id": "job-uuid-here",
  "status": "completed",
  "forecast_data": {
    "predictions": [100.5, 102.3, 98.7, ...],
    "confidence_intervals": [
      [85.4, 115.6],
      [87.0, 117.6],
      ...
    ],
    "model_name": "Daily_Shop_Sales_Forecaster",
    "metadata": {
      "forecast_horizon": 30,
      "forecast_start_date": "2025-01-17",
      "forecast_end_date": "2025-02-15",
      "frequency": "daily"
    }
  },
  "business_report": {
    "executive_summary": "Forecast shows 5% growth...",
    "key_insights": [...],
    "recommendations": [...]
  }
}
```

---

### 6. Chat with AI Agent

**POST** `/api/v1/chat`

Interactive chat interface for forecasting queries.

**Request Body:**
```json
{
  "session_id": "uuid-here",
  "message": "Forecast next 30 days"
}
```

**Response:**
```json
{
  "status": "success",
  "message": "I'll generate a 30-day forecast for you...",
  "forecast_data": {
    "predictions": [...],
    "confidence_intervals": [...],
    "model_name": "Daily_Shop_Sales_Forecaster"
  }
}
```

---

### 7. Get Session Information

**GET** `/api/v1/sessions`

List all active sessions.

**Response:**
```json
{
  "sessions": [
    {
      "session_id": "uuid-here",
      "created_at": "2025-01-16T10:00:00",
      "dataset_info": {
        "row_count": 1000,
        "column_count": 5
      }
    }
  ]
}
```

---

## Active Models

### LightGBM Models
- **Daily_Shop_Sales_Forecaster**: Daily shop sales forecasting with lag features
- **Monthly_Shop_Sales_Forecaster**: Monthly shop sales forecasting with rolling statistics

### Prophet Models
- **Supply_Chain_Prophet_Forecaster**: Supply chain forecasting with automatic seasonality detection

### XGBoost Models
- **XGBoost Multi-Location NumberOfPieces Forecaster**: Multi-location quantity forecasting

### CatBoost Models
- **Monthly_Shop_Sales_Forecaster_CatBoost**: Monthly sales with automatic categorical feature handling

### Sklearn Models
- **HistGradientBoostingRegressor**: Weekly sales forecasting for Superstore-style data

## Archived Models

- **LSTM Daily TotalRevenue Forecaster**: Archived (2025-11-16)
  - Executor moved to `archive/executors/deprecated/`
  - See `archive/docs/old_documentation/` for details

## Error Responses

All endpoints return errors in this format:

```json
{
  "detail": "Error message here"
}
```

**Status Codes:**
- `200`: Success
- `400`: Bad Request (invalid parameters)
- `401`: Unauthorized (missing/invalid token)
- `404`: Not Found
- `429`: Too Many Requests (rate limit exceeded)
- `500`: Internal Server Error

## Rate Limiting

API requests are rate-limited per user:
- Default: 100 requests per minute
- Configured via `RATE_LIMIT_PER_MINUTE` environment variable

## Interactive Documentation

Visit `http://localhost:8000/docs` for interactive Swagger UI documentation.

Visit `http://localhost:8000/redoc` for ReDoc documentation.

