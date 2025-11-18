# Supply Chain Forecasting System

Production-ready AI forecasting system with automatic model selection, validation, and business interpretation.

## 🚀 Features

- **Automatic Model Selection**: Rule-based model selection based on dataset characteristics
- **Multiple ML Frameworks**: Support for LightGBM, Prophet, XGBoost, CatBoost, and Sklearn models
- **Business Intelligence**: LLM-powered forecast interpretation and recommendations
- **RESTful API**: FastAPI-based API with authentication and rate limiting
- **Streamlit UI**: Interactive web interface for data exploration and forecasting

## 📊 Supported Models

### Active Models

1. **LightGBM Models**
   - `Daily_Shop_Sales_Forecaster` - Daily shop sales forecasting
   - `Monthly_Shop_Sales_Forecaster` - Monthly shop sales forecasting

2. **Prophet Models**
   - `Supply_Chain_Prophet_Forecaster` - Supply chain forecasting with seasonality

3. **XGBoost Models**
   - `XGBoost Multi-Location NumberOfPieces Forecaster` - Multi-location quantity forecasting

4. **CatBoost Models**
   - `Monthly_Shop_Sales_Forecaster_CatBoost` - Monthly sales with automatic categorical handling

5. **Sklearn Models**
   - `HistGradientBoostingRegressor` - Weekly sales forecasting (Superstore model)

### Archived Models

- `LSTM Daily TotalRevenue Forecaster` - Archived to `archive/executors/deprecated/` (2025-11-16)
  - Reason: TensorFlow/Keras compatibility issues, executor moved to archive
  - See `archive/docs/old_documentation/` for details

## 🔧 Installation

```bash
# Clone repository
git clone <repository-url>
cd supply_chain

# Install dependencies
pip install -r requirements.txt

# Initialize database
python app/knowledge_base/relational_kb/init_db.py

# Set up RAG knowledge base (optional)
python app/services/llm/rag_setup.py
```

## 🚀 Quick Start

### Start FastAPI Server

```bash
cd app/api
python -m uvicorn main:app --reload --port 8000
```

API documentation available at: `http://localhost:8000/docs`

### Start Streamlit UI

```bash
streamlit run frontend/streamlit_app/pages/ForecastWithAPI.py
```

## 📖 API Documentation

### Authentication

All endpoints require JWT authentication via Bearer token:

```bash
curl -H "Authorization: Bearer <your-token>" http://localhost:8000/api/v1/models
```

### Key Endpoints

#### 1. Upload Dataset
```http
POST /api/v1/upload
Content-Type: multipart/form-data

file: <CSV/Excel file>
```

#### 2. Analyze Dataset
```http
POST /api/v1/analyze
Content-Type: application/json

{
  "session_id": "<session-id>"
}
```

#### 3. Generate Forecast
```http
POST /api/v1/forecast
Content-Type: application/json

{
  "session_id": "<session-id>",
  "horizon": 30,
  "frequency": "D",
  "model_preference": "fastest"
}
```

#### 4. Chat with AI Agent
```http
POST /api/v1/chat
Content-Type: application/json

{
  "session_id": "<session-id>",
  "message": "Forecast next 30 days"
}
```

#### 5. List Available Models
```http
GET /api/v1/models
```

For complete API documentation, visit: `http://localhost:8000/docs`

## 📁 Project Structure

```
supply_chain/
├── app/
│   ├── api/                    # FastAPI endpoints
│   ├── services/
│   │   ├── inference/          # Model executors
│   │   │   └── executors/      # LightGBM, Prophet, XGBoost, CatBoost, Sklearn
│   │   ├── transformation/     # Feature engineering
│   │   ├── llm/                # LLM services (RAG, interpretation)
│   │   └── knowledge_base_services/  # Knowledge base access
│   └── knowledge_base/         # Rule engine and model metadata
├── models/                     # Trained ML models
├── frontend/                   # Frontend applications
│   └── streamlit_app/          # Streamlit UI
├── archive/                    # Archived components
│   ├── executors/deprecated/   # Archived executors (LSTM)
│   ├── docs/old_documentation/ # Archived documentation
│   └── models/incompatible/    # Incompatible models
└── requirements.txt            # Python dependencies
```

## 🔍 Model Selection

The system uses a rule-based engine to automatically select the best model based on:

- **Data frequency** (daily, weekly, monthly)
- **Dataset characteristics** (seasonality, volatility, categorical features)
- **Data volume** (row count, feature count)
- **Business context** (target variable, entity columns)

See `app/knowledge_base/rule_layer/model_selection_rules.yaml` for rules.

## 🧪 Testing

```bash
# Run API tests
python app/api/test_api.py

# Run integration tests
python tests/integration/test_forecast_flow.py
```

## 📚 Documentation

- **Model Integration Guide**: `docs/MODEL_INTEGRATION_GUIDE.md`
- **API Documentation**: `docs/API_DOCUMENTATION.md`
- **AI Engineer's Guide**: `README_AI_ENGENEERS.md`
- **Archived Components**: `archive/docs/old_documentation/`

## 🤝 Contributing

1. Read `docs/MODEL_INTEGRATION_GUIDE.md` for adding new models
2. Follow the pre-commit hooks (validation scripts run automatically)
3. Update documentation when adding features

## 📝 License

[Your License Here]

## 🆘 Support

For issues or questions:
1. Check `archive/docs/old_documentation/` for deprecated features
2. Review `docs/MODEL_INTEGRATION_GUIDE.md` for integration help
3. Check API documentation at `/docs` endpoint

