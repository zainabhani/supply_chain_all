# 🤖 AI Engineer's Guide to Model Integration

**Quick Start: From Trained Model to Production in 3 Steps**

---

## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [What You Need to Provide](#what-you-need-to-provide)
3. [Step-by-Step Process](#step-by-step-process)
4. [File Structure](#file-structure)
5. [Automation Workflow](#automation-workflow)
6. [Testing Your Integration](#testing-your-integration)
7. [Troubleshooting](#troubleshooting)

---

## 🚀 Quick Start

### 3-Step Integration Process

```bash
# Step 1: Prepare your model files
models/your_model/
├── your_model.pkl                    # ✅ Trained model
├── your_model_feature_schema.json    # ✅ Feature schema
├── model_config.yaml                 # ✅ Configuration (from template)
└── executor.py                       # ✅ Executor implementation

# Step 2: Commit and push
git add models/your_model/
git commit -m "Add new model: Your_Model_Forecaster"
git push

# Step 3: Wait for automation
# GitHub Actions will:
# - Validate your submission ✓
# - Register model in database ✓
# - Update 11+ system files ✓
# - Run tests ✓
# - Create PR for review ✓
```

**That's it!** The automation handles everything else.

---

## 📦 What You Need to Provide

### 1. Trained Model File(s)

**Required:**
- Your trained model in a supported format (`.pkl`, `.h5`, `.cbm`, `.pt`, etc.)
- Saved with joblib, pickle, or your framework's native format

**Example:**
```python
import joblib
joblib.dump(trained_model, 'models/your_model/your_model.pkl')
```

### 2. Feature Schema (Recommended)

**Required for production models:**
- JSON file listing all features the model expects
- Categorical features (if any)
- Feature names in exact order

**Example:** `your_model_feature_schema.json`
```json
{
  "feature_names": [
    "date",
    "shop_id",
    "sales",
    "month",
    "quarter",
    "sales_lag_1",
    "sales_lag_7",
    "roll_mean_7"
  ],
  "categorical_features": [
    "shop_id",
    "quarter"
  ],
  "feature_count": 8,
  "model_version": "1.0.0"
}
```

### 3. Model Configuration (Required)

**Use the provided template:**
```bash
cp templates/model_config_template.yaml models/your_model/model_config.yaml
# Edit to fill in your model's details
```

**Key sections to fill:**
- `model_name`: Your model's name (e.g., "Your_Model_Forecaster")
- `model_type`: Lowercase identifier (e.g., "your_model")
- `file_extensions`: Supported file formats
- `required_columns`: Input data requirements
- `business_terms`: How to explain your model to business users
- `use_cases`: What your model is good for
- `strengths` and `requirements`: Model capabilities and needs

### 4. Executor Implementation (Required)

**Create:** `models/your_model/executor.py`

**Use the provided template:**
```python
# See templates/executor_template.py for complete example

from app.services.inference.base_model_executor import BaseModelExecutor, register_executor, ModelType

@register_executor(ModelType.YOUR_MODEL)
class YourModelExecutor(BaseModelExecutor):
    def load_model(self, model_path: str) -> bool:
        """Load your model"""
        # Your implementation
        
    def validate_input(self, data: pd.DataFrame) -> bool:
        """Validate input data"""
        # Your implementation
        
    def preprocess(self, data: pd.DataFrame, horizon: int = None) -> pd.DataFrame:
        """Preprocess data"""
        # Your implementation
        
    def predict(self, data: pd.DataFrame, horizon: int) -> np.ndarray:
        """Generate predictions"""
        # Your implementation
        
    def postprocess(self, predictions: np.ndarray, horizon: int) -> Dict[str, Any]:
        """Format output"""
        # Your implementation
```

**See:** `docs/Model_Integration_Guide.md` for detailed executor template

---

## 📁 File Structure

Your model directory should look like this:

```
models/your_model/
├── your_model.pkl                       # Trained model (REQUIRED)
├── your_model_feature_schema.json       # Feature schema (REQUIRED)
├── model_config.yaml                    # Configuration (REQUIRED)
├── executor.py                          # Executor class (REQUIRED)
├── your_model_metadata.json             # Metadata (REQUIRED)
├── README.md                            # Model documentation (RECOMMENDED)
└── tests/                               # Test data (OPTIONAL)
    ├── sample_input.csv
    └── expected_output.csv
```

### File Descriptions

| File | Status | Purpose |
|------|--------|---------|
| `your_model.pkl` | **REQUIRED** | Your trained model file |
| `model_config.yaml` | **REQUIRED** | Configuration for automation |
| `executor.py` | **REQUIRED** | Model executor implementation |
| `your_model_feature_schema.json` | **RECOMMENDED** | Feature definitions |
| `your_model_metadata.json` | **OPTIONAL** | Additional metadata |
| `README.md` | **RECOMMENDED** | Model documentation |
| `tests/` | **OPTIONAL** | Test data for validation |

---

## 🔄 Step-by-Step Process

### Step 1: Prepare Your Model

```python
# 1. Train your model
model = YourModel()
model.fit(X_train, y_train)

# 2. Save the model
import joblib
joblib.dump(model, 'models/your_model/your_model.pkl')

# 3. Create feature schema
feature_schema = {
    "feature_names": list(X_train.columns),
    "categorical_features": [col for col in categorical_cols],
    "feature_count": len(X_train.columns),
    "model_version": "1.0.0"
}

import json
with open('models/your_model/your_model_feature_schema.json', 'w') as f:
    json.dump(feature_schema, f, indent=2)
```

### Step 2: Create Configuration

```bash
# Copy template
cp templates/model_config_template.yaml models/your_model/model_config.yaml

# Edit the file - Key sections:
# - model_name: "Your_Model_Forecaster"
# - model_type: "your_model"
# - required_columns: ["date", "sales", ...]
# - target_column: "sales"
# - use_cases: ["daily forecasting", ...]
# - strengths: ["Fast training", ...]
```

### Step 3: Implement Executor

```bash
# Copy template
cp templates/executor_template.py models/your_model/executor.py

# Implement 5 key methods:
# - load_model()      : Load your model file
# - validate_input()  : Check input data
# - preprocess()      : Transform input data
# - predict()         : Generate predictions
# - postprocess()     : Format output
```

**Minimal Example:**

```python
@register_executor(ModelType.YOUR_MODEL)
class YourModelExecutor(BaseModelExecutor):
    def load_model(self, model_path: str) -> bool:
        try:
            self.model = joblib.load(model_path)
            self._is_loaded = True
            return True
        except Exception as e:
            logger.error(f"Load failed: {e}")
            return False
    
    def preprocess(self, data, horizon=None):
        # Add missing features with defaults
        for feature in self.expected_features:
            if feature not in data.columns:
                data[feature] = 0
        return data[self.expected_features]
    
    def predict(self, data, horizon):
        return self.model.predict(data)
```

### Step 4: Commit and Push

```bash
# Add your model directory
git add models/your_model/

# Commit with descriptive message
git commit -m "feat: Add Your_Model_Forecaster for daily sales forecasting

- Trained on 100k samples
- Achieves 92% R² score
- Supports categorical features
- Fast inference (<50ms)"

# Push to trigger automation
git push origin feature/your-model
```

### Step 5: Monitor Automation

GitHub Actions will automatically:

1. **Validate** your submission (2-3 minutes)
   - Check all required files present
   - Validate model_config.yaml schema
   - Verify executor implementation

2. **Register** model in database (1-2 minutes)
   - Run `smart_model_registry.py`
   - Create database entry
   - Link model files

3. **Integrate** into system (3-5 minutes)
   - Update 11+ system files automatically
   - Add to:
     - `base_model_executor.py` (ModelType enum)
     - `__init__.py` (executor import)
     - `model_inference_service.py` (file extensions, type mapping)
     - `feature_engineering.py` (model requirements)
     - `shared_utils.py` (type normalization)
     - `rule_engine.py` (model name resolution)
     - `model_repository.py` (validation)
     - `interpretation_service.py` (business terms)
     - `simplified_forecast_agent.py` (business terms)
     - `rag_setup.py` (knowledge base)
     - And more...

4. **Test** integration (2-3 minutes)
   - Run executor tests
   - Verify system recognition
   - Check end-to-end pipeline

5. **Create PR** (automatic)
   - Review changes
   - All tests included
   - Ready for approval

**Total time: ~10-15 minutes**

---

## 🤖 Automation Workflow

### What Happens Behind the Scenes

```mermaid
graph TD
    A[AI Engineer: Push Code] --> B[GitHub Actions: Validate]
    B --> C{Valid?}
    C -->|No| D[❌ Fail: Fix Issues]
    C -->|Yes| E[Register in Database]
    E --> F[Run Automation Script]
    F --> G[Update 11+ Files]
    G --> H[Run Tests]
    H --> I{Tests Pass?}
    I -->|No| J[❌ Fail: Review Logs]
    I -->|Yes| K[Create PR]
    K --> L[Human Review]
    L --> M{Approved?}
    M -->|Yes| N[✅ Merge to Main]
    M -->|No| O[Request Changes]
    N --> P[🚀 Deploy to Production]
```

### Manual Override (If Needed)

If automation fails or you need manual control:

```bash
# Run validation locally
python scripts/validate_model_submission.py \
    --model-dirs models/your_model

# Run registration locally
python scripts/smart_model_registry.py \
    --model-dir models/your_model \
    --auto-detect

# Run integration locally (dry-run first)
python scripts/automated_model_integration.py \
    --model-config models/your_model/model_config.yaml \
    --dry-run

# Run integration (actual)
python scripts/automated_model_integration.py \
    --model-config models/your_model/model_config.yaml
```

---

## 🧪 Testing Your Integration

### Local Testing Before Push

```bash
# 1. Test executor loading
python -c "
from app.services.inference.base_model_executor import executor_registry
print('Supported types:', executor_registry.list_supported_types())
assert 'your_model' in executor_registry.list_supported_types()
"

# 2. Test model loading
python -c "
from app.services.inference.executors.your_model_executor import YourModelExecutor
from app.services.inference.base_model_executor import ModelMetadata, ModelType

metadata = ModelMetadata(
    model_name='test',
    model_type=ModelType.YOUR_MODEL,
    version='1.0.0',
    target_column='sales',
    required_features=['date', 'sales'],
    optional_features=[],
    frequency='D'
)

executor = YourModelExecutor(metadata)
success = executor.load_model('models/your_model/your_model.pkl')
assert success, 'Model loading failed!'
print('✅ Model loads successfully')
"

# 3. Test end-to-end
pytest tests/test_your_model_executor.py -v
```

### Integration Tests

```python
# tests/test_your_model_executor.py

def test_executor_registration():
    """Test executor is registered"""
    assert 'your_model' in executor_registry.list_supported_types()

def test_model_loading():
    """Test model loads successfully"""
    executor = YourModelExecutor(metadata)
    assert executor.load_model(model_path) == True
    assert executor._is_loaded == True

def test_inference():
    """Test inference pipeline"""
    result = executor.execute(test_data, horizon=7)
    assert result is not None
    assert len(result.predictions) == 7
```

---

## 🔧 Troubleshooting

### Common Issues

#### Issue 1: Validation Fails

**Error:** `model_config.yaml schema validation failed`

**Fix:**
```bash
# Check your config against schema
python scripts/validate_model_submission.py \
    --model-dirs models/your_model \
    --verbose

# Common issues:
# - Missing required fields
# - Wrong data types
# - Invalid enum values
```

#### Issue 2: Executor Not Found

**Error:** `No module named 'your_model_executor'`

**Fix:**
- Ensure `executor.py` exists in model directory
- Check class name matches pattern: `YourModelExecutor`
- Verify `@register_executor(ModelType.YOUR_MODEL)` decorator

#### Issue 3: Model Loading Fails

**Error:** `Failed to load model: [error]`

**Fix:**
```python
# Test loading directly
import joblib
model = joblib.load('models/your_model/your_model.pkl')

# Common issues:
# - Wrong file format
# - Missing dependencies
# - Incompatible library versions
```

#### Issue 4: Feature Mismatch

**Error:** `Feature count mismatch: got X, expected Y`

**Fix:**
- Verify feature_schema.json matches training
- Check feature order is correct
- Ensure preprocessing creates all required features

#### Issue 5: Tests Fail

**Error:** `Integration tests failed`

**Fix:**
```bash
# Run tests locally
pytest tests/test_model_integration.py -v --tb=short

# Check specific test
pytest tests/test_your_model_executor.py::test_name -v

# Enable debug logging
pytest tests/ -v --log-cli-level=DEBUG
```

### Getting Help

1. **Check logs:** GitHub Actions logs show detailed error messages
2. **Review PR comments:** Automation adds helpful comments
3. **Check integration report:** Download artifact for detailed report
4. **Manual testing:** Run scripts locally to debug
5. **Contact team:** Reach out to DevOps/ML Platform team

---

## 📚 Additional Resources

### Documentation

- [Model Integration Guide](docs/Model_Integration_Guide.md) - Complete technical documentation
- [Executor Templates](templates/) - Code templates and examples
- [API Documentation](docs/api/) - System API reference

### Example Models

- **LightGBM:** `models/lightgbm_example/` - Categorical features
- **CatBoost:** `models/catboost_example/` - Auto categorical handling
- **XGBoost:** `models/xgboost_example/` - Simple preprocessing

### Scripts

- `scripts/validate_model_submission.py` - Validation tool
- `scripts/smart_model_registry.py` - Model registration
- `scripts/automated_model_integration.py` - Integration automation
- `scripts/generate_integration_report.py` - Report generator

### Support

- **GitHub Issues:** Report bugs or request features
- **Slack:** #ml-platform channel
- **Email:** ml-platform@company.com

---

## ✅ Checklist for Model Submission

Before pushing your model:

### Pre-Submission

- [ ] Model trained and saved (`.pkl`, `.h5`, etc.)
- [ ] Feature schema created (JSON file)
- [ ] Model configuration completed (`model_config.yaml`)
- [ ] Executor implemented (`executor.py`)
- [ ] All required fields in config filled
- [ ] Business terms defined
- [ ] Use cases documented
- [ ] README created (recommended)

### Testing

- [ ] Model loads successfully locally
- [ ] Executor tests pass
- [ ] Feature count matches training
- [ ] Predictions are reasonable
- [ ] No errors in dry-run integration

### Documentation

- [ ] Model purpose clearly stated
- [ ] Data requirements documented
- [ ] Strengths and limitations noted
- [ ] Maintainer contact info provided
- [ ] Version history started

### Ready to Submit

- [ ] All files in correct directory structure
- [ ] Git commit message is descriptive
- [ ] Reviewed changes before push
- [ ] Notified team of submission

---

## 🎯 Best Practices

### Model File Organization

```
├── app
│   └── services
│       ├── inference
│       │   ├── executors
│       │   │   ├── __pycache__
|       |   |   |── executor.py  # yor model executor
│       │   │   ├── catboost_executor.py
│       │   │   ├── generic_executor.py
├── models/
│   └── forecasting/
│       ├── catboost/  # your model folder
│       │   ├── monthly_shop_sales_predictor_catboost_features.json
│       │   ├── monthly_shop_sales_predictor_catboost_metadata.json
│       │   ├── monthly_shop_sales_predictor_catboost_model.cbm
│       │   └── monthly_shop_sales_predictor_catboost_performance.json

├──      your_model/                    # Your model directory
│        ├── your_model.pkl            # Keep names consistent
│        ├── your_model_feature_schema.json
│        ├── model_config.yaml
│        └── README.md
│
├── lightgbm_baseline/            # Good: descriptive name
├── xgboost_v2/                   # Good: version indicated
└── catboost_experimental/        # Good: status clear
```

### Configuration Best Practices

1. **Be specific in use_cases:**
   ```yaml
   # ❌ Too vague
   use_cases: ["forecasting"]
   
   # ✅ Specific
   use_cases:
     - "daily sales forecasting for retail"
     - "demand prediction with 90+ day history"
     - "multi-category inventory optimization"
   ```

2. **Document requirements clearly:**
   ```yaml
   requirements:
     - "Minimum 90 days historical data"
     - "Daily frequency (no gaps allowed)"
     - "At least one categorical column"
     - "Target column must be numeric"
   ```

3. **Include realistic performance metrics:**
   ```yaml
   performance:
     metrics:
       mae: 125.43      # Real numbers from validation
       rmse: 187.62
       mape: 8.5
     benchmark_dataset: "retail_sales_2024_q3"
   ```

### Executor Best Practices

1. **Robust error handling:**
   ```python
   def load_model(self, model_path: str) -> bool:
       try:
           self.model = joblib.load(model_path)
           self._is_loaded = True
           logger.info(f"✅ Loaded: {model_path}")
           return True
       except Exception as e:
           self._is_loaded = False
           logger.error(f"❌ Load failed: {e}")
           return False
   ```

2. **Clear logging:**
   ```python
   logger.info(f"🔧 Preprocessing: {data.shape}")
   logger.info(f"✅ Preprocessed: {processed.shape}")
   logger.info(f"🎯 Predicting {horizon} periods")
   logger.info(f"✅ Generated {len(predictions)} predictions")
   ```

3. **Validate inputs:**
   ```python
   def validate_input(self, data: pd.DataFrame) -> bool:
       if data.empty:
           logger.error("Empty DataFrame")
           return False
       
       missing = [f for f in self.required_features if f not in data.columns]
       if missing:
           logger.warning(f"Missing features: {missing}")
       
       return True
   ```

---

## 🚀 Quick Reference

### Essential Commands

```bash
# Validate your submission
python scripts/validate_model_submission.py --model-dirs models/your_model

# Register model
python scripts/smart_model_registry.py --model-dir models/your_model --auto-detect

# Test integration (dry-run)
python scripts/automated_model_integration.py \
    --model-config models/your_model/model_config.yaml \
    --dry-run

# Run tests
pytest tests/test_your_model_executor.py -v

# Check integration status
python -c "
from app.services.inference.base_model_executor import executor_registry
print(executor_registry.list_supported_types())
"
```

### File Locations

| What | Where |
|------|-------|
| Your model files | `models/your_model/` |
| Templates | `templates/` |
| Integration docs | `docs/Model_Integration_Guide.md` |
| Automation scripts | `scripts/` |
| Tests | `tests/test_model_integration.py` |
| CI/CD workflow | `.github/workflows/model_integration.yml` |

---

**Questions?** Contact the ML Platform team or check the full documentation.

**Happy integrating!** 🎉