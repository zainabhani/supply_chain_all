# Model Integration Guide

**Comprehensive guide for adding new machine learning models to the Supply Chain Forecasting System**

---

## Table of Contents

1. [Overview](#overview)
2. [File Checklist](#file-checklist)
3. [Executor Creation](#executor-creation)
4. [Registration Steps](#registration-steps)
5. [Feature Engineering Integration](#feature-engineering-integration)
6. [Testing Protocol](#testing-protocol)
7. [Troubleshooting](#troubleshooting)

---

## Overview

The Supply Chain Forecasting System uses a **plugin architecture** that allows adding new ML models without modifying core system code. Each model type requires an **Executor** class that handles:

- Model loading (`.pkl`, `.cbm`, `.h5`, etc.)
- Input validation
- Data preprocessing
- Prediction generation
- Post-processing

### Architecture Pattern

```
ModelInferenceService
    ↓
BaseModelExecutor (Abstract)
    ↓
YourModelExecutor (Concrete Implementation)
    ↓
Model.predict()
```

---

## File Checklist

When adding a new model type, you **must** update these files in the correct order:

### ✅ Phase 1: Core Executor Files (REQUIRED)

| Order | File | Purpose | Changes Required | Priority |
|-------|------|---------|------------------|----------|
| 1 | `app/services/inference/base_model_executor.py` | Base executor class | Add `YOUR_MODEL = "your_model"` to `ModelType` enum | **CRITICAL** |
| 2 | `app/services/inference/executors/your_model_executor.py` | **NEW FILE** | Create executor class implementing all abstract methods | **CRITICAL** |
| 3 | `app/services/inference/__init__.py` | Package initialization | Add import for your executor to `__init__.py` | **CRITICAL** |

### ✅ Phase 2: Service Integration (REQUIRED)

| Order | File | Purpose | Changes Required | Priority |
|-------|------|---------|------------------|----------|
| 4 | `app/services/inference/model_inference_service.py` | Model selection logic | Add file extensions (`extensions` dict) and model type mapping (`model_type_map` dict) | **REQUIRED** |
| 5 | `app/services/transformation/feature_engineering.py` | Feature generation | Add model requirements to `_load_model_requirements()` and create preparation method | **REQUIRED** |

### ✅ Phase 3: System-Wide Integration (REQUIRED)

| Order | File | Purpose | Changes Required | Priority |
|-------|------|---------|------------------|----------|
| 6 | `app/services/shared_utils.py` | Model type normalization | Update `normalize_model_type()` function to handle your model type | **REQUIRED** |
| 7 | `app/knowledge_base/rule_layer/rule_engine.py` | Rule engine model resolution | Add model name aliases to `_resolve_model_name()` method | **REQUIRED** |
| 8 | `app/repositories/model_repository.py` | Model repository validation | Add model name to `_verify_model_exists()` fallback list | **REQUIRED** |

### ✅ Phase 4: LLM Integration (REQUIRED)

| Order | File | Purpose | Changes Required | Priority |
|-------|------|---------|------------------|----------|
| 9 | `app/services/llm/interpretation_service.py` | LLM interpretation service | Add business term mappings to `_convert_to_business_terms()` method | **REQUIRED** |
| 10 | `app/services/llm/simplified_forecast_agent.py` | Forecast agent | Add business term mappings to `_convert_to_business_terms()` method | **REQUIRED** |
| 11 | `app/services/llm/rag_setup.py` | RAG knowledge base | Update `load_forecasting_knowledge()` to include your model in knowledge base | **REQUIRED** |

### 📝 Complete Integration Checklist

Use this checklist to ensure all files are updated:

#### Phase 1: Core Executor (Steps 1-3)
```
☐ 1. Add ModelType.YOUR_MODEL to base_model_executor.py (ModelType enum)
☐ 2. Create app/services/inference/executors/your_model_executor.py
☐ 3. Add import to app/services/inference/__init__.py
☐    - Add: from app.services.inference.executors.your_model_executor import YourModelExecutor
☐    - Add 'YourModelExecutor' to __all__ list
```

#### Phase 2: Service Integration (Steps 4-5)
```
☐ 4. Update model_inference_service.py
☐    - Add file extensions to 'extensions' dict (around line 83)
☐    - Add model type to 'model_type_map' dict (around line 329)
☐ 5. Update feature_engineering.py
☐    - Add model requirements to _load_model_requirements() method
☐    - Add model type case to prepare_data_for_model() method
☐    - Create _prepare_your_model_data() method (if custom features needed)
```

#### Phase 3: System-Wide Integration (Steps 6-8)
```
☐ 6. Update shared_utils.py
☐    - Add model type mappings to normalize_model_type() function
☐ 7. Update rule_engine.py
☐    - Add model name aliases to _resolve_model_name() method (model_name_mapping dict)
☐ 8. Update model_repository.py
☐    - Add model name to valid_model_names list in _verify_model_exists() method
```

#### Phase 4: LLM Integration (Steps 9-11)
```
☐ 9. Update interpretation_service.py
☐    - Add business term mappings to _convert_to_business_terms() method (term_mapping dict)
☐ 10. Update simplified_forecast_agent.py
☐     - Add business term mappings to _convert_to_business_terms() method (term_mapping dict)
☐ 11. Update rag_setup.py
☐     - Update load_forecasting_knowledge() method
☐     - Add your model to "Model Selection Guidelines" section
☐     - Add your model to "Data Quality Requirements" section (if applicable)
☐     - Add your model to "New Model Capabilities" section (if new)
```

#### Phase 5: Testing & Verification
```
☐ 12. Create test file: test_your_model_executor.py
☐ 13. Verify executor registration: executor_registry.list_supported_types()
☐ 14. Test model loading with real model file
☐ 15. Test preprocessing pipeline
☐ 16. Test prediction generation
☐ 17. Test end-to-end inference pipeline
☐ 18. Test model name resolution in rule engine
☐ 19. Test business term conversion in LLM services
```

---

## Executor Creation

### Step 1: Create Executor File

Create a new file: `app/services/inference/executors/your_model_executor.py`

### Step 2: Basic Template

```python
# app/services/inference/executors/your_model_executor.py

"""
YourModel Model Executor
Brief description of your model's specific handling
"""

import pandas as pd
import numpy as np
import joblib  # or model-specific library
import json
import logging
import glob
from pathlib import Path
from typing import Dict, Any, Optional, List

# Import model library (with optional import handling)
try:
    import your_model_library as ym
    YOUR_MODEL_AVAILABLE = True
except ImportError:
    YOUR_MODEL_AVAILABLE = False
    logging.warning("YourModel not installed. Install with: pip install your-model")

from app.services.inference.base_model_executor import (
    BaseModelExecutor, ModelMetadata, ForecastResult,
    ModelType, register_executor
)

logger = logging.getLogger(__name__)


@register_executor(ModelType.YOUR_MODEL)
class YourModelExecutor(BaseModelExecutor):
    """
    YourModel Model Executor
    Description of how your model handles data
    """

    def __init__(self, metadata: ModelMetadata):
        super().__init__(metadata)
        self.model_path: Optional[str] = None
        self.model_dir: Optional[Path] = None
        self.feature_schema: Optional[Dict[str, Any]] = None
        # Add model-specific attributes here

    def load_model(self, model_path: str) -> bool:
        """Load your model from file"""
        try:
            if not YOUR_MODEL_AVAILABLE:
                logger.error("❌ YourModel is not installed")
                self._is_loaded = False
                return False

            # Store paths
            self.model_path = model_path
            self.model_dir = Path(model_path).parent

            # Load model (adapt to your model's loading method)
            model_path_obj = Path(model_path)
            file_extension = model_path_obj.suffix.lower()

            if file_extension == '.pkl':
                self.model = joblib.load(model_path)
            elif file_extension == '.your_format':
                self.model = ym.load_model(model_path)
            else:
                # Try default method
                self.model = joblib.load(model_path)

            # Load feature schema if available
            schema_path = self.model_dir / f"{model_path_obj.stem}_feature_schema.json"
            if schema_path.exists():
                with open(schema_path, 'r') as f:
                    self.feature_schema = json.load(f)
                logger.info(f"✅ Loaded feature schema from {schema_path}")

            # ✅ CRITICAL: Set _is_loaded flag
            self._is_loaded = True
            logger.info(f"✅ YourModel loaded: {model_path}")
            return True

        except Exception as e:
            self._is_loaded = False
            logger.error(f"❌ Failed to load YourModel: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return False

    def validate_input(self, data: pd.DataFrame) -> bool:
        """Validate input data has required features"""
        try:
            logger.info(f"🔎 Validating input: shape={data.shape}")

            # Check required features
            if self.feature_schema:
                expected_features = self.feature_schema.get('feature_names', [])
                missing = [f for f in expected_features if f not in data.columns]
                if missing:
                    logger.warning(f"⚠️ Missing features: {missing}")

            logger.info(f"✅ Input validated: {data.shape}")
            return True

        except Exception as e:
            logger.error(f"❌ Input validation failed: {e}")
            return False

    def preprocess(self, data: pd.DataFrame, horizon: int = None) -> pd.DataFrame:
        """Preprocess data for your model"""
        try:
            logger.info("🔧 Preprocessing start")

            # Get expected features
            expected_features = []
            if self.feature_schema:
                expected_features = self.feature_schema.get('feature_names', [])
            elif hasattr(self.model, 'feature_names_'):
                expected_features = list(self.model.feature_names_)

            # Add missing features with defaults
            for feature in expected_features:
                if feature not in data.columns:
                    data[feature] = 0.0

            # Reorder columns to match training order
            if expected_features:
                final_columns = expected_features + [
                    f for f in data.columns if f not in expected_features
                ]
                data = data[final_columns]

            logger.info(f"   Processed shape: {data.shape}")
            return data

        except Exception as e:
            logger.error(f"❌ Preprocessing failed: {e}")
            raise

    def predict(self, preprocessed_data: pd.DataFrame, horizon: int) -> np.ndarray:
        """Generate predictions"""
        try:
            logger.info(f"🔮 Prediction start: shape={preprocessed_data.shape}")

            # Get expected features
            expected_features = []
            if self.feature_schema:
                expected_features = self.feature_schema.get('feature_names', [])
            elif hasattr(self.model, 'feature_names_'):
                expected_features = list(self.model.feature_names_)

            # Ensure correct feature order
            if expected_features:
                preprocessed_data = preprocessed_data[expected_features]

            # Generate predictions
            predictions = self.model.predict(preprocessed_data)
            predictions = np.array(predictions).flatten()

            logger.info(f"✅ Predictions generated: {len(predictions)}")
            return predictions

        except Exception as e:
            logger.error(f"❌ Prediction failed: {e}")
            raise

    def postprocess(self, predictions: np.ndarray, horizon: int) -> Dict[str, Any]:
        """Format predictions for output"""
        try:
            # Handle multi-step predictions
            if len(predictions) > horizon:
                predictions = predictions[-horizon:]

            return {
                'predictions': predictions.tolist(),
                'horizon': horizon,
                'model_type': 'your_model',
                'confidence_intervals': None  # Add if your model supports it
            }
        except Exception as e:
            logger.error(f"❌ Postprocessing failed: {e}")
            raise
```

### Step 3: Model-Specific Adaptations

#### For Models with Categorical Features (like LightGBM)

```python
def preprocess(self, data: pd.DataFrame, horizon: int = None) -> pd.DataFrame:
    """Preprocess with categorical feature handling"""
    # ... basic preprocessing ...
    
    # Convert categorical features
    categorical_features = self._get_categorical_features()
    if categorical_features:
        for col in categorical_features:
            if col in data.columns:
                data[col] = data[col].astype('category')
    
    return data

def _get_categorical_features(self) -> List[str]:
    """Extract categorical features from schema"""
    if self.feature_schema:
        return self.feature_schema.get('categorical_features', [])
    return []
```

#### For Models with Automatic Categorical Handling (like CatBoost)

```python
def preprocess(self, data: pd.DataFrame, horizon: int = None) -> pd.DataFrame:
    """CatBoost handles categoricals automatically"""
    # ... basic preprocessing ...
    # No explicit categorical conversion needed
    return data
```

#### For Time Series Models (like Prophet)

```python
def preprocess(self, data: pd.DataFrame, horizon: int = None) -> pd.DataFrame:
    """Prophet requires specific date format"""
    processed = data.copy()
    
    # Ensure date column is datetime
    if 'date' in processed.columns:
        processed['ds'] = pd.to_datetime(processed['date'])
        processed = processed.drop('date', axis=1)
    
    # Rename target column
    if 'sales' in processed.columns:
        processed['y'] = processed['sales']
        processed = processed.drop('sales', axis=1)
    
    return processed
```

### Step 4: Feature Schema Mapping

If your model was trained with different feature names than inference data:

```python
def map_features_to_training_schema(self, data: pd.DataFrame) -> pd.DataFrame:
    """Map inference features to training schema"""
    mapped = data.copy()
    
    # Map target column
    if 'sales' in mapped.columns and 'monthly_sales' not in mapped.columns:
        mapped['monthly_sales'] = mapped['sales']
    
    # Create missing features with defaults
    if 'avg_monthly_price' not in mapped.columns:
        mapped['avg_monthly_price'] = mapped.get('avg_price', 100.0)
    
    # ... more mappings ...
    
    return mapped

def preprocess(self, data: pd.DataFrame, horizon: int = None) -> pd.DataFrame:
    """Preprocess with feature mapping"""
    # Step 1: Map features
    processed = self.map_features_to_training_schema(data)
    
    # Step 2: Align with expected features
    # ... rest of preprocessing ...
    
    return processed
```

---

## Registration Steps

### Step 1: Add ModelType Enum Value

**File:** `app/services/inference/base_model_executor.py`

```python
class ModelType(Enum):
    """Supported model types"""
    LIGHTGBM = "lightgbm"
    PROPHET = "prophet"
    # LSTM = "lstm"  # ARCHIVED: LSTM executor moved to archive/executors/deprecated/ (2025-11-16)
    XGBOOST = "xgboost"
    CATBOOST = "catboost"
    SKLEARN = "sklearn"
    YOUR_MODEL = "your_model"  # ← ADD THIS
    CUSTOM = "custom"
```

### Step 2: Add Import to Package Init

**File:** `app/services/inference/__init__.py`

```python
# Import all executors to ensure they register themselves
from app.services.inference.executors.lightgbm_executor import LightGBMExecutor
from app.services.inference.executors.prophet_executor import ProphetExecutor
# LSTM executor archived to archive/executors/deprecated/ (2025-11-16)
# from app.services.inference.executors.lstm_executor import LSTMExecutor
from app.services.inference.executors.xgboost_executor import XGBoostExecutor
from app.services.inference.executors.catboost_executor import CatBoostExecutor
from app.services.inference.executors.sklearn_executor import SklearnExecutor
from app.services.inference.executors.your_model_executor import YourModelExecutor  # ← ADD THIS
from app.services.inference.executors.generic_executor import GenericExecutor

__all__ = [
    'LightGBMExecutor',
    'ProphetExecutor', 
    # 'LSTMExecutor',  # ARCHIVED: moved to archive/executors/deprecated/
    'XGBoostExecutor',
    'CatBoostExecutor',
    'SklearnExecutor',
    'YourModelExecutor',  # ← ADD THIS
    'GenericExecutor',
    'executor_registry'
]
```

### Step 3: Update Model Inference Service (REQUIRED)

**File:** `app/services/inference/model_inference_service.py`

#### 3.1: Add File Extension Mappings

Find the `extensions` dictionary (around line 83-90) and add your model:

```python
# Around line 80-90 in load_model_from_metadata method
extensions = {
    ModelType.LIGHTGBM: ['.txt', '.lgb', '.model'],
    ModelType.PROPHET: ['.pkl', '.pickle', '.json'],
    # ModelType.LSTM: ['.h5', '.keras', '.pt'],  # ARCHIVED: LSTM executor archived (2025-11-16)
    ModelType.XGBOOST: ['.joblib', '.pkl', '.pickle', '.json', '.model', '.ubj'],
    ModelType.CATBOOST: ['.cbm', '.pkl'],
    ModelType.SKLEARN: ['.pkl', '.joblib', '.pickle'],
    ModelType.YOUR_MODEL: ['.pkl', '.your_format'],  # ← ADD THIS
}
```

#### 3.2: Add Model Type Mapping

Find the `model_type_map` dictionary (around line 329-338) and add your model:

```python
# Around line 325-340 in get_executor_from_model_info method
model_type_map = {
    'lightgbm': ModelType.LIGHTGBM,
    'prophet': ModelType.PROPHET,
    # 'lstm': ModelType.LSTM,  # ARCHIVED: LSTM executor archived (2025-11-16)
    'xgboost': ModelType.XGBOOST,
    'catboost': ModelType.CATBOOST,
    'sklearn': ModelType.SKLEARN,
    'histgradientboosting': ModelType.SKLEARN,  # Alias
    'your_model': ModelType.YOUR_MODEL,  # ← ADD THIS
    'your_model_alias': ModelType.YOUR_MODEL,  # Add aliases as needed
    'custom': ModelType.CUSTOM
}
```

### Step 4: Update Shared Utilities (REQUIRED)

**File:** `app/services/shared_utils.py`

Update the `normalize_model_type()` function to handle your model type:

```python
def normalize_model_type(db_model_type: str) -> str:
    """
    Normalize database model types to executor-compatible types
    UPDATED: Includes your new model type
    """
    
    type_mapping = {
        # ... existing mappings ...
        'catboost_regression': 'catboost',
        'catboost': 'catboost',
        'sklearn': 'sklearn',
        'histgradientboosting': 'sklearn',
        
        # NEW: Add your model type mappings
        'your_model_regression': 'your_model',
        'your_model': 'your_model',
        'yourmodel': 'your_model',  # Handle variations
        
        # Fallback
        'custom': 'custom',
        'unknown': 'custom'
    }
    
    normalized = type_mapping.get(db_model_type.lower(), 'custom')
    
    if normalized != db_model_type:
        logger.info(f"🔄 Normalized model type: '{db_model_type}' → '{normalized}'")
    
    return normalized
```

### Step 5: Update Rule Engine (REQUIRED)

**File:** `app/knowledge_base/rule_layer/rule_engine.py`

Update the `_resolve_model_name()` method to include your model aliases:

```python
def _resolve_model_name(self, rule_model_name: str) -> Optional[str]:
    """
    Resolve rule model names to actual database model names
    UPDATED: Includes your new model
    """
    
    model_name_mapping = {
        # ... existing mappings ...
        'CatBoost': 'Monthly_Shop_Sales_Forecaster_CatBoost',
        'catboost': 'Monthly_Shop_Sales_Forecaster_CatBoost',
        'Sklearn': 'HistGradientBoostingRegressor',
        'sklearn': 'HistGradientBoostingRegressor',
        
        # NEW: Add your model name mappings
        'YourModel': 'Your_Model_Forecaster',
        'yourmodel': 'Your_Model_Forecaster',
        'your_model': 'Your_Model_Forecaster',
        
        # ... rest of method ...
    }
    
    # Exact match (most common case)
    if rule_model_name in model_name_mapping:
        resolved = model_name_mapping[rule_model_name]
        logger.info(f"🔀 Legacy name resolved: '{rule_model_name}' → '{resolved}'")
        return resolved
    
    # Assume exact database name
    logger.debug(f"✅ Using exact model name: '{rule_model_name}'")
    return rule_model_name
```

### Step 6: Update Model Repository (REQUIRED)

**File:** `app/repositories/model_repository.py`

Update the `_verify_model_exists()` method to include your model name:

```python
def _verify_model_exists(self, model_name: str) -> bool:
    """Verify that a model exists in the database - UPDATED with new models"""
    try:
        if self:
            model_info = self.get_model_by_name(model_name)
            return model_info is not None
        
        # Fallback: Check if model name looks reasonable
        valid_model_names = [
            "Daily_Shop_Sales_Forecaster",
            "Monthly_Shop_Sales_Forecaster", 
            # "LSTM Daily TotalRevenue Forecaster",  # ARCHIVED: LSTM executor archived (2025-11-16)
            "Supply_Chain_Prophet_Forecaster",
            "XGBoost Multi-Location NumberOfPieces Forecaster",
            "Monthly_Shop_Sales_Forecaster_CatBoost",
            "HistGradientBoostingRegressor",
            "Your_Model_Forecaster"  # ← ADD THIS
        ]
        return model_name in valid_model_names
        
    except Exception as e:
        logger.warning(f"⚠️ Could not verify model existence for {model_name}: {e}")
        return False
```

### Step 7: Update LLM Interpretation Service (REQUIRED)

**File:** `app/services/llm/interpretation_service.py`

Update the `_convert_to_business_terms()` method:

```python
def _convert_to_business_terms(self, text: str) -> str:
    """Convert technical terms to business language - UPDATED with new models"""
    term_mapping = {
        # ... existing mappings ...
        'catboost': 'automatic category intelligence',
        'sklearn': 'ensemble learning system',
        'histgradientboosting': 'gradient intelligence engine',
        
        # NEW: Add your model business terms
        'yourmodel': 'intelligent forecasting system',  # Choose appropriate business term
        'your_model': 'intelligent forecasting system',
        
        # ... existing technical terms ...
        'categorical features': 'category-based patterns',
        'gradient boosting': 'progressive learning algorithm',
    }
    
    text_lower = text.lower()
    for tech_term, business_term in term_mapping.items():
        if tech_term in text_lower:
            import re
            pattern = re.compile(re.escape(tech_term), re.IGNORECASE)
            text = pattern.sub(business_term, text)
    
    return text
```

### Step 8: Update Forecast Agent (REQUIRED)

**File:** `app/services/llm/simplified_forecast_agent.py`

Update the `_convert_to_business_terms()` method (same pattern as Step 7):

```python
def _convert_to_business_terms(self, text: str) -> str:
    """Convert technical terms to business language - UPDATED with new models"""
    term_mapping = {
        # ... same mappings as interpretation_service.py ...
        # Include your model business terms here too
    }
    # ... rest of method ...
```

### Step 9: Update RAG Knowledge Base (REQUIRED)

**File:** `app/services/llm/rag_setup.py`

Update the `load_forecasting_knowledge()` method:

```python
def load_forecasting_knowledge(self) -> List[Document]:
    """Load general forecasting domain knowledge - UPDATED with new models"""
    print("📚 Loading forecasting domain knowledge...")
    
    knowledge_base = [
        # ... existing knowledge items ...
        
        {
            "title": "Model Selection Guidelines - UPDATED",
            "content": """
Choosing the right forecasting model:

# ... existing models ...

YourModel: Best for [describe your model's strengths]
- Requires: [list requirements]
- Use when: [list use cases]

# ... rest of guidelines ...
"""
        },
        
        {
            "title": "Data Quality Requirements - UPDATED",
            "content": """
# ... existing content ...

Model-specific considerations:
- YourModel: [add specific considerations]
- ... other models ...
"""
        },
        
        {
            "title": "New Model Capabilities",
            "content": """
Recent model additions and their strengths:

YourModel Models:
- [Feature 1]
- [Feature 2]
- Best for: [use case]
- Requires: [requirements]

# ... rest of capabilities ...
"""
        }
    ]
    
    # ... rest of method ...
```

### Step 10: Verify Registration

After completing all steps, verify the integration:

```python
from app.services.inference.base_model_executor import executor_registry

# Check if your model is registered
supported_types = executor_registry.list_supported_types()
print(f"Supported types: {supported_types}")
assert 'your_model' in supported_types, "Your model is not registered!"

# Test executor creation
from app.services.inference.base_model_executor import ModelType, ModelMetadata
metadata = ModelMetadata(
    model_name="test_model",
    model_type=ModelType.YOUR_MODEL,
    version="1.0.0",
    target_column="sales",
    required_features=["date", "sales"],
    optional_features=[],
    frequency="D"
)

executor = executor_registry.get_executor(ModelType.YOUR_MODEL, metadata)
assert executor is not None, "Executor creation failed!"
print("✅ Your model is fully integrated!")
```

---

## Feature Engineering Integration

### When to Add Model Requirements

Add model requirements if your model needs:
- **Custom feature engineering** (lags, rolling stats, etc.)
- **Specific column names** (e.g., Prophet needs `ds` and `y`)
- **Data aggregation** (e.g., daily → monthly)
- **Special preprocessing** (normalization, encoding)

### Step 1: Add Model Requirements

**File:** `app/services/transformation/feature_engineering.py`

Find the `_load_model_requirements()` method and add your model:

```python
def _load_model_requirements(self) -> Dict[str, Any]:
    """Load model-specific input requirements"""
    return {
        # ... existing models ...
        
        "Your_Model_Forecaster": {  # ← ADD THIS
            "type": "your_model",  # Must match ModelType enum value
            "required_columns": ["date", "sales"],
            "target_column": "sales",
            "feature_engineering": "extensive_lags",  # or "basic", "monthly_lags", etc.
            "preprocessing": "categorical_encoding",  # or "none", "normalization"
            "frequency": "daily",  # or "monthly", "weekly"
            "column_mapping": {
                "date_columns": "date",
                "target_columns": "sales",
                "entity_columns": "shop_id"  # if applicable
            }
        },
    }
```

### Step 2: Add Feature Engineering Method (If Needed)

If you need custom feature engineering, add a method in `feature_engineering.py`:

```python
def _prepare_your_model_features(
    self, 
    data: pd.DataFrame, 
    entity_col: Optional[str] = None,
    target_col: Optional[str] = None
) -> pd.DataFrame:
    """
    Generate features specific to your model
    """
    df = data.copy()
    
    # Temporal features
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df['month'] = df['date'].dt.month
        df['year'] = df['date'].dt.year
        df['quarter'] = df['date'].dt.quarter
    
    # Lag features
    if entity_col and target_col:
        df[f'{target_col}_lag_1'] = df.groupby(entity_col)[target_col].shift(1)
        df[f'{target_col}_lag_7'] = df.groupby(entity_col)[target_col].shift(7)
    
    # Rolling statistics
    if entity_col and target_col:
        df['roll_mean_7'] = df.groupby(entity_col)[target_col].transform(
            lambda x: x.rolling(7, min_periods=1).mean()
        )
    
    # Fill NaN values
    df = df.fillna(0)
    
    return df
```

### Step 3: Integrate into Preprocessing Pipeline

In `_prepare_lightgbm_data()` or create a new `_prepare_your_model_data()` method:

```python
def _prepare_your_model_data(
    self, 
    data: pd.DataFrame,
    model_name: str,
    **kwargs
) -> pd.DataFrame:
    """
    Prepare data for your model
    """
    # Get model requirements
    requirements = self.model_requirements.get(model_name, {})
    
    # Detect columns
    date_col = self._detect_date_column(data, requirements)
    target_col = self._detect_target_column(data, requirements)
    entity_col = self._detect_entity_column(data, requirements)
    
    # Generate features
    processed = self._prepare_your_model_features(
        data, 
        entity_col=entity_col,
        target_col=target_col
    )
    
    return processed
```

Then add a case in the main preprocessing method:

```python
if model_name in ["Your_Model_Forecaster"]:
    return self._prepare_your_model_data(data, model_name, **kwargs)
```

---

## Testing Protocol

After completing all integration steps, perform comprehensive testing:

### Step 1: Create Test File

Create: `test_your_model_executor.py`

### Step 2: Basic Tests

```python
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from app.services.inference.base_model_executor import (
    ModelMetadata, ModelType, executor_registry
)
from app.services.inference.executors.your_model_executor import YourModelExecutor


def test_executor_registration():
    """Test that executor is registered"""
    supported_types = executor_registry.list_supported_types()
    assert 'your_model' in supported_types
    print("✅ Executor registered successfully")


def test_executor_initialization():
    """Test executor initialization"""
    metadata = ModelMetadata(
        model_name="test_model",
        model_type=ModelType.YOUR_MODEL,
        version="1.0.0",
        target_column="sales",
        required_features=["date", "sales"],
        optional_features=[],
        frequency="D",
        supports_multistep=True
    )
    
    executor = YourModelExecutor(metadata)
    assert executor.metadata.model_name == "test_model"
    assert executor._is_loaded == False
    print("✅ Executor initialized successfully")


def test_model_loading(tmp_path):
    """Test model loading"""
    # Create a dummy model file
    model_path = tmp_path / "test_model.pkl"
    
    # Save a simple model (adapt to your model type)
    import joblib
    from sklearn.linear_model import LinearRegression
    model = LinearRegression()
    joblib.dump(model, model_path)
    
    # Create feature schema
    schema_path = tmp_path / "test_model_feature_schema.json"
    schema = {
        "feature_names": ["date", "sales"],
        "categorical_features": []
    }
    import json
    with open(schema_path, 'w') as f:
        json.dump(schema, f)
    
    # Load model
    metadata = ModelMetadata(
        model_name="test_model",
        model_type=ModelType.YOUR_MODEL,
        version="1.0.0",
        target_column="sales",
        required_features=["date", "sales"],
        optional_features=[],
        frequency="D"
    )
    
    executor = YourModelExecutor(metadata)
    success = executor.load_model(str(model_path))
    
    assert success == True
    assert executor._is_loaded == True
    assert executor.model is not None
    print("✅ Model loaded successfully")


def test_input_validation():
    """Test input validation"""
    metadata = ModelMetadata(
        model_name="test_model",
        model_type=ModelType.YOUR_MODEL,
        version="1.0.0",
        target_column="sales",
        required_features=["date", "sales"],
        optional_features=[],
        frequency="D"
    )
    
    executor = YourModelExecutor(metadata)
    
    # Valid data
    data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=10),
        'sales': np.random.randn(10)
    })
    
    assert executor.validate_input(data) == True
    print("✅ Input validation works")


def test_preprocessing():
    """Test preprocessing"""
    metadata = ModelMetadata(
        model_name="test_model",
        model_type=ModelType.YOUR_MODEL,
        version="1.0.0",
        target_column="sales",
        required_features=["date", "sales", "feature1"],
        optional_features=[],
        frequency="D"
    )
    
    executor = YourModelExecutor(metadata)
    
    # Create feature schema
    executor.feature_schema = {
        "feature_names": ["date", "sales", "feature1"]
    }
    
    data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=5),
        'sales': [1, 2, 3, 4, 5]
    })
    
    processed = executor.preprocess(data, horizon=3)
    
    assert 'feature1' in processed.columns
    assert len(processed.columns) >= 3
    print("✅ Preprocessing works")


def test_end_to_end_pipeline(tmp_path):
    """Test full pipeline"""
    # Setup model and schema (similar to test_model_loading)
    model_path = tmp_path / "test_model.pkl"
    # ... create model and schema ...
    
    # Create executor
    metadata = ModelMetadata(
        model_name="test_model",
        model_type=ModelType.YOUR_MODEL,
        version="1.0.0",
        target_column="sales",
        required_features=["date", "sales"],
        optional_features=[],
        frequency="D"
    )
    
    executor = YourModelExecutor(metadata)
    executor.load_model(str(model_path))
    
    # Prepare data
    data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=10),
        'sales': np.random.randn(10) + 100
    })
    
    # Execute pipeline
    result = executor.execute(data, horizon=5)
    
    assert result is not None
    assert hasattr(result, 'predictions')
    assert len(result.predictions) == 5
    print("✅ End-to-end pipeline works")


if __name__ == "__main__":
    test_executor_registration()
    test_executor_initialization()
    # test_model_loading()  # Requires model file
    test_input_validation()
    test_preprocessing()
    # test_end_to_end_pipeline()  # Requires model file
    print("\n✅ All tests passed!")
```

### Step 3: Run Tests

```bash
# Run specific test file
pytest test_your_model_executor.py -v

# Run with coverage
pytest test_your_model_executor.py --cov=app.services.inference.executors.your_model_executor
```

### Step 4: Integration Test

Test with actual model file:

```python
def test_real_model_inference():
    """Test with real model file"""
    from app.services.inference.model_inference_service import ModelInferenceService
    
    service = ModelInferenceService()
    
    # Load your model
    model_path = "models/forecasting/your_model/your_model.pkl"
    
    # Create metadata
    metadata = ModelMetadata(
        model_name="Your_Model_Forecaster",
        model_type=ModelType.YOUR_MODEL,
        version="1.0.0",
        target_column="sales",
        required_features=["date", "sales"],
        optional_features=[],
        frequency="D"
    )
    
    # Load and execute
    executor = service.load_executor(metadata, model_path)
    # ... rest of test ...
```

### Step 5: System-Wide Verification Tests

After integration, verify all system components recognize your model:

```python
def test_system_integration():
    """Test that all system components recognize your model"""
    
    # 1. Test executor registry
    from app.services.inference.base_model_executor import executor_registry
    assert 'your_model' in executor_registry.list_supported_types()
    
    # 2. Test model type normalization
    from app.services.shared_utils import normalize_model_type
    assert normalize_model_type('your_model') == 'your_model'
    assert normalize_model_type('your_model_regression') == 'your_model'
    
    # 3. Test rule engine model name resolution
    from app.knowledge_base.rule_layer.rule_engine import RuleEngine
    rule_engine = RuleEngine()
    resolved = rule_engine._resolve_model_name('yourmodel')
    assert resolved == 'Your_Model_Forecaster'  # or appropriate name
    
    # 4. Test model repository validation
    from app.repositories.model_repository import ModelRepository
    repo = ModelRepository()
    # Test with known model name from valid_model_names list
    
    # 5. Test business term conversion
    from app.services.llm.interpretation_service import InterpretationService
    service = InterpretationService()
    converted = service._convert_to_business_terms("Using yourmodel for forecasting")
    assert 'yourmodel' not in converted.lower()  # Should be converted
    
    print("✅ All system components recognize your model!")
```

### Step 6: End-to-End Pipeline Test

Test the complete inference pipeline:

```python
def test_end_to_end_pipeline():
    """Test complete inference pipeline from data to forecast"""
    from app.services.inference.model_inference_service import ModelInferenceService
    from app.services.transformation.feature_engineering import FeatureEngineering
    import pandas as pd
    
    # Initialize services
    inference_service = ModelInferenceService()
    feature_engineering = FeatureEngineering()
    
    # Create test data
    data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=30),
        'sales': [100 + i * 2 for i in range(30)]
    })
    
    # Test feature engineering
    processed = feature_engineering.prepare_data_for_model(
        data, 
        model_name="Your_Model_Forecaster",
        forecast_horizon=7
    )
    assert processed is not None
    assert len(processed) > 0
    
    # Test inference (requires actual model file)
    # result = inference_service.generate_forecast(
    #     data=data,
    #     model_name="Your_Model_Forecaster",
    #     forecast_horizon=7
    # )
    # assert result is not None
    
    print("✅ End-to-end pipeline works!")
```

---

## Troubleshooting

### Common Issues and Solutions

#### 1. Executor Not Registered

**Error:**
```
ValueError: No executor registered for ModelType.YOUR_MODEL
```

**Solution:**
- ✅ Check `@register_executor(ModelType.YOUR_MODEL)` decorator is present
- ✅ Verify import in `app/services/inference/__init__.py`
- ✅ Ensure `ModelType.YOUR_MODEL` exists in enum
- ✅ Restart Python interpreter to reload imports

#### 2. Model Loading Fails

**Error:**
```
❌ Failed to load YourModel: ...
```

**Solution:**
- ✅ Check file path is correct
- ✅ Verify file extension is supported
- ✅ Check model library is installed: `pip install your-model`
- ✅ Test loading directly: `your_model_library.load_model(path)`
- ✅ Check `_is_loaded` flag is set correctly

#### 3. Feature Count Mismatch

**Error:**
```
ValueError: Feature count mismatch: got X, expected Y
```

**Solution:**
- ✅ Verify feature schema file exists and matches training
- ✅ Check `_get_expected_features()` returns correct features
- ✅ Ensure preprocessing creates all required features
- ✅ Use feature mapping if training/inference names differ
- ✅ Check feature ordering matches training

#### 4. Categorical Feature Issues

**Error (LightGBM):**
```
ValueError: train and valid dataset categorical_feature do not match
```

**Solution:**
- ✅ Convert categorical features to `category` dtype
- ✅ Use `DataFrame.astype(dict)` for reliable conversion
- ✅ Verify categorical features match training schema
- ✅ For CatBoost: features are handled automatically

#### 5. Prediction Errors

**Error:**
```
AttributeError: 'YourModel' object has no attribute 'predict'
```

**Solution:**
- ✅ Verify model has `predict()` method
- ✅ Check input format matches training format
- ✅ Ensure features are in correct order
- ✅ Verify data types match training (numeric vs categorical)

#### 6. Feature Schema Not Found

**Warning:**
```
⚠️ No feature schema found
```

**Solution:**
- ✅ Create `{model_name}_feature_schema.json` in model directory
- ✅ Include `feature_names` and `categorical_features` keys
- ✅ Place schema file next to model file
- ✅ Use alternative schema file patterns if needed

#### 7. Import Errors

**Error:**
```
ImportError: cannot import name 'YourModelExecutor'
```

**Solution:**
- ✅ Check file name matches class name
- ✅ Verify `__init__.py` import is correct
- ✅ Ensure no circular imports
- ✅ Check Python path includes project root

#### 8. Preprocessing Fails

**Error:**
```
❌ Preprocessing failed: ...
```

**Solution:**
- ✅ Check input data has required columns
- ✅ Verify feature mapping logic is correct
- ✅ Ensure missing features are created with defaults
- ✅ Check for NaN/infinity values
- ✅ Verify data types are correct

### Debug Checklist

When debugging, check:

```
☐ Executor is registered: executor_registry.list_supported_types()
☐ Model loads successfully: executor.load_model(path) returns True
☐ _is_loaded flag is True: executor._is_loaded == True
☐ Input validation passes: executor.validate_input(data) == True
☐ Feature count matches: len(processed.columns) == len(expected_features)
☐ Feature order matches: list(processed.columns) == expected_features
☐ Data types are correct: processed.dtypes
☐ No NaN/inf values: processed.isnull().sum(), np.isinf(processed).sum()
☐ Categorical features converted (if needed): processed[cat_col].dtype == 'category'
☐ Model.predict() works: model.predict(test_data)
```

### Debug Logging

Enable detailed logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Or for specific logger
logger = logging.getLogger('app.services.inference.executors.your_model_executor')
logger.setLevel(logging.DEBUG)
```

### Feature Tracking

Use feature tracking logs to debug:

```python
logger.info(f"🔍 [FEATURE TRACKING] Entry - Feature count: {len(data.columns)}")
logger.info(f"🔍 [FEATURE TRACKING] After preprocessing - Feature count: {len(processed.columns)}")
logger.info(f"🔍 [FEATURE TRACKING] Expected features: {expected_features}")
logger.info(f"🔍 [FEATURE TRACKING] Available features: {list(data.columns)}")
```

---

## Quick Reference

### File Paths

```
app/services/inference/
├── base_model_executor.py       # Add ModelType enum value
├── __init__.py                  # Add executor import
├── executors/
│   ├── your_model_executor.py   # NEW: Create executor
│   ├── lightgbm_executor.py     # Reference example
│   └── catboost_executor.py     # Reference example
└── model_inference_service.py   # Add file extensions (optional)

app/services/transformation/
└── feature_engineering.py       # Add model requirements (if needed)
```

### Key Methods to Implement

| Method | Purpose | Return Type |
|--------|---------|-------------|
| `load_model()` | Load model from file | `bool` |
| `validate_input()` | Check input validity | `bool` |
| `preprocess()` | Transform input data | `pd.DataFrame` |
| `predict()` | Generate predictions | `np.ndarray` |
| `postprocess()` | Format output | `Dict[str, Any]` |

### Registration Pattern

```python
@register_executor(ModelType.YOUR_MODEL)
class YourModelExecutor(BaseModelExecutor):
    # Implementation
```

### Testing Command

```bash
pytest test_your_model_executor.py -v --tb=short
```

---

## Examples

### Reference Implementations

1. **CatBoost Executor** - `app/services/inference/executors/catboost_executor.py`
   - Supports `.cbm` and `.pkl` files
   - Automatic categorical handling
   - Feature schema integration

2. **LightGBM Executor** - `app/services/inference/executors/lightgbm_executor.py`
   - Complex categorical feature conversion
   - Feature schema mapping
   - Comprehensive logging

3. **XGBoost Executor** - `app/services/inference/executors/xgboost_executor.py`
   - Simple preprocessing
   - Feature alignment
   - Error handling

---

## Complete Integration Summary

### Integration Workflow Overview

```
1. CORE EXECUTOR (Phase 1)
   ├── Add ModelType enum
   ├── Create executor class
   └── Register executor

2. SERVICE INTEGRATION (Phase 2)
   ├── Update model_inference_service.py
   └── Update feature_engineering.py

3. SYSTEM INTEGRATION (Phase 3)
   ├── Update shared_utils.py
   ├── Update rule_engine.py
   └── Update model_repository.py

4. LLM INTEGRATION (Phase 4)
   ├── Update interpretation_service.py
   ├── Update simplified_forecast_agent.py
   └── Update rag_setup.py

5. VERIFICATION (Phase 5)
   ├── Test executor registration
   ├── Test system-wide recognition
   ├── Test end-to-end pipeline
   └── Verify LLM integration
```

### Quick Reference: All Files to Update

| Phase | File | Method/Location | What to Add |
|-------|------|-----------------|-------------|
| 1 | `base_model_executor.py` | `ModelType` enum | `YOUR_MODEL = "your_model"` |
| 1 | `executors/your_model_executor.py` | New file | Complete executor class |
| 1 | `__init__.py` | Imports + `__all__` | Import + add to list |
| 2 | `model_inference_service.py` | `extensions` dict (line ~83) | File extensions list |
| 2 | `model_inference_service.py` | `model_type_map` dict (line ~329) | Model type mapping |
| 2 | `feature_engineering.py` | `_load_model_requirements()` | Model requirements dict |
| 2 | `feature_engineering.py` | `prepare_data_for_model()` | Model type case |
| 2 | `feature_engineering.py` | New method | `_prepare_your_model_data()` |
| 3 | `shared_utils.py` | `normalize_model_type()` | Type mappings |
| 3 | `rule_engine.py` | `_resolve_model_name()` | Model name aliases |
| 3 | `model_repository.py` | `_verify_model_exists()` | Valid model names |
| 4 | `interpretation_service.py` | `_convert_to_business_terms()` | Business term mappings |
| 4 | `simplified_forecast_agent.py` | `_convert_to_business_terms()` | Business term mappings |
| 4 | `rag_setup.py` | `load_forecasting_knowledge()` | Knowledge base entries |

### Verification Checklist

After completing all steps, verify:

- [ ] Executor is registered: `executor_registry.list_supported_types()` includes your model
- [ ] Model type normalization works: `normalize_model_type('your_model')` returns correct value
- [ ] Rule engine recognizes aliases: `rule_engine._resolve_model_name('yourmodel')` works
- [ ] Model repository validates name: `repo._verify_model_exists('Your_Model_Forecaster')` works
- [ ] Business terms are converted: `interpretation_service._convert_to_business_terms()` converts your model terms
- [ ] Feature engineering works: `feature_engineering.prepare_data_for_model()` processes your model
- [ ] End-to-end inference works: Complete pipeline from data to forecast

### Common Pitfalls to Avoid

1. **Missing executor registration**: Forgetting to add import in `__init__.py` will prevent auto-registration
2. **Inconsistent naming**: Model type string must match exactly across all files
3. **Missing business terms**: LLM services will use technical terms if not mapped
4. **Feature mismatch**: Training and inference feature schemas must match
5. **File extension not mapped**: Model files won't be found if extensions aren't listed
6. **Categorical feature issues**: Some models (LightGBM) require explicit categorical conversion
7. **Missing RAG knowledge**: LLM agent won't recommend your model if not in knowledge base

---

## Support

For issues or questions:

1. Check this guide first - especially the [Troubleshooting](#troubleshooting) section
2. Review reference implementations (CatBoost, LightGBM, XGBoost executors)
3. Verify all 11 files are updated using the checklist
4. Enable debug logging to trace issues
5. Test each phase independently before moving to the next
6. Review test examples for your model type

### Getting Help

If you encounter issues:

1. **Check the checklist**: Ensure all 11 files are updated
2. **Review logs**: Enable debug logging to see where integration fails
3. **Test incrementally**: Test each phase before proceeding
4. **Compare with reference**: Look at CatBoost or LightGBM implementations
5. **Verify imports**: Ensure all executors are imported in `__init__.py`

---

**Last Updated:** 2024-11-14  
**Version:** 2.0.0 (Comprehensive Update - Added complete system integration steps)

