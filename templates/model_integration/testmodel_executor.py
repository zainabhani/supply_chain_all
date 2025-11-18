# app/services/inference/executors/testmodel_executor.py
"""
TestModel_Forecaster Model Executor
Handles testmodel model inference
"""

import pandas as pd
import numpy as np
import logging
import json
from pathlib import Path
from typing import Dict, Any, Optional, List

try:
    # Import model-specific library if needed
    # import testmodel_library as ml
    TESTMODEL_AVAILABLE = True
except ImportError:
    TESTMODEL_AVAILABLE = False
    logging.warning(f"testmodel not installed. Install with: pip install testmodel")

from app.services.inference.base_model_executor import (
    BaseModelExecutor, ModelMetadata, ForecastResult,
    ModelType, register_executor
)

logger = logging.getLogger(__name__)


@register_executor(ModelType.TESTMODEL)
class TestModelExecutor(BaseModelExecutor):
    """
    TestModel_Forecaster Model Executor
    Handles testmodel model loading, preprocessing, and prediction
    """

    def __init__(self, metadata: ModelMetadata):
        super().__init__(metadata)
        self.model_path: Optional[str] = None
        self.model_dir: Optional[Path] = None
        self.feature_schema: Optional[Dict[str, Any]] = None

    def load_model(self, model_path: str) -> bool:
        """Load testmodel model from file"""
        try:
            if not TESTMODEL_AVAILABLE:
                logger.error(f"❌ testmodel is not installed")
                self._is_loaded = False
                return False

            # Store paths
            self.model_path = model_path
            self.model_dir = Path(model_path).parent

            # Load model (adapt to your model's loading method)
            import joblib
            model_path_obj = Path(model_path)
            file_extension = model_path_obj.suffix.lower()

            # Support multiple file formats
            if file_extension in ['.pkl', '.test']:
                self.model = joblib.load(model_path)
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
            logger.info(f"✅ TestModel_Forecaster loaded: {model_path}")
            return True

        except Exception as e:
            self._is_loaded = False
            logger.error(f"❌ Failed to load TestModel_Forecaster: {e}")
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
        """Preprocess data for testmodel model"""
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
                'model_type': 'testmodel',
                'confidence_intervals': None  # Add if your model supports it
            }
        except Exception as e:
            logger.error(f"❌ Postprocessing failed: {e}")
            raise
