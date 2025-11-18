# app/services/inference/base_model_executor.py
"""
Base Model Executor - Plugin Architecture for Extensible Model Support
Solves: Tight coupling, hard-coded model logic, maintainability issues
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union,Tuple
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ModelType(Enum):
    """Supported model types"""
    LIGHTGBM = "lightgbm"
    PROPHET = "prophet"
    # LSTM = "lstm"  # DISABLED: LSTM support removed
    XGBOOST = "xgboost"
    CATBOOST = "catboost"
    SKLEARN = "sklearn"
    CUSTOM = "custom"


@dataclass
class ModelMetadata:
    """Metadata for model identification and configuration"""
    model_name: str
    model_type: ModelType
    version: str
    target_column: str
    required_features: List[str]
    optional_features: List[str]
    frequency: str
    supports_multistep: bool = True
    supports_exogenous: bool = False
    max_horizon: Optional[int] = None


@dataclass
class ForecastResult:
    predictions: List[float]
    confidence_intervals: Optional[List[Tuple[float, float]]] = None
    model_name: str = ""
    execution_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)  # ✅ Now field is defined
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response"""
        return {
            "predictions": self.predictions,
            "confidence_intervals": self.confidence_intervals,
            "model_name": self.model_name,
            "execution_time": self.execution_time,
            "metadata": self.metadata
        }


class BaseModelExecutor(ABC):
    """
    Abstract base class for all model executors
    Each model type implements its own executor
    """
    
    def __init__(self, metadata: ModelMetadata):
        self.metadata = metadata
        self.model = None
        self._is_loaded = False
    
    @abstractmethod
    def load_model(self, model_path: str) -> bool:
        """Load the model from disk/registry"""
        pass
    
    @abstractmethod
    def validate_input(self, data: pd.DataFrame) -> Union[bool, Tuple[bool, Optional[Dict[str, Any]]]]:
        """
        Validate input data meets model requirements
        
        Returns:
            bool: Simple validation (for backward compatibility)
            OR
            Tuple[bool, Optional[Dict]]: (is_valid, validation_details)
                If invalid, validation_details contains recommendations and format info
        """
        pass
    
    @abstractmethod
    def preprocess(self, data: pd.DataFrame, horizon: int) -> Any:
        """Model-specific preprocessing before inference"""
        pass
    
    @abstractmethod
    def predict(self, preprocessed_data: Any, horizon: int) -> ForecastResult:
        """Generate predictions"""
        pass
    
    @abstractmethod
    def postprocess(self, raw_predictions: Any) -> ForecastResult:
        """Transform raw model output to standardized format"""
        pass
    
    def execute(self, data: pd.DataFrame, horizon: int) -> ForecastResult:
        """
        Main execution pipeline - Template Method Pattern
        This is the ONLY method the supply chain service needs to call
        """
        logger.info(f"🚀 Executing {self.metadata.model_name} for {horizon} periods")
        
        # 🔍 DEBUG: Track feature count at execute entry
        if data is not None and hasattr(data, 'columns'):
            feature_count = len(data.columns)
            logger.info(f"🔍 [FEATURE TRACKING] execute() entry - Feature count: {feature_count}")
            logger.debug(f"   Columns: {list(data.columns)}")
        
        # Validation
        if not self._is_loaded:
            raise RuntimeError(f"Model {self.metadata.model_name} not loaded")
        
        validation_result = self.validate_input(data)
        # Handle both old (bool) and new (tuple) return signatures
        if isinstance(validation_result, tuple):
            is_valid, validation_details = validation_result
            if not is_valid and validation_details:
                # Format detailed error message with recommendations
                error_msg = f"Dataset validation failed for {self.metadata.model_name}\n"
                error_msg += f"\nIssues:\n"
                for issue in validation_details.get("issues", []):
                    error_msg += f"  - {issue}\n"
                
                if validation_details.get("recommendations"):
                    error_msg += f"\nRecommendations:\n"
                    for rec in validation_details["recommendations"]:
                        error_msg += f"  - {rec}\n"
                
                if validation_details.get("required_format"):
                    fmt = validation_details["required_format"]
                    error_msg += f"\nRequired Format:\n"
                    if fmt.get("required_columns"):
                        error_msg += f"  Required Columns:\n"
                        for key, desc in fmt["required_columns"].items():
                            error_msg += f"    - {key}: {desc}\n"
                    if fmt.get("recommended_columns"):
                        error_msg += f"  Recommended Columns:\n"
                        for key, desc in fmt["recommended_columns"].items():
                            error_msg += f"    - {key}: {desc}\n"
                    if fmt.get("example_format"):
                        error_msg += f"  Example Format:\n"
                        import json
                        error_msg += f"    {json.dumps(fmt['example_format'], indent=6)}\n"
                
                if validation_details.get("current_columns"):
                    error_msg += f"\nCurrent Columns: {', '.join(validation_details['current_columns'][:10])}"
                    if len(validation_details["current_columns"]) > 10:
                        error_msg += f" ... (and {len(validation_details['current_columns']) - 10} more)"
                
                # Store validation details in exception for API to access
                error = ValueError(error_msg)
                error.validation_details = validation_details  # Attach for API access
                raise error
            elif not is_valid:
                raise ValueError(f"Input validation failed for {self.metadata.model_name}")
        elif not validation_result:
            raise ValueError(f"Input validation failed for {self.metadata.model_name}")
        
        # Execute pipeline
        try:
            # 🔍 DEBUG: Track feature count before preprocessing
            if data is not None and hasattr(data, 'columns'):
                feature_count = len(data.columns)
                logger.info(f"🔍 [FEATURE TRACKING] Before preprocess() - Feature count: {feature_count}")
            
            # 1. Preprocess
            preprocessed = self.preprocess(data, horizon)
            
            # 🔍 DEBUG: Track feature count after preprocessing
            if preprocessed is not None and hasattr(preprocessed, 'columns'):
                feature_count = len(preprocessed.columns)
                logger.info(f"🔍 [FEATURE TRACKING] After preprocess() - Feature count: {feature_count}")
                logger.info(f"   ✅ Preprocessing complete: {preprocessed.shape}")
                logger.debug(f"   Preprocessed columns: {list(preprocessed.columns)}")
            else:
                logger.warning(f"   ⚠️ Preprocessed data is None or has no columns!")
            
            # 🔍 DEBUG: Track feature count before predict
            if preprocessed is not None and hasattr(preprocessed, 'columns'):
                feature_count = len(preprocessed.columns)
                logger.info(f"🔍 [FEATURE TRACKING] Before predict() - Feature count: {feature_count}")
                logger.debug(f"   Columns going to predict: {list(preprocessed.columns)}")
            
            # 2. Predict
            raw_predictions = self.predict(preprocessed, horizon)
            logger.info(f"   ✅ Inference complete: {len(raw_predictions) if raw_predictions is not None else 'None'} predictions")
            
            # 3. Postprocess
            postprocess_result = self.postprocess(raw_predictions, horizon)
            logger.info(f"   ✅ Postprocessing complete")
            
            # ✅ CRITICAL FIX: Convert dictionary to ForecastResult if needed
            # Some executors (like LightGBM) return Dict[str, Any] instead of ForecastResult
            if isinstance(postprocess_result, dict):
                logger.debug(f"   Converting postprocess dict to ForecastResult")
                # Convert numpy types to native Python types
                import numpy as np
                horizon_val = postprocess_result.get('horizon', horizon)
                if isinstance(horizon_val, (np.integer, np.int_, np.intc, np.intp, np.int8,
                                            np.int16, np.int32, np.int64, np.uint8, np.uint16,
                                            np.uint32, np.uint64)):
                    horizon_val = int(horizon_val)
                
                result = ForecastResult(
                    predictions=postprocess_result.get('predictions', []),
                    confidence_intervals=postprocess_result.get('confidence_intervals'),
                    model_name=postprocess_result.get('model_name', self.metadata.model_name),
                    execution_time=postprocess_result.get('execution_time', 0.0),
                    metadata={
                        'forecast_horizon': horizon_val,  # Ensure native Python int
                        'model_name': self.metadata.model_name,
                        'model_type': postprocess_result.get('model_type', self.metadata.model_type.value),
                        **postprocess_result.get('metadata', {})  # Merge any additional metadata from postprocess
                    }
                )
            elif isinstance(postprocess_result, ForecastResult):
                # Already a ForecastResult, use as-is
                result = postprocess_result
            else:
                # Unexpected type - try to convert or raise error
                logger.warning(f"   ⚠️ Unexpected postprocess return type: {type(postprocess_result)}")
                # Try to create ForecastResult with minimal info
                result = ForecastResult(
                    predictions=[],
                    model_name=self.metadata.model_name,
                    metadata={
                        'forecast_horizon': horizon,
                        'model_name': self.metadata.model_name,
                        'model_type': self.metadata.model_type.value,
                        'postprocess_type': str(type(postprocess_result))
                    }
                )
            
            # 🔍 DEBUG: Final feature tracking summary
            logger.info(f"🔍 [FEATURE TRACKING] Pipeline summary:")
            logger.info(f"   Entry features: {len(data.columns) if data is not None and hasattr(data, 'columns') else 'N/A'}")
            logger.info(f"   After preprocess: {len(preprocessed.columns) if preprocessed is not None and hasattr(preprocessed, 'columns') else 'N/A'}")
            logger.info(f"   Predictions: {len(raw_predictions) if raw_predictions is not None else 'N/A'}")
            logger.info(f"   Result type: {type(result).__name__}")
            logger.info(f"   Result predictions count: {len(result.predictions) if result.predictions else 0}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Execution failed: {e}")
            # 🔍 DEBUG: Log feature counts even on error
            if data is not None and hasattr(data, 'columns'):
                logger.error(f"🔍 [FEATURE TRACKING] Error occurred with {len(data.columns)} input features")
            raise
    
    
    def get_capabilities(self) -> Dict[str, Any]:
        """Return model capabilities for selection logic"""
        return {
            'model_name': self.metadata.model_name,
            'model_type': self.metadata.model_type.value,
            'supports_multistep': self.metadata.supports_multistep,
            'supports_exogenous': self.metadata.supports_exogenous,
            'max_horizon': self.metadata.max_horizon,
            'required_features': self.metadata.required_features,
            'frequency': self.metadata.frequency
        }


class ModelExecutorRegistry:
    """
    Registry pattern for model executors
    Automatically discovers and registers available executors
    """
    
    def __init__(self):
        self._executors: Dict[str, type] = {}
        self._instances: Dict[str, BaseModelExecutor] = {}
    
    def register(self, model_type: ModelType, executor_class: type):
        """Register an executor class for a model type"""
        if not issubclass(executor_class, BaseModelExecutor):
            raise TypeError(f"{executor_class} must inherit from BaseModelExecutor")
        
        self._executors[model_type.value] = executor_class
        logger.info(f"✅ Registered executor for {model_type.value}")
    
    def get_executor(self, metadata: ModelMetadata) -> BaseModelExecutor:
        """Get or create executor instance for a model"""
        cache_key = f"{metadata.model_name}_{metadata.version}"
        
        if cache_key in self._instances:
            return self._instances[cache_key]
        
        executor_class = self._executors.get(metadata.model_type.value)
        if not executor_class:
            raise ValueError(f"No executor registered for {metadata.model_type}")
        
        executor = executor_class(metadata)
        self._instances[cache_key] = executor
        return executor
    
    def list_supported_types(self) -> List[str]:
        """List all supported model types"""
        return list(self._executors.keys())


# Global registry instance
executor_registry = ModelExecutorRegistry()


# Helper function for automatic registration
def register_executor(model_type: ModelType):
    """Decorator for automatic executor registration"""
    def decorator(cls):
        executor_registry.register(model_type, cls)
        return cls
    return decorator