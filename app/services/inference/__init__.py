# app/services/inference/__init__.py
"""
Inference package - automatically registers all executors
"""
from typing import Any, Optional, Dict

# Import all executors to ensure they register themselves
from app.services.inference.executors.lightgbm_executor import LightGBMExecutor
from app.services.inference.executors.prophet_executor import ProphetExecutor
# LSTM executor moved to archive/executors/deprecated/lstm_executor_2025-11-16.py
from app.services.inference.executors.xgboost_executor import XGBoostExecutor
from app.services.inference.executors.catboost_executor import CatBoostExecutor
from app.services.inference.executors.sklearn_executor import SklearnExecutor
from app.services.inference.executors.generic_executor import GenericExecutor

# Export executor registry for external access
from app.services.inference.base_model_executor import executor_registry

__all__ = [
    'LightGBMExecutor',
    'ProphetExecutor', 
    # 'LSTMExecutor',  # Archived: moved to archive/executors/deprecated/
    'XGBoostExecutor',
    'CatBoostExecutor',
    'SklearnExecutor',
    'GenericExecutor',
    'executor_registry'
]