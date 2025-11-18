"""
Example: How to use RecursiveForecaster with existing executors

This example shows how to integrate the enhanced recursive forecasting
module with your existing model executors.
"""

import pandas as pd
import numpy as np
from typing import List, Optional
import logging

from app.services.inference.recursive_forecasting import (
    RecursiveForecaster,
    ForecastValidationResult,
    create_recursive_forecaster
)

logger = logging.getLogger(__name__)


# ============================================================================
# EXAMPLE 1: Using RecursiveForecaster directly with a trained model
# ============================================================================

def example_1_direct_usage(model, historical_data: pd.DataFrame, horizon: int = 12):
    """
    Example 1: Use RecursiveForecaster directly with any trained model
    
    This is the simplest usage - just pass your model and data.
    """
    # Create forecaster
    forecaster = create_recursive_forecaster(
        model=model,
        frequency='monthly',
        target_col='sales',
        date_col='date',
        expected_features=model.feature_names_in_ if hasattr(model, 'feature_names_in_') else None,
        categorical_features=[]  # Add categorical features if needed
    )
    
    # Generate forecast
    predictions, validation_result = forecaster.forecast(
        data=historical_data,
        horizon=horizon,
        validate_realism=True  # Enable comprehensive validation
    )
    
    # Check validation results
    if validation_result.is_valid:
        logger.info(f"✅ Forecast validation passed (score: {validation_result.validation_score:.2f})")
    else:
        logger.warning(f"⚠️ Forecast validation issues detected:")
        for error in validation_result.errors:
            logger.error(f"   Error: {error}")
        for warning in validation_result.warnings:
            logger.warning(f"   Warning: {warning}")
    
    return predictions, validation_result


# ============================================================================
# EXAMPLE 2: Integrating with LightGBM Executor
# ============================================================================

def example_2_lightgbm_integration(lightgbm_executor, data: pd.DataFrame, horizon: int):
    """
    Example 2: Enhance existing LightGBM executor with RecursiveForecaster
    
    This shows how to replace or enhance the existing _recursive_forecast method.
    """
    # Preprocess data (use executor's preprocessing)
    preprocessed_data = lightgbm_executor.preprocess(data, horizon)
    
    # Extract metadata from preprocessed data
    date_col = preprocessed_data.attrs.get('date_column', 'date')
    target_col = lightgbm_executor.metadata.target_column
    frequency = lightgbm_executor.metadata.frequency
    
    # Get expected features
    expected_features = []
    if hasattr(lightgbm_executor.model, 'feature_names_in_'):
        expected_features = list(lightgbm_executor.model.feature_names_in_)
    elif hasattr(lightgbm_executor.model, 'feature_name'):
        expected_features = lightgbm_executor.model.feature_name()
    
    # Create enhanced recursive forecaster
    forecaster = create_recursive_forecaster(
        model=lightgbm_executor.model,
        frequency=frequency,
        target_col=target_col,
        date_col=date_col,
        expected_features=expected_features,
        categorical_features=[]  # Add from executor if available
    )
    
    # Generate forecast with validation
    predictions, validation_result = forecaster.forecast(
        data=preprocessed_data,
        horizon=horizon,
        validate_realism=True
    )
    
    # Use executor's postprocess to format results
    predictions_array = np.array(predictions)
    result = lightgbm_executor.postprocess(predictions_array, horizon)
    
    # Add validation metadata to result
    result.metadata['forecast_validation'] = {
        'is_valid': validation_result.is_valid,
        'validation_score': validation_result.validation_score,
        'warnings': validation_result.warnings,
        'errors': validation_result.errors,
        'details': validation_result.details
    }
    
    return result


# ============================================================================
# EXAMPLE 3: Custom validation rules
# ============================================================================

class CustomRecursiveForecaster(RecursiveForecaster):
    """
    Example 3: Extend RecursiveForecaster with custom validation rules
    """
    
    def _validate_forecast_realism(self, predictions, historical_values, horizon):
        """
        Override validation to add custom business rules
        """
        # Call parent validation
        validation_result = super()._validate_forecast_realism(
            predictions, historical_values, horizon
        )
        
        # Add custom business rules
        custom_warnings = []
        pred_array = np.array(predictions)
        
        # Custom rule 1: Check for sudden spikes (>5x previous value)
        for i in range(1, len(predictions)):
            if predictions[i-1] > 0 and predictions[i] > predictions[i-1] * 5:
                custom_warnings.append(
                    f"Sudden spike detected at period {i+1}: "
                    f"{predictions[i]:.2f} vs previous {predictions[i-1]:.2f}"
                )
        
        # Custom rule 2: Check for monotonic decrease (may indicate data leakage)
        if len(predictions) >= 5:
            is_decreasing = all(predictions[i] <= predictions[i-1] for i in range(1, 5))
            if is_decreasing:
                custom_warnings.append(
                    "Predictions show monotonic decrease in first 5 periods. "
                    "This may indicate unrealistic forecast behavior."
                )
        
        # Custom rule 3: Check seasonality consistency (for monthly data)
        if self.frequency == 'monthly' and len(predictions) >= 12:
            # Check if predictions respect annual seasonality
            first_year = predictions[:12]
            # Calculate coefficient of variation for seasonality check
            if np.mean(first_year) > 0:
                cv = np.std(first_year) / np.mean(first_year)
                if cv < 0.1:  # Very low variation suggests missing seasonality
                    custom_warnings.append(
                        "Low seasonal variation detected. Model may not be capturing "
                        "annual seasonality patterns."
                    )
        
        # Add custom warnings to validation result
        validation_result.warnings.extend(custom_warnings)
        
        # Recalculate validation score
        if custom_warnings:
            validation_result.validation_score = max(0.0, validation_result.validation_score - len(custom_warnings) * 0.05)
            validation_result.is_valid = validation_result.validation_score >= 0.5
        
        return validation_result


# ============================================================================
# EXAMPLE 4: Using RecursiveForecaster as a wrapper for any model
# ============================================================================

def example_4_wrapper_usage(model, data: pd.DataFrame, horizon: int):
    """
    Example 4: Use RecursiveForecaster as a wrapper for any model type
    
    This makes it easy to add recursive forecasting to any model.
    """
    # Determine frequency from data
    if 'date' in data.columns:
        date_series = pd.to_datetime(data['date'])
        freq = infer_frequency(date_series)
    else:
        freq = 'daily'  # Default
    
    # Create forecaster
    forecaster = RecursiveForecaster(
        model=model,
        frequency=freq,
        target_col='sales',  # Adjust based on your target
        date_col='date',
        expected_features=None,  # Will auto-detect if None
        categorical_features=[]
    )
    
    # Generate forecast
    predictions, validation_result = forecaster.forecast(
        data=data,
        horizon=horizon,
        validate_realism=True
    )
    
    return predictions, validation_result


def infer_frequency(date_series: pd.Series) -> str:
    """Infer frequency from date series"""
    if len(date_series) < 2:
        return 'daily'
    
    date_series = pd.to_datetime(date_series).sort_values()
    diffs = date_series.diff().dropna()
    median_diff = diffs.median()
    
    if median_diff <= pd.Timedelta(days=1.5):
        return 'daily'
    elif median_diff <= pd.Timedelta(days=7.5):
        return 'weekly'
    elif median_diff <= pd.Timedelta(days=31.5):
        return 'monthly'
    elif median_diff <= pd.Timedelta(days=95):
        return 'quarterly'
    else:
        return 'yearly'


# ============================================================================
# EXAMPLE 5: Batch forecasting for multiple entities
# ============================================================================

def example_5_batch_forecasting(model, data: pd.DataFrame, horizon: int, entity_col: str = 'shop_id'):
    """
    Example 5: Generate forecasts for multiple entities using RecursiveForecaster
    
    This is useful for multi-entity time series (e.g., multiple stores, products)
    """
    entity_ids = data[entity_col].unique()
    forecasts = {}
    validation_results = {}
    
    for entity_id in entity_ids:
        logger.info(f"📊 Forecasting for entity: {entity_id}")
        
        # Filter data for this entity
        entity_data = data[data[entity_col] == entity_id].copy()
        
        if len(entity_data) < 10:  # Skip entities with insufficient data
            logger.warning(f"   ⚠️ Skipping {entity_id}: insufficient data ({len(entity_data)} rows)")
            continue
        
        # Create forecaster
        forecaster = create_recursive_forecaster(
            model=model,
            frequency='monthly',
            target_col='sales',
            date_col='date',
            entity_col=entity_col,
            expected_features=None  # Will auto-detect
        )
        
        # Generate forecast
        predictions, validation_result = forecaster.forecast(
            data=entity_data,
            horizon=horizon,
            validate_realism=True
        )
        
        forecasts[entity_id] = predictions
        validation_results[entity_id] = validation_result
        
        # Log validation status
        if not validation_result.is_valid:
            logger.warning(f"   ⚠️ Validation issues for {entity_id}:")
            for error in validation_result.errors:
                logger.error(f"      Error: {error}")
    
    # Aggregate validation summary
    total_entities = len(forecasts)
    valid_forecasts = sum(1 for vr in validation_results.values() if vr.is_valid)
    
    logger.info(f"✅ Batch forecasting complete:")
    logger.info(f"   Total entities: {total_entities}")
    logger.info(f"   Valid forecasts: {valid_forecasts}")
    logger.info(f"   Invalid forecasts: {total_entities - valid_forecasts}")
    
    return forecasts, validation_results


if __name__ == "__main__":
    # Example usage
    print("RecursiveForecaster Examples")
    print("=" * 50)
    print("\nSee function docstrings for usage examples:")
    print("- example_1_direct_usage() - Basic usage")
    print("- example_2_lightgbm_integration() - Integration with executor")
    print("- example_4_wrapper_usage() - Wrapper for any model")
    print("- example_5_batch_forecasting() - Multi-entity forecasting")
    print("\nFor more details, see: app/services/inference/recursive_forecasting.py")

