"""
Recursive Multi-Step Time Series Forecasting Module

This module provides a comprehensive, reusable recursive forecasting implementation that:
1. Uses only the most recent data point as starting point
2. Recursively generates future predictions for all time points
3. Properly handles temporal features for future steps
4. Validates forecast realism with comprehensive sanity checks

Author: AI Assistant
Date: 2025
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ForecastValidationResult:
    """Result of forecast validation checks"""
    is_valid: bool
    warnings: List[str]
    errors: List[str]
    validation_score: float  # 0.0 to 1.0
    details: Dict[str, Any]


class RecursiveForecaster:
    """
    Recursive Multi-Step Time Series Forecaster
    
    Implements proper recursive forecasting with:
    - Most recent data point as starting point
    - Temporal feature updates for each future step
    - Comprehensive forecast realism validation
    """
    
    def __init__(self, 
                 model: Any,
                 frequency: str = 'daily',
                 target_col: Optional[str] = None,
                 date_col: Optional[str] = None,
                 entity_col: Optional[str] = None,
                 expected_features: Optional[List[str]] = None,
                 categorical_features: Optional[List[str]] = None):
        """
        Initialize recursive forecaster
        
        Args:
            model: Trained model with predict() method
            frequency: Data frequency ('daily', 'weekly', 'monthly', 'quarterly', 'yearly')
            target_col: Target variable column name
            date_col: Date column name
            entity_col: Entity identifier column (for grouping)
            expected_features: List of expected feature names
            categorical_features: List of categorical feature names
        """
        self.model = model
        self.frequency = frequency.lower()
        self.target_col = target_col
        self.date_col = date_col
        self.entity_col = entity_col
        self.expected_features = expected_features or []
        self.categorical_features = categorical_features or []
        
        # Store temporal context for postprocessing
        self._last_historical_date: Optional[pd.Timestamp] = None
        self._future_dates: Optional[List[pd.Timestamp]] = None
        self._historical_values: List[float] = []
        
        logger.info(f"✅ RecursiveForecaster initialized: frequency={frequency}, target={target_col}")
    
    def forecast(self, 
                 data: pd.DataFrame, 
                 horizon: int,
                 validate_realism: bool = True) -> Tuple[List[float], ForecastValidationResult]:
        """
        Generate recursive multi-step forecast
        
        Args:
            data: Historical data DataFrame (must include date and target columns)
            horizon: Number of future periods to forecast
            validate_realism: Whether to perform forecast realism validation
            
        Returns:
            Tuple of (predictions_list, validation_result)
        """
        logger.info(f"🔄 Starting recursive forecasting: {horizon} periods, frequency={self.frequency}")
        
        # ✅ STEP 1: Validate input data
        validation_result = self._validate_input(data, horizon)
        if not validation_result.is_valid:
            logger.error(f"❌ Input validation failed: {validation_result.errors}")
            return [], validation_result
        
        # ✅ STEP 2: Prepare starting point - Use ONLY the most recent data point
        starting_row, last_date = self._prepare_starting_point(data)
        if starting_row is None:
            error_msg = "Could not prepare starting point"
            validation_result.errors.append(error_msg)
            validation_result.is_valid = False
            return [], validation_result
        
        logger.info(f"✅ Using most recent data point as starting point")
        logger.info(f"   📅 Last historical date: {last_date}")
        
        # ✅ STEP 3: Generate future dates
        future_dates = self._generate_future_dates(last_date, horizon, self.frequency)
        logger.info(f"   📅 Generated {len(future_dates)} future dates: {future_dates[0]} to {future_dates[-1]}")
        
        # Store temporal context
        self._last_historical_date = last_date
        self._future_dates = future_dates
        
        # ✅ STEP 4: Initialize historical context for lag/rolling features
        historical_values = self._extract_historical_values(data)
        self._historical_values = historical_values
        logger.info(f"   📊 Loaded {len(historical_values)} historical values for lag features")
        
        # ✅ STEP 5: Recursive forecasting loop
        predictions = self._recursive_forecast_loop(
            starting_row=starting_row,
            horizon=horizon,
            future_dates=future_dates,
            historical_values=historical_values
        )
        
        logger.info(f"✅ Recursive forecasting complete: {len(predictions)} predictions generated")
        
        # ✅ STEP 6: Validate forecast realism
        if validate_realism:
            validation_result = self._validate_forecast_realism(
                predictions=predictions,
                historical_values=historical_values,
                horizon=horizon
            )
        else:
            validation_result = ForecastValidationResult(
                is_valid=True,
                warnings=[],
                errors=[],
                validation_score=1.0,
                details={'validation_skipped': True}
            )
        
        return predictions, validation_result
    
    def _validate_input(self, data: pd.DataFrame, horizon: int) -> ForecastValidationResult:
        """Validate input data before forecasting"""
        errors = []
        warnings = []
        
        # Check data is not empty
        if data.empty:
            errors.append("Input data is empty")
            return ForecastValidationResult(
                is_valid=False,
                warnings=warnings,
                errors=errors,
                validation_score=0.0,
                details={}
            )
        
        # Check date column exists
        if self.date_col and self.date_col not in data.columns:
            errors.append(f"Date column '{self.date_col}' not found in data")
        
        # Check target column exists (for historical values extraction)
        if self.target_col and self.target_col not in data.columns:
            warnings.append(f"Target column '{self.date_col}' not found - lag features may be limited")
        
        # Check horizon is valid
        if horizon <= 0:
            errors.append(f"Invalid horizon: {horizon}. Must be positive.")
        
        if horizon > 365:
            warnings.append(f"Large horizon ({horizon}) may result in degraded forecast accuracy")
        
        # Check sufficient historical data
        min_history_needed = self._calculate_min_history_needed()
        if len(data) < min_history_needed:
            warnings.append(
                f"Limited historical data ({len(data)} rows). "
                f"Recommended: {min_history_needed} rows for reliable forecasting."
            )
        
        is_valid = len(errors) == 0
        validation_score = 1.0 if is_valid and len(warnings) == 0 else max(0.0, 1.0 - (len(errors) * 0.5 + len(warnings) * 0.1))
        
        return ForecastValidationResult(
            is_valid=is_valid,
            warnings=warnings,
            errors=errors,
            validation_score=validation_score,
            details={
                'data_rows': len(data),
                'min_history_recommended': min_history_needed,
                'horizon': horizon
            }
        )
    
    def _prepare_starting_point(self, data: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], Optional[pd.Timestamp]]:
        """
        Prepare starting point - Use ONLY the most recent data point
        
        Returns:
            Tuple of (starting_row, last_date)
        """
        try:
            # Sort by date to ensure we get the most recent period
            if self.date_col and self.date_col in data.columns:
                data = data.sort_values(self.date_col).reset_index(drop=True)
                last_date = pd.to_datetime(data[self.date_col].iloc[-1])
            else:
                # No date column - use last row
                last_date = None
                logger.warning("⚠️ No date column found, using last row as starting point")
            
            # ✅ CRITICAL: Use ONLY the last row (most recent data point)
            if len(data) == 0:
                logger.error("❌ No data available for forecasting")
                return None, None
            
            starting_row = data.iloc[-1:].copy()  # Keep as DataFrame (single row)
            
            logger.info(f"   ✅ Starting point prepared: {len(starting_row)} row(s)")
            logger.debug(f"   Starting date: {starting_row[self.date_col].iloc[0] if self.date_col and self.date_col in starting_row.columns else 'N/A'}")
            
            # Ensure all expected features exist
            if self.expected_features:
                missing_features = [f for f in self.expected_features if f not in starting_row.columns]
                if missing_features:
                    logger.info(f"   Adding {len(missing_features)} missing features with default values")
                    for feature in missing_features:
                        starting_row[feature] = 0.0
                
                # Reorder to match training schema
                starting_row = starting_row[self.expected_features].copy(deep=True)
            
            # Convert categorical features if needed
            if self.categorical_features:
                categorical_mapping = {
                    col: 'category' for col in self.categorical_features 
                    if col in starting_row.columns and 
                    not pd.api.types.is_categorical_dtype(starting_row[col].dtype)
                }
                if categorical_mapping:
                    starting_row = starting_row.astype(categorical_mapping, copy=True)
                    logger.debug(f"   Converted {len(categorical_mapping)} categorical features")
            
            return starting_row, last_date
            
        except Exception as e:
            logger.error(f"❌ Failed to prepare starting point: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None, None
    
    def _generate_future_dates(self, last_date: pd.Timestamp, horizon: int, frequency: str) -> List[pd.Timestamp]:
        """
        Generate future dates based on frequency
        
        Args:
            last_date: Last historical date
            horizon: Number of future periods
            frequency: Data frequency
            
        Returns:
            List of future Timestamps
        """
        try:
            future_dates = []
            current_date = last_date
            
            # Determine date increment based on frequency
            freq_map = {
                'daily': pd.DateOffset(days=1),
                'weekly': pd.DateOffset(weeks=1),
                'monthly': pd.DateOffset(months=1),
                'quarterly': pd.DateOffset(months=3),
                'yearly': pd.DateOffset(years=1)
            }
            
            date_offset = freq_map.get(frequency.lower(), pd.DateOffset(days=1))
            logger.debug(f"   Using date offset: {date_offset} for frequency: {frequency}")
            
            for i in range(horizon):
                current_date = current_date + date_offset
                future_dates.append(current_date)
            
            return future_dates
            
        except Exception as e:
            logger.error(f"❌ Failed to generate future dates: {e}")
            # Fallback: generate sequential dates
            future_dates = [last_date + pd.DateOffset(days=i+1) for i in range(horizon)]
            return future_dates
    
    def _extract_historical_values(self, data: pd.DataFrame) -> List[float]:
        """Extract historical target values for lag features"""
        if not self.target_col or self.target_col not in data.columns:
            return []
        
        # Determine max lag needed based on frequency
        if self.frequency == 'monthly':
            max_lag_needed = 12  # 12 months for annual patterns
        elif self.frequency == 'weekly':
            max_lag_needed = 52  # 52 weeks for annual patterns
        elif self.frequency == 'quarterly':
            max_lag_needed = 8  # 8 quarters for multi-year patterns
        else:  # daily
            max_lag_needed = 30  # 30 days for monthly patterns
        
        # Sort by date if available
        if self.date_col and self.date_col in data.columns:
            data = data.sort_values(self.date_col).reset_index(drop=True)
        
        # Extract tail of historical values
        historical_values = data[self.target_col].tail(max_lag_needed).tolist()
        
        return historical_values
    
    def _recursive_forecast_loop(self,
                                  starting_row: pd.DataFrame,
                                  horizon: int,
                                  future_dates: List[pd.Timestamp],
                                  historical_values: List[float]) -> List[float]:
        """
        Core recursive forecasting loop
        
        For each future period:
        1. Prepare prediction row with updated features
        2. Generate prediction
        3. Update features for next period
        """
        predictions = []
        current_row = starting_row.copy()
        prediction_history = historical_values.copy()  # Start with historical values
        
        logger.info(f"   🔄 Starting recursive loop for {horizon} periods...")
        
        for step in range(horizon):
            logger.debug(f"   Step {step + 1}/{horizon}: Predicting...")
            
            # ✅ STEP 1: Prepare prediction row
            prediction_row = self._prepare_prediction_row(current_row)
            
            # ✅ DETAILED LOGGING: Log feature values for clustering diagnostics
            # Log first few steps and steps when we suspect clustering
            should_log_details = (step < 3) or (step % 10 == 0)  # Log first 3 steps + every 10th
            
            if should_log_details:
                logger.info(f"   🔍 [STEP {step + 1}] Feature Values (key features only):")
                feature_dict = prediction_row.iloc[0].to_dict()
                
                # Log key feature categories that influence predictions
                key_features = {
                    'Temporal': [k for k in feature_dict.keys() 
                               if any(t in k.lower() for t in ['year', 'month', 'day', 'quarter', 'week'])],
                    'Lag': [k for k in feature_dict.keys() if 'lag' in k.lower()],
                    'Rolling': [k for k in feature_dict.keys() 
                              if any(r in k.lower() for r in ['roll', 'mean', 'std', 'median'])],
                    'Derived': [k for k in feature_dict.keys() 
                              if any(d in k.lower() for d in ['trend', 'momentum', 'growth', 'expanding'])]
                }
                
                for category, features in key_features.items():
                    if features:
                        logger.info(f"      {category} ({len(features)} features):")
                        for feat in features[:5]:  # Log top 5 per category
                            val = feature_dict[feat]
                            if isinstance(val, (int, float, np.number)):
                                logger.info(f"         {feat}: {val:.4f}")
                            else:
                                logger.info(f"         {feat}: {val}")
            
            # ✅ STEP 2: Generate prediction for this period
            try:
                # Log raw model input shape
                if should_log_details:
                    logger.debug(f"   🔍 [STEP {step + 1}] Model input shape: {prediction_row.shape}")
                    logger.debug(f"   🔍 [STEP {step + 1}] Model input columns: {len(prediction_row.columns)}")
                
                pred = self.model.predict(prediction_row)
                
                # ✅ DETAILED LOGGING: Log raw model output
                raw_pred_value = None
                if isinstance(pred, np.ndarray):
                    raw_pred_value = float(pred.flatten()[0])
                    if should_log_details:
                        logger.debug(f"   🔍 [STEP {step + 1}] Raw model output (numpy array): {raw_pred_value:.6f}")
                        logger.debug(f"   🔍 [STEP {step + 1}] Model output shape: {pred.shape}")
                        logger.debug(f"   🔍 [STEP {step + 1}] Model output min/max: {pred.min():.6f} / {pred.max():.6f}")
                elif isinstance(pred, (list, tuple)):
                    raw_pred_value = float(pred[0])
                    if should_log_details:
                        logger.debug(f"   🔍 [STEP {step + 1}] Raw model output (list/tuple): {raw_pred_value:.6f}")
                        logger.debug(f"   🔍 [STEP {step + 1}] Model output length: {len(pred)}")
                else:
                    raw_pred_value = float(pred)
                    if should_log_details:
                        logger.debug(f"   🔍 [STEP {step + 1}] Raw model output (scalar): {raw_pred_value:.6f}")
                
                # ✅ STEP 3: Validate individual prediction
                pred_value_before_validation = raw_pred_value
                pred_value = self._validate_individual_prediction(raw_pred_value, prediction_history)
                
                # ✅ DETAILED LOGGING: Log validation changes
                if pred_value != pred_value_before_validation:
                    logger.warning(f"   ⚠️ [STEP {step + 1}] Prediction adjusted by validation:")
                    logger.warning(f"      Before: {pred_value_before_validation:.6f}")
                    logger.warning(f"      After:  {pred_value:.6f}")
                    logger.warning(f"      Change: {pred_value - pred_value_before_validation:.6f}")
                
                predictions.append(pred_value)
                prediction_history.append(pred_value)  # Add to history for next steps
                
                # ✅ DETAILED LOGGING: Log prediction and history context
                if should_log_details:
                    logger.info(f"   📊 [STEP {step + 1}] Prediction: {pred_value:.6f}")
                    if len(prediction_history) >= 2:
                        logger.debug(f"      Previous prediction: {prediction_history[-2]:.6f}")
                        logger.debug(f"      Change from previous: {pred_value - prediction_history[-2]:.6f}")
                    if historical_values:
                        hist_mean = np.mean(historical_values)
                        hist_std = np.std(historical_values)
                        logger.debug(f"      Historical context: mean={hist_mean:.6f}, std={hist_std:.6f}")
                        logger.debug(f"      Z-score vs history: {(pred_value - hist_mean) / hist_std:.4f}" if hist_std > 0 else "      Z-score: N/A (std=0)")
                else:
                    logger.debug(f"      Step {step + 1}: Predicted {pred_value:.2f}")
                
            except Exception as e:
                logger.error(f"   ❌ Prediction failed at step {step + 1}: {e}")
                logger.error(f"   🔍 [STEP {step + 1}] Error details: {type(e).__name__}: {str(e)}")
                import traceback
                logger.debug(traceback.format_exc())
                
                # Fallback: use last known value or mean
                if prediction_history:
                    pred_value = prediction_history[-1]
                    logger.warning(f"   ⚠️ [STEP {step + 1}] Using fallback (last prediction): {pred_value:.6f}")
                else:
                    pred_value = 0.0
                    logger.warning(f"   ⚠️ [STEP {step + 1}] Using fallback (zero): {pred_value:.6f}")
                predictions.append(pred_value)
                prediction_history.append(pred_value)
            
            # ✅ STEP 4: Update features for next period (unless this is the last step)
            if step < horizon - 1:
                current_row = self._update_features_for_next_period(
                    current_row=current_row,
                    step=step,
                    future_dates=future_dates,
                    prediction_history=prediction_history
                )
        
        return predictions
    
    def _prepare_prediction_row(self, current_row: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare a single row for prediction
        
        Ensures all features exist and types are correct
        """
        prediction_row = current_row.copy()
        
        # Ensure all expected features exist
        if self.expected_features:
            missing_features = [f for f in self.expected_features if f not in prediction_row.columns]
            if missing_features:
                for feature in missing_features:
                    prediction_row[feature] = 0.0
            
            # Reorder to match training schema
            prediction_row = prediction_row[self.expected_features].copy(deep=True)
        
        # Convert categorical features if needed
        if self.categorical_features:
            categorical_mapping = {
                col: 'category' for col in self.categorical_features 
                if col in prediction_row.columns and 
                not pd.api.types.is_categorical_dtype(prediction_row[col].dtype)
            }
            if categorical_mapping:
                prediction_row = prediction_row.astype(categorical_mapping, copy=True)
        
        return prediction_row
    
    def _update_features_for_next_period(self,
                                          current_row: pd.DataFrame,
                                          step: int,
                                          future_dates: List[pd.Timestamp],
                                          prediction_history: List[float]) -> pd.DataFrame:
        """
        Update all features for the next forecasting period
        
        This is the critical method that ensures proper feature updates:
        1. Update date
        2. Update temporal features (year, month, day, cyclical encoding)
        3. Update lag features using prediction history
        4. Update rolling statistics
        5. Update derived features (trend, momentum, YoY growth)
        """
        # ✅ 1. Update date
        if future_dates and step + 1 < len(future_dates):
            next_date = future_dates[step + 1]
            if self.date_col and self.date_col in current_row.columns:
                current_row.loc[current_row.index[0], self.date_col] = next_date
        
        # ✅ 2. Update temporal features
        if self.date_col and self.date_col in current_row.columns:
            current_row = self._update_temporal_features(current_row, self.date_col)
        
        # ✅ 3. Update lag features using prediction history
        if self.target_col:
            current_row = self._update_lag_features(current_row, prediction_history)
        
        # ✅ 4. Update rolling statistics
        if self.target_col:
            current_row = self._update_rolling_features(current_row, prediction_history)
        
        # ✅ 5. Update derived features (trend, momentum, YoY growth, expanding stats)
        if self.target_col:
            current_row = self._update_derived_features(current_row, prediction_history)
        
        # ✅ 6. Ensure all expected features still exist
        if self.expected_features:
            missing_features = [f for f in self.expected_features if f not in current_row.columns]
            for feature in missing_features:
                current_row[feature] = 0.0
            
            # Reorder and ensure correct types
            current_row = current_row[self.expected_features].copy(deep=True)
        
        # ✅ 7. Convert categorical features if needed
        if self.categorical_features:
            categorical_mapping = {
                col: 'category' for col in self.categorical_features 
                if col in current_row.columns and 
                not pd.api.types.is_categorical_dtype(current_row[col].dtype)
            }
            if categorical_mapping:
                current_row = current_row.astype(categorical_mapping, copy=True)
        
        return current_row
    
    def _update_temporal_features(self, row: pd.DataFrame, date_col: str) -> pd.DataFrame:
        """
        Update temporal features based on new date
        
        Handles:
        - Basic temporal features (year, month, day, quarter, week)
        - Cyclical encoding (sin/cos for seasonality)
        - Seasonal indicators (is_weekend, is_month_start, is_q4, etc.)
        """
        try:
            if date_col not in row.columns:
                return row
            
            date_value = pd.to_datetime(row[date_col].iloc[0])
            
            # Basic temporal features
            if 'year' in row.columns:
                row.loc[row.index[0], 'year'] = date_value.year
            if 'month' in row.columns:
                row.loc[row.index[0], 'month'] = date_value.month
            if 'day' in row.columns:
                row.loc[row.index[0], 'day'] = date_value.day
            if 'day_of_week' in row.columns or 'dayofweek' in row.columns:
                col = 'day_of_week' if 'day_of_week' in row.columns else 'dayofweek'
                row.loc[row.index[0], col] = date_value.dayofweek
            if 'quarter' in row.columns:
                row.loc[row.index[0], 'quarter'] = date_value.quarter
            if 'week_of_year' in row.columns:
                row.loc[row.index[0], 'week_of_year'] = date_value.isocalendar().week
            
            # Cyclical encoding for seasonality
            if 'day_sin' in row.columns:
                row.loc[row.index[0], 'day_sin'] = np.sin(2 * np.pi * date_value.dayofweek / 7)
            if 'day_cos' in row.columns:
                row.loc[row.index[0], 'day_cos'] = np.cos(2 * np.pi * date_value.dayofweek / 7)
            if 'month_sin' in row.columns:
                row.loc[row.index[0], 'month_sin'] = np.sin(2 * np.pi * date_value.month / 12)
            if 'month_cos' in row.columns:
                row.loc[row.index[0], 'month_cos'] = np.cos(2 * np.pi * date_value.month / 12)
            
            # Seasonal indicators
            if 'is_weekend' in row.columns:
                row.loc[row.index[0], 'is_weekend'] = 1 if date_value.dayofweek >= 5 else 0
            if 'is_month_start' in row.columns:
                row.loc[row.index[0], 'is_month_start'] = 1 if date_value.day == 1 else 0
            if 'is_month_end' in row.columns:
                row.loc[row.index[0], 'is_month_end'] = 1 if date_value.day == date_value.days_in_month else 0
            if 'is_q4' in row.columns:
                row.loc[row.index[0], 'is_q4'] = 1 if date_value.quarter == 4 else 0
            if 'is_year_end' in row.columns:
                row.loc[row.index[0], 'is_year_end'] = 1 if date_value.month == 12 else 0
            if 'is_year_start' in row.columns:
                row.loc[row.index[0], 'is_year_start'] = 1 if date_value.month == 1 else 0
            
            return row
            
        except Exception as e:
            logger.error(f"❌ Failed to update temporal features: {e}")
            return row
    
    def _update_lag_features(self, row: pd.DataFrame, prediction_history: List[float]) -> pd.DataFrame:
        """
        Update lag features using prediction history
        
        Uses previous predictions (and historical values) to update lag features
        """
        try:
            if not prediction_history:
                return row
            
            # Determine lag periods based on frequency
            if self.frequency == 'monthly':
                lag_periods = [1, 2, 3, 6, 12]
                prefix = 'monthly_sales_lag_'
            elif self.frequency == 'weekly':
                lag_periods = [1, 2, 4, 8, 13, 52]
                prefix = 'sales_lag_'
            else:  # daily
                lag_periods = [1, 2, 3, 7, 14, 21, 30]
                prefix = 'sales_lag_'
            
            # Also check for target-specific prefix
            if self.target_col:
                target_prefix = f'{self.target_col}_lag_'
            else:
                target_prefix = prefix
            
            # Update each lag feature
            for lag in lag_periods:
                # Try different naming conventions
                lag_cols = [
                    f'{prefix}{lag}',
                    f'{target_prefix}{lag}',
                    f'lag_{lag}'
                ]
                
                for lag_col in lag_cols:
                    if lag_col in row.columns:
                        # Get value from prediction history (going backwards)
                        if len(prediction_history) >= lag:
                            lag_value = prediction_history[-lag]
                            row.loc[row.index[0], lag_col] = lag_value
                            break
                        else:
                            # Not enough history, use last available value
                            row.loc[row.index[0], lag_col] = prediction_history[0] if prediction_history else 0.0
                            break
            
            # Also update basic lag features if they exist
            for basic_lag in ['sales_lag_1', f'{self.target_col}_lag_1' if self.target_col else None]:
                if basic_lag and basic_lag in row.columns:
                    row.loc[row.index[0], basic_lag] = prediction_history[-1] if prediction_history else 0.0
            
            return row
            
        except Exception as e:
            logger.error(f"❌ Failed to update lag features: {e}")
            return row
    
    def _update_rolling_features(self, row: pd.DataFrame, prediction_history: List[float]) -> pd.DataFrame:
        """
        Update rolling statistics using prediction history
        
        Calculates rolling mean, std, median from prediction history
        """
        try:
            if not prediction_history:
                return row
            
            history_series = pd.Series(prediction_history)
            
            # Determine rolling windows based on frequency
            if self.frequency == 'monthly':
                windows = [3, 6, 7, 12]
            elif self.frequency == 'weekly':
                windows = [4, 8, 13, 26]
            else:  # daily
                windows = [3, 7, 14, 30, 60]
            
            # Update rolling mean, std, median
            for window in windows:
                roll_mean_col = f'roll_mean_{window}'
                roll_std_col = f'roll_std_{window}'
                roll_median_col = f'roll_median_{window}'
                
                if len(history_series) >= window:
                    window_data = history_series.tail(window)
                    
                    if roll_mean_col in row.columns:
                        row.loc[row.index[0], roll_mean_col] = window_data.mean()
                    if roll_std_col in row.columns:
                        row.loc[row.index[0], roll_std_col] = window_data.std() if len(window_data) > 1 else 0.0
                    if roll_median_col in row.columns:
                        row.loc[row.index[0], roll_median_col] = window_data.median()
                else:
                    # Use available data
                    if len(history_series) > 0:
                        if roll_mean_col in row.columns:
                            row.loc[row.index[0], roll_mean_col] = history_series.mean()
                        if roll_std_col in row.columns:
                            row.loc[row.index[0], roll_std_col] = history_series.std() if len(history_series) > 1 else 0.0
                        if roll_median_col in row.columns:
                            row.loc[row.index[0], roll_median_col] = history_series.median()
            
            return row
            
        except Exception as e:
            logger.error(f"❌ Failed to update rolling features: {e}")
            return row
    
    def _update_derived_features(self, row: pd.DataFrame, prediction_history: List[float]) -> pd.DataFrame:
        """
        Update derived features (trend, momentum, YoY growth, expanding stats)
        """
        try:
            if not prediction_history or len(prediction_history) < 2:
                return row
            
            # Trend features
            if 'monthly_trend_3m' in row.columns:
                if len(prediction_history) >= 3:
                    row.loc[row.index[0], 'monthly_trend_3m'] = prediction_history[-1] - prediction_history[-3]
                else:
                    row.loc[row.index[0], 'monthly_trend_3m'] = 0.0
            
            # Momentum features
            momentum_cols = ['sales_momentum', 'momentum']
            for momentum_col in momentum_cols:
                if momentum_col in row.columns:
                    if len(prediction_history) >= 2:
                        row.loc[row.index[0], momentum_col] = prediction_history[-1] - prediction_history[-2]
                    else:
                        row.loc[row.index[0], momentum_col] = 0.0
            
            # Year-over-year growth
            if 'yoy_growth' in row.columns:
                if len(prediction_history) >= 12:
                    lag_1 = prediction_history[-1]
                    lag_12 = prediction_history[-12]
                    if lag_12 != 0:
                        row.loc[row.index[0], 'yoy_growth'] = (lag_1 / lag_12) - 1.0
                    else:
                        row.loc[row.index[0], 'yoy_growth'] = 0.0
                else:
                    row.loc[row.index[0], 'yoy_growth'] = 0.0
            
            # Expanding statistics
            history_series = pd.Series(prediction_history)
            if 'expanding_mean' in row.columns:
                row.loc[row.index[0], 'expanding_mean'] = history_series.mean()
            if 'expanding_std' in row.columns:
                row.loc[row.index[0], 'expanding_std'] = history_series.std() if len(history_series) > 1 else 0.0
            
            return row
            
        except Exception as e:
            logger.error(f"❌ Failed to update derived features: {e}")
            return row
    
    def _validate_individual_prediction(self, pred_value: float, prediction_history: List[float]) -> float:
        """
        Validate individual prediction for realism
        
        Checks:
        - Not NaN or infinite
        - Not negative (if target shouldn't be negative)
        - Not unreasonably large compared to history
        """
        # Check for NaN or infinite
        if not np.isfinite(pred_value):
            logger.warning(f"   ⚠️ Invalid prediction (NaN/Inf): {pred_value}, using fallback")
            if prediction_history:
                return prediction_history[-1]
            return 0.0
        
        # Check for negative values (if target should be non-negative)
        # Most business metrics (sales, revenue, quantity) should be non-negative
        if pred_value < 0:
            logger.warning(f"   ⚠️ Negative prediction: {pred_value}, clipping to 0")
            return 0.0
        
        # Check for unreasonably large values compared to history
        if prediction_history:
            hist_max = max(prediction_history)
            hist_mean = np.mean(prediction_history)
            hist_std = np.std(prediction_history)
            
            # Flag if prediction is more than 10 standard deviations above mean
            if hist_std > 0 and pred_value > hist_mean + 10 * hist_std:
                logger.warning(
                    f"   ⚠️ Unusually large prediction: {pred_value:.2f} "
                    f"(mean: {hist_mean:.2f}, std: {hist_std:.2f})"
                )
                # Cap at 3 standard deviations above mean
                capped_value = hist_mean + 3 * hist_std
                logger.info(f"      Capped to: {capped_value:.2f}")
                return capped_value
            
            # Flag if prediction is more than 10x the historical maximum
            if hist_max > 0 and pred_value > hist_max * 10:
                logger.warning(
                    f"   ⚠️ Prediction exceeds 10x historical max: {pred_value:.2f} vs max {hist_max:.2f}"
                )
                # Cap at 3x historical max
                capped_value = hist_max * 3
                logger.info(f"      Capped to: {capped_value:.2f}")
                return capped_value
        
        return pred_value
    
    def _validate_forecast_realism(self,
                                    predictions: List[float],
                                    historical_values: List[float],
                                    horizon: int) -> ForecastValidationResult:
        """
        Comprehensive forecast realism validation
        
        Checks:
        1. Prediction statistics (mean, std, range)
        2. Clustering detection (too many similar values)
        3. Comparison with historical data
        4. Trend continuity
        5. Volatility consistency
        6. Anomaly detection (outliers)
        """
        warnings = []
        errors = []
        details = {}
        
        if not predictions:
            errors.append("No predictions generated")
            return ForecastValidationResult(
                is_valid=False,
                warnings=warnings,
                errors=errors,
                validation_score=0.0,
                details=details
            )
        
        pred_array = np.array(predictions)
        
        # ✅ CHECK 1: Basic statistics validation
        details['prediction_statistics'] = {
            'mean': float(pred_array.mean()),
            'median': float(np.median(pred_array)),
            'std': float(pred_array.std()),
            'min': float(pred_array.min()),
            'max': float(pred_array.max()),
            'range': float(pred_array.max() - pred_array.min())
        }
        
        logger.info(f"   📊 Prediction statistics:")
        logger.info(f"      Mean: {details['prediction_statistics']['mean']:.4f}")
        logger.info(f"      Median: {details['prediction_statistics']['median']:.4f}")
        logger.info(f"      Std: {details['prediction_statistics']['std']:.4f}")
        logger.info(f"      Min: {details['prediction_statistics']['min']:.4f}")
        logger.info(f"      Max: {details['prediction_statistics']['max']:.4f}")
        logger.info(f"      Range: {details['prediction_statistics']['range']:.4f}")
        
        # ✅ CHECK 2: Clustering detection with detailed diagnostics
        unique_values = len(set([round(p, 2) for p in predictions]))
        unique_ratio = unique_values / len(predictions) if predictions else 0
        
        # Calculate clustering statistics
        pred_series = pd.Series(predictions)
        clustering_value = pred_series.mode().iloc[0] if len(pred_series.mode()) > 0 else pred_series.mean()
        clustering_count = (pred_series.round(2) == round(clustering_value, 2)).sum()
        clustering_percentage = (clustering_count / len(predictions)) * 100 if predictions else 0
        
        details['clustering'] = {
            'unique_values': unique_values,
            'total_predictions': len(predictions),
            'unique_ratio': unique_ratio,
            'clustering_value': float(clustering_value),
            'clustering_count': int(clustering_count),
            'clustering_percentage': float(clustering_percentage)
        }
        
        if unique_ratio < 0.1:  # Less than 10% unique values
            warnings.append(
                f"PREDICTION CLUSTERING DETECTED: Only {unique_values} unique values "
                f"(rounded to 2 decimals) out of {len(predictions)} predictions. "
                f"Predictions are clustering around {clustering_value:.2f} ({clustering_percentage:.1f}% of predictions)."
            )
            logger.warning(f"   ⚠️ PREDICTION CLUSTERING DETECTED:")
            logger.warning(f"      Only {unique_values} unique values out of {len(predictions)} predictions")
            logger.warning(f"      Clustering value: ~{clustering_value:.6f}")
            logger.warning(f"      {clustering_count} out of {len(predictions)} predictions ({clustering_percentage:.1f}%) cluster around this value")
            
            # ✅ DETAILED DIAGNOSTICS: Why are predictions clustering?
            logger.warning(f"   🔍 CLUSTERING DIAGNOSTICS:")
            
            # Analyze variance
            pred_std = pred_array.std()
            pred_mean = pred_array.mean()
            cv = (pred_std / pred_mean) * 100 if pred_mean > 0 else 0
            
            logger.warning(f"      Prediction variance: {pred_std:.6f}")
            logger.warning(f"      Coefficient of variation: {cv:.4f}%")
            logger.warning(f"      Range: {pred_array.max() - pred_array.min():.6f}")
            
            if pred_std < 0.01:
                logger.warning(f"      ⚠️ EXTREMELY LOW VARIANCE: Predictions are nearly constant (std < 0.01)")
                logger.warning(f"         Possible causes:")
                logger.warning(f"         - Model always outputs similar values")
                logger.warning(f"         - Features not updating properly between steps")
                logger.warning(f"         - Model not learning temporal dynamics")
            
            # Compare with historical variance
            if historical_values:
                hist_std = np.std(historical_values)
                hist_mean = np.mean(historical_values)
                hist_cv = (hist_std / hist_mean) * 100 if hist_mean > 0 else 0
                
                logger.warning(f"      Historical variance: {hist_std:.6f}")
                logger.warning(f"      Historical CV: {hist_cv:.4f}%")
                
                if hist_std > 0 and pred_std < hist_std * 0.1:
                    logger.warning(f"      ⚠️ PREDICTION VARIANCE IS < 10% OF HISTORICAL VARIANCE")
                    logger.warning(f"         This suggests the model is not capturing historical variability")
                    logger.warning(f"         Variance ratio: {pred_std / hist_std:.4f}")
            
            # Check if clustering value matches historical mean/median
            if historical_values:
                hist_mean = np.mean(historical_values)
                hist_median = np.median(historical_values)
                
                logger.warning(f"      Historical mean: {hist_mean:.6f}")
                logger.warning(f"      Historical median: {hist_median:.6f}")
                logger.warning(f"      Clustering value: {clustering_value:.6f}")
                
                if abs(clustering_value - hist_mean) < hist_mean * 0.05:
                    logger.warning(f"      ⚠️ CLUSTERING VALUE MATCHES HISTORICAL MEAN (±5%)")
                    logger.warning(f"         Difference: {abs(clustering_value - hist_mean):.6f} ({abs(clustering_value - hist_mean) / hist_mean * 100:.2f}%)")
                    logger.warning(f"         Model may be defaulting to historical mean")
                elif abs(clustering_value - hist_median) < hist_median * 0.05:
                    logger.warning(f"      ⚠️ CLUSTERING VALUE MATCHES HISTORICAL MEDIAN (±5%)")
                    logger.warning(f"         Difference: {abs(clustering_value - hist_median):.6f} ({abs(clustering_value - hist_median) / hist_median * 100:.2f}%)")
                    logger.warning(f"         Model may be defaulting to historical median")
                elif abs(clustering_value - historical_values[-1]) < abs(historical_values[-1]) * 0.05:
                    logger.warning(f"      ⚠️ CLUSTERING VALUE MATCHES LAST HISTORICAL VALUE (±5%)")
                    logger.warning(f"         Model may be using last value as constant forecast")
            
            # Log prediction distribution
            unique_preds_with_counts = pred_series.value_counts().head(10)
            logger.warning(f"      Top 10 prediction values and their counts:")
            for pred_val, count in unique_preds_with_counts.items():
                percentage = (count / len(predictions)) * 100
                logger.warning(f"         {pred_val:.6f}: {count} times ({percentage:.1f}%)")
            
            # Suggest potential fixes
            logger.warning(f"   💡 SUGGESTIONS TO FIX CLUSTERING:")
            logger.warning(f"      1. Check if features are updating correctly between prediction steps")
            logger.warning(f"      2. Verify lag features are using prediction history (not just historical data)")
            logger.warning(f"      3. Ensure temporal features (date, month, etc.) are updating for future periods")
            logger.warning(f"      4. Check if model was trained with sufficient variance in target variable")
            logger.warning(f"      5. Review feature importance to see which features drive predictions")
            logger.warning(f"      6. Consider if model needs retraining with different features")
            
            # Log first 10 and last 10 predictions for pattern analysis
            logger.warning(f"   🔍 PATTERN ANALYSIS:")
            logger.warning(f"      First 10 predictions: {[round(p, 4) for p in predictions[:10]]}")
            logger.warning(f"      Last 10 predictions: {[round(p, 4) for p in predictions[-10:]]}")
            
            # Check for monotonic patterns
            is_increasing = all(predictions[i] <= predictions[i+1] for i in range(len(predictions)-1))
            is_decreasing = all(predictions[i] >= predictions[i+1] for i in range(len(predictions)-1))
            is_constant = all(round(p, 4) == round(predictions[0], 4) for p in predictions)
            
            if is_constant:
                logger.warning(f"      ⚠️ ALL PREDICTIONS ARE IDENTICAL: {predictions[0]:.6f}")
            elif is_increasing:
                logger.warning(f"      ⚠️ PREDICTIONS ARE MONOTONICALLY INCREASING (may indicate feature drift)")
            elif is_decreasing:
                logger.warning(f"      ⚠️ PREDICTIONS ARE MONOTONICALLY DECREASING (may indicate feature drift)")
        
        # ✅ CHECK 3: Comparison with historical data
        if historical_values:
            hist_array = np.array(historical_values)
            hist_mean = hist_array.mean()
            hist_std = hist_array.std()
            hist_min = hist_array.min()
            hist_max = hist_array.max()
            
            pred_mean = pred_array.mean()
            pred_std = pred_array.std()
            
            details['historical_comparison'] = {
                'historical_mean': float(hist_mean),
                'historical_std': float(hist_std),
                'historical_min': float(hist_min),
                'historical_max': float(hist_max),
                'prediction_mean': float(pred_mean),
                'prediction_std': float(pred_std),
                'mean_diff_pct': float(((pred_mean / hist_mean) - 1) * 100) if hist_mean > 0 else 0,
                'std_diff_pct': float(((pred_std / hist_std) - 1) * 100) if hist_std > 0 else 0
            }
            
            logger.info(f"   📊 Comparison with historical data:")
            logger.info(f"      Historical mean: {hist_mean:.4f}, Prediction mean: {pred_mean:.4f}")
            logger.info(f"      Historical std: {hist_std:.4f}, Prediction std: {pred_std:.4f}")
            
            # Check if prediction mean is significantly different (>50%)
            if hist_mean > 0:
                mean_diff_pct = abs(((pred_mean / hist_mean) - 1) * 100)
                if mean_diff_pct > 50:
                    warnings.append(
                        f"Prediction mean ({pred_mean:.2f}) differs significantly from historical mean "
                        f"({hist_mean:.2f}) by {mean_diff_pct:.1f}%. This may indicate forecast bias."
                    )
            
            # Check if prediction range is significantly different
            hist_range = hist_max - hist_min
            pred_range = pred_array.max() - pred_array.min()
            if hist_range > 0:
                range_diff_pct = abs(((pred_range / hist_range) - 1) * 100)
                if range_diff_pct > 100:  # More than 2x different
                    warnings.append(
                        f"Prediction range ({pred_range:.2f}) is significantly different from historical "
                        f"range ({hist_range:.2f}) by {range_diff_pct:.1f}%. This may indicate "
                        f"unrealistic forecast volatility."
                    )
        
        # ✅ CHECK 4: Trend continuity
        if len(predictions) >= 3:
            first_half = predictions[:len(predictions)//2]
            second_half = predictions[len(predictions)//2:]
            
            first_half_mean = np.mean(first_half)
            second_half_mean = np.mean(second_half)
            
            if first_half_mean > 0:
                trend_change_pct = ((second_half_mean - first_half_mean) / first_half_mean) * 100
                
                details['trend'] = {
                    'first_half_mean': float(first_half_mean),
                    'second_half_mean': float(second_half_mean),
                    'trend_change_pct': float(trend_change_pct)
                }
                
                # Check for extreme trend changes (>100% change)
                if abs(trend_change_pct) > 100:
                    warnings.append(
                        f"Extreme trend change detected: {trend_change_pct:.1f}% change between first and "
                        f"second half of forecast. This may indicate unrealistic forecast behavior."
                    )
        
        # ✅ CHECK 5: Volatility consistency
        if historical_values and len(historical_values) > 1:
            hist_array = np.array(historical_values)
            hist_cv = (hist_array.std() / hist_array.mean()) * 100 if hist_array.mean() > 0 else 0
            pred_cv = (pred_array.std() / pred_array.mean()) * 100 if pred_array.mean() > 0 else 0
            
            details['volatility'] = {
                'historical_cv': float(hist_cv),
                'prediction_cv': float(pred_cv),
                'cv_diff': float(abs(pred_cv - hist_cv))
            }
            
            if hist_cv > 0:
                cv_diff_pct = abs((pred_cv / hist_cv) - 1) * 100
                if cv_diff_pct > 100:  # More than 2x different
                    warnings.append(
                        f"Prediction volatility (CV: {pred_cv:.1f}%) differs significantly from historical "
                        f"volatility (CV: {hist_cv:.1f}%) by {cv_diff_pct:.1f}%. This may indicate "
                        f"inconsistent forecast uncertainty."
                    )
        
        # ✅ CHECK 6: Anomaly detection (outliers)
        if historical_values:
            hist_array = np.array(historical_values)
            hist_mean = hist_array.mean()
            hist_std = hist_array.std()
            
            if hist_std > 0:
                z_scores = np.abs((pred_array - hist_mean) / hist_std)
                anomalies = np.where(z_scores > 3)[0].tolist()  # 3 standard deviations
                
                details['anomalies'] = {
                    'anomaly_count': len(anomalies),
                    'anomaly_periods': anomalies[:10],  # First 10
                    'max_z_score': float(z_scores.max()) if len(z_scores) > 0 else 0.0
                }
                
                if len(anomalies) > len(predictions) * 0.2:  # More than 20% anomalies
                    warnings.append(
                        f"High number of anomalies detected: {len(anomalies)} out of {len(predictions)} "
                        f"predictions are more than 3 standard deviations from historical mean. "
                        f"This may indicate forecast instability."
                    )
        
        # ✅ CHECK 7: Negative values check
        negative_count = np.sum(pred_array < 0)
        if negative_count > 0:
            errors.append(
                f"Found {negative_count} negative predictions. Most business metrics should be non-negative."
            )
            logger.error(f"   ❌ Found {negative_count} negative predictions")
        
        # ✅ CHECK 8: Zero variance check
        if pred_array.std() == 0:
            warnings.append(
                "All predictions are identical (zero variance). This suggests the model may not be "
                "capturing temporal dynamics properly."
            )
        
        # Calculate validation score (0.0 to 1.0)
        validation_score = 1.0
        
        # Penalize for errors
        validation_score -= len(errors) * 0.3
        
        # Penalize for warnings (less severe)
        validation_score -= len(warnings) * 0.1
        
        # Ensure score is in valid range
        validation_score = max(0.0, min(1.0, validation_score))
        
        details['validation_score'] = validation_score
        details['warning_count'] = len(warnings)
        details['error_count'] = len(errors)
        
        is_valid = len(errors) == 0 and validation_score >= 0.5
        
        if is_valid:
            logger.info(f"   ✅ Forecast validation passed (score: {validation_score:.2f})")
        else:
            logger.warning(f"   ⚠️ Forecast validation issues detected (score: {validation_score:.2f})")
            logger.warning(f"      Errors: {len(errors)}, Warnings: {len(warnings)}")
        
        return ForecastValidationResult(
            is_valid=is_valid,
            warnings=warnings,
            errors=errors,
            validation_score=validation_score,
            details=details
        )
    
    def _calculate_min_history_needed(self) -> int:
        """Calculate minimum history needed for reliable forecasting"""
        # Based on frequency and typical lag/rolling windows
        if self.frequency == 'monthly':
            return 12  # At least 1 year for monthly data
        elif self.frequency == 'weekly':
            return 52  # At least 1 year for weekly data
        elif self.frequency == 'quarterly':
            return 8  # At least 2 years for quarterly data
        elif self.frequency == 'yearly':
            return 5  # At least 5 years for yearly data
        else:  # daily
            return 30  # At least 30 days for daily data


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_recursive_forecaster(model: Any,
                                frequency: str = 'daily',
                                target_col: Optional[str] = None,
                                date_col: Optional[str] = None,
                                entity_col: Optional[str] = None,
                                expected_features: Optional[List[str]] = None,
                                categorical_features: Optional[List[str]] = None) -> RecursiveForecaster:
    """
    Factory function to create a RecursiveForecaster instance
    
    Args:
        model: Trained model with predict() method
        frequency: Data frequency
        target_col: Target variable column name
        date_col: Date column name
        entity_col: Entity identifier column
        expected_features: List of expected feature names
        categorical_features: List of categorical feature names
        
    Returns:
        RecursiveForecaster instance
    """
    return RecursiveForecaster(
        model=model,
        frequency=frequency,
        target_col=target_col,
        date_col=date_col,
        entity_col=entity_col,
        expected_features=expected_features,
        categorical_features=categorical_features
    )

