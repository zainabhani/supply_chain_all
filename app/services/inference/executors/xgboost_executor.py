"""
XGBoost Model Executor (improved debugging + safe preprocessing)
"""

import logging
import joblib
import pandas as pd
import numpy as np
import json
import os
import traceback
from typing import Any, Optional, Dict

from app.services.inference.base_model_executor import (
    BaseModelExecutor, ModelMetadata, ForecastResult,
    ModelType, register_executor
)

logger = logging.getLogger(__name__)


def _create_sklearn_compatibility_class():
    """Create compatibility class for deprecated sklearn._RemainderColsList"""
    class _RemainderColsListCompat:
        """Compatibility class for deprecated sklearn._RemainderColsList"""
        def __init__(self, *args, **kwargs):
            # Accept any arguments but don't store them
            # This allows unpickling to succeed even if structure changed
            pass
        
        def __getattr__(self, name):
            # Return None for any attribute access
            # This prevents AttributeErrors during unpickling
            return None
        
        def __setstate__(self, state):
            # Allow setstate during unpickling
            pass
        
        def __reduce__(self):
            # Provide custom pickling behavior
            return (type(self), ())
    
    return _RemainderColsListCompat


@register_executor(ModelType.XGBOOST)
class XGBoostExecutor(BaseModelExecutor):
    """XGBoost model executor with proper feature handling and debug logging"""

    def __init__(self, metadata: ModelMetadata):
        super().__init__(metadata)
        # Store temporal context for postprocessing
        self._last_historical_date: Optional[pd.Timestamp] = None
        self._frequency: Optional[str] = None
        self._future_dates: Optional[List[pd.Timestamp]] = None

    def load_model(self, model_path: str) -> bool:
        """Load XGBoost model from file with sklearn compatibility handling"""
        try:
            # Try standard loading first
            self.model = joblib.load(model_path)
            self._is_loaded = True
            logger.info(f"✅ XGBoost model loaded: {model_path}")
            return True
        except (AttributeError, ValueError) as e:
            error_str = str(e)
            
            # Check if it's the sklearn version compatibility issue
            if '_RemainderColsList' in error_str or 'Can\'t get attribute' in error_str:
                logger.warning(f"⚠️ Model uses deprecated sklearn format. Attempting compatibility fix...")
                
                # Method 1: Try to patch sklearn module with missing class
                try:
                    from sklearn.compose._column_transformer import ColumnTransformer
                    from sklearn.compose import _column_transformer
                    
                    # Create a compatibility class if it doesn't exist
                    if not hasattr(_column_transformer, '_RemainderColsList'):
                        # Try to import from older sklearn location or create stub
                        try:
                            # In some sklearn versions, this might be in a different location
                            from sklearn.compose._column_transformer import _RemainderColsList as RemainderColsList
                            _column_transformer._RemainderColsList = RemainderColsList
                            logger.info("✅ Found _RemainderColsList in alternative location")
                        except ImportError:
                            # Create a compatibility class that mimics the old behavior
                            logger.warning("⚠️ Creating compatibility stub for _RemainderColsList")
                            
                            _RemainderColsListCompat = _create_sklearn_compatibility_class()
                            
                            # Add to the module so joblib can find it
                            _column_transformer._RemainderColsList = _RemainderColsListCompat
                            # Also try adding to sys.modules
                            import sys
                            if 'sklearn.compose._column_transformer' in sys.modules:
                                sys.modules['sklearn.compose._column_transformer']._RemainderColsList = _RemainderColsListCompat
                    
                    # Try loading again with patched module
                    self.model = joblib.load(model_path)
                    self._is_loaded = True
                    logger.info(f"✅ XGBoost model loaded with compatibility patch: {model_path}")
                    return True
                    
                except Exception as patch_error:
                    logger.warning(f"⚠️ Compatibility patch failed: {patch_error}. Trying alternative approach...")
                    
                    # Method 2: Try loading with custom pickle handling
                    try:
                        import pickle
                        import io
                        
                        # Create and register compatibility class
                        _RemainderColsListCompat = _create_sklearn_compatibility_class()
                        
                        # Register the compatibility class in the sklearn module
                        import sys
                        import sklearn.compose._column_transformer as ct_module
                        ct_module._RemainderColsList = _RemainderColsListCompat
                        if 'sklearn.compose._column_transformer' in sys.modules:
                            sys.modules['sklearn.compose._column_transformer']._RemainderColsList = _RemainderColsListCompat
                        
                        # Now try loading with standard joblib
                        self.model = joblib.load(model_path)
                        
                        self._is_loaded = True
                        logger.info(f"✅ XGBoost model loaded with custom unpickler: {model_path}")
                        return True
                        
                    except Exception as unpickle_error:
                        logger.error(f"❌ Custom unpickler failed: {unpickle_error}")
                        logger.error(f"❌ Original error: {e}")
                        logger.error(f"   This is likely a sklearn version mismatch. Model was saved with older sklearn.")
                        logger.error(f"   Suggested fix: Retrain model with current sklearn version, or downgrade sklearn.")
                        self._is_loaded = False
                        return False
            else:
                # Different error, re-raise it
                logger.error(f"❌ Failed to load XGBoost model: {e}")
                logger.debug(traceback.format_exc())
                self._is_loaded = False
                return False
        except Exception as e:
            logger.error(f"❌ Failed to load XGBoost model: {e}")
            logger.debug(traceback.format_exc())
            self._is_loaded = False
            return False

    def validate_input(self, data: pd.DataFrame) -> bool:
        """Validate input data has required features"""
        if not isinstance(data, pd.DataFrame):
            logger.error("XGBoost requires DataFrame input")
            return False

        # Log quick diagnostics
        logger.info(f"🔎 Validating input for model '{self.metadata.model_name}': shape={data.shape}")
        logger.debug(f"Columns: {list(data.columns)}")
        logger.debug(f"Sample values:\n{data.head(3).to_dict(orient='list')}")

        # Check required features
        missing_features = []
        for feature in self.metadata.required_features:
            if feature not in data.columns:
                missing_features.append(feature)

        if missing_features:
            logger.warning(f"⚠️ Missing features for {self.metadata.model_name}: {missing_features}")
            # XGBoost can handle missing features, but we log warnings
            # If you want to enforce presence, return False here.

        logger.info(f"✅ XGBoost input validated: {data.shape}")
        return True

    def preprocess(self, data: pd.DataFrame, horizon: int) -> pd.DataFrame:
        """XGBoost preprocessing - ensure proper feature order and safe conversions"""
        logger.info("🔧 XGBoost preprocessing start")
        processed_data = data.copy()

        # Keep original columns for debugging
        processed_data.attrs['__original_columns__'] = list(data.columns)

        # Detect candidate date/datetime columns and avoid coercing them to numeric
        datetime_cols = []
        for col in processed_data.columns:
            try:
                if pd.api.types.is_datetime64_any_dtype(processed_data[col]) or pd.api.types.is_datetime64tz_dtype(processed_data[col]):
                    datetime_cols.append(col)
                # also treat obvious name matches as datetime candidates
                elif 'date' in col.lower() or 'ds' == col.lower() or 'time' in col.lower():
                    # try conversion if it's string-like
                    try:
                        processed_data[col] = pd.to_datetime(processed_data[col])
                        datetime_cols.append(col)
                    except Exception:
                        # keep as-is (string) but do not coerce to numeric
                        pass
            except Exception:
                # safe fallback
                pass

        # Convert object columns to numeric when appropriate — but skip datetime-like and the target column
        for col in processed_data.select_dtypes(include=['object']).columns:
            if col in datetime_cols or col == self.metadata.target_column:
                continue
            # Try numeric conversion where it makes sense (safe)
            processed_data[col] = pd.to_numeric(processed_data[col], errors='coerce')

        # Fill numeric NaNs with 0 as a safe default (XGBoost tolerates NaN but keep deterministic)
        numeric_cols = processed_data.select_dtypes(include=[np.number]).columns
        processed_data[numeric_cols] = processed_data[numeric_cols].fillna(0)

        # Replace inf values
        processed_data = processed_data.replace([np.inf, -np.inf], 0)

        logger.info(f"   Processed shape: {processed_data.shape}")
        logger.debug(f"   Processed columns: {list(processed_data.columns)}")
        logger.debug(f"   Datetime columns detected: {datetime_cols}")

        return processed_data

    def predict(self, preprocessed_data: pd.DataFrame, horizon: int) -> np.ndarray:
        """
        MULTI-STEP FORECASTING: Generate recursive predictions for future periods
        Uses last known period as starting point and recursively predicts horizon steps ahead
        """
        logger.info(f"🤖 XGBoost predicting {horizon} periods for model {self.metadata.model_name}")

        try:
            # Get metadata from data attributes
            date_col = preprocessed_data.attrs.get('date_column')
            target_col = preprocessed_data.attrs.get('target_column')
            frequency = preprocessed_data.attrs.get('model_frequency', 'daily')
            entity_col = preprocessed_data.attrs.get('entity_column')
            
            logger.info(f"   📊 Forecasting {horizon} periods ahead")
            logger.info(f"   📅 Frequency: {frequency}, Date column: {date_col}, Target: {target_col}")
            
            # ✅ STEP 1: Prepare starting point - Aggregate by date if multiple rows per date exist
            if date_col and date_col in preprocessed_data.columns:
                preprocessed_data = preprocessed_data.sort_values(date_col).reset_index(drop=True)
                logger.info(f"   📅 Data sorted by {date_col}: {preprocessed_data[date_col].min()} to {preprocessed_data[date_col].max()}")
                
                # Check if we have multiple rows per date (multiple stores/items per day)
                date_counts = preprocessed_data.groupby(date_col).size()
                max_rows_per_date = date_counts.max()
                
                if max_rows_per_date > 1:
                    logger.info(f"   📊 Detected multiple rows per date (max {max_rows_per_date} rows/date)")
                    logger.info(f"   🔄 Aggregating by date to get single row per day...")
                    
                    # Get target column from data
                    target_col_for_agg = None
                    for col in ['sales', 'demand', 'revenue', 'value', 'y', 'target']:
                        if col in preprocessed_data.columns:
                            target_col_for_agg = col
                            break
                    
                    # Aggregate numeric columns by date (sum for sales, mean for features)
                    agg_dict = {}
                    for col in preprocessed_data.columns:
                        if col == date_col:
                            continue
                        elif col == target_col_for_agg:
                            agg_dict[col] = 'sum'  # Sum sales across stores/items
                        elif pd.api.types.is_numeric_dtype(preprocessed_data[col]):
                            # For features, use mean (or keep first value for categorical-like)
                            if any(x in col.lower() for x in ['year', 'month', 'day', 'quarter', 'week']):
                                agg_dict[col] = 'first'  # Temporal features are same per date
                            elif 'lag' in col.lower() or 'roll' in col.lower():
                                agg_dict[col] = 'mean'  # Lag/rolling features use mean
                            else:
                                agg_dict[col] = 'mean'  # Other numeric features use mean
                        else:
                            agg_dict[col] = 'first'  # Categorical/string columns use first
                    
                    # Aggregate by date
                    preprocessed_data = preprocessed_data.groupby(date_col, as_index=False).agg(agg_dict)
                    logger.info(f"   ✅ Aggregated to {len(preprocessed_data)} rows (one per date)")
                    logger.info(f"   📊 Example aggregated sales for last date: {preprocessed_data[target_col_for_agg].iloc[-1] if target_col_for_agg else 'N/A'}")
            
            if len(preprocessed_data) > 0:
                starting_row = preprocessed_data.iloc[-1:].copy()
                logger.info(f"   ✅ Using last period as starting point: {len(starting_row)} row(s)")
                if date_col and date_col in starting_row.columns:
                    logger.info(f"   📅 Starting date: {starting_row[date_col].iloc[0]}")
            else:
                raise ValueError("No data available for forecasting")
            
            # ✅ STEP 2: Prepare feature schema - Calculate missing features from actual data
            try:
                expected = [f for f in self.metadata.required_features if f in starting_row.columns]
                if expected:
                    missing = [f for f in self.metadata.required_features if f not in starting_row.columns]
                    if missing:
                        logger.info(f"   🔧 Calculating {len(missing)} missing features from actual data...")
                        
                        # Get target column for calculations
                        target_col_for_calc = None
                        for col in ['sales', 'demand', 'revenue', 'value', 'y', 'target']:
                            if col in starting_row.columns or col in preprocessed_data.columns:
                                target_col_for_calc = col
                                break
                        
                        for feature in missing:
                            # Calculate from actual data instead of zeros
                            if feature == 'shop_id' and ('store' in starting_row.columns or 'store' in preprocessed_data.columns):
                                if 'store' in starting_row.columns:
                                    starting_row[feature] = starting_row['store'].iloc[0] if len(starting_row) > 0 else 0.0
                                else:
                                    starting_row[feature] = preprocessed_data['store'].iloc[-1] if 'store' in preprocessed_data.columns else 0.0
                                logger.info(f"   ✅ Created '{feature}' from actual 'store' column: {starting_row[feature].iloc[0]}")
                                
                            elif feature == 'shop_avg_sales' and target_col_for_calc:
                                if target_col_for_calc in preprocessed_data.columns:
                                    avg_sales = preprocessed_data[target_col_for_calc].mean() if len(preprocessed_data) > 0 else 0.0
                                    starting_row[feature] = avg_sales
                                    logger.info(f"   ✅ Created '{feature}' = {avg_sales:.2f} from actual {target_col_for_calc} mean")
                                else:
                                    starting_row[feature] = 0.0
                                    
                            elif feature == 'unique_items' and ('item' in preprocessed_data.columns or 'item_id' in preprocessed_data.columns):
                                item_col = 'item' if 'item' in preprocessed_data.columns else 'item_id'
                                unique_count = preprocessed_data[item_col].nunique() if len(preprocessed_data) > 0 else 0
                                starting_row[feature] = float(unique_count)
                                logger.info(f"   ✅ Created '{feature}' = {unique_count:.0f} from counting unique items in dataset")
                                
                            else:
                                # Last resort: use 0.0
                                starting_row[feature] = 0.0
                                logger.debug(f"   ➕ Created missing feature: {feature} = 0.0 (no calculation possible)")
                    
                    starting_row = starting_row[self.metadata.required_features].copy(deep=True)
                else:
                    starting_row = starting_row.copy()
            except Exception as e:
                logger.warning(f"   ⚠️ Feature schema preparation failed: {e}, using starting row as-is")
                starting_row = starting_row.copy()
            
            # ✅ STEP 3: Generate future dates and store temporal context
            if not date_col:
                future_dates = None
                self._last_historical_date = None
                self._frequency = frequency
                self._future_dates = None
            else:
                last_date = pd.to_datetime(starting_row[date_col].iloc[0])
                future_dates = self._generate_future_dates(last_date, horizon, frequency)
                
                # ✅ Store temporal context for postprocessing
                self._last_historical_date = last_date
                self._frequency = frequency
                self._future_dates = future_dates
            
            # ✅ STEP 4: Initialize forecasting state
            historical_values = []
            if target_col and target_col in preprocessed_data.columns:
                max_lag_needed = 12 if frequency == 'monthly' else 30
                historical_values = preprocessed_data[target_col].tail(max_lag_needed).tolist()
            
            # ✅ STEP 5: Recursive forecasting
            predictions = []
            current_row = starting_row.copy()
            prediction_history = historical_values.copy()
            
            logger.info(f"   🔄 Starting recursive forecasting for {horizon} periods...")
            
            # ✅ DEBUG: Log historical data statistics for comparison
            if historical_values:
                hist_array = np.array(historical_values)
                logger.info(f"   📊 Historical data statistics:")
                logger.info(f"      Count: {len(historical_values)}")
                logger.info(f"      Mean: {hist_array.mean():.2f}")
                logger.info(f"      Median: {np.median(hist_array):.2f}")
                logger.info(f"      Std: {hist_array.std():.2f}")
                logger.info(f"      Min: {hist_array.min():.2f}")
                logger.info(f"      Max: {hist_array.max():.2f}")
                logger.info(f"      Last 5 values: {historical_values[-5:]}")
            else:
                logger.warning(f"   ⚠️ No historical values available")
            
            # ✅ DEBUG: Log feature importance if available
            try:
                if hasattr(self.model, 'feature_importances_'):
                    importance = self.model.feature_importances_
                    expected_features = getattr(self.metadata, 'required_features', None) or starting_row.columns.tolist()
                    if expected_features and len(expected_features) == len(importance):
                        feature_importance = dict(zip(expected_features, importance))
                        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
                        logger.info(f"   🎯 Top 10 Feature Importance:")
                        for feature, imp in top_features:
                            logger.info(f"      {feature}: {imp:.4f}")
            except Exception as e:
                logger.debug(f"   ⚠️ Could not retrieve feature importance: {e}")
            
            # ✅ DEBUG: Log starting point features (most recent data point)
            logger.info(f"   📋 Starting point feature values (most recent data point):")
            starting_features = starting_row.iloc[0].to_dict()
            
            # Group features for better readability
            temporal_features = {k: v for k, v in starting_features.items() 
                               if any(t in k.lower() for t in ['year', 'month', 'day', 'quarter', 'week', 'date'])}
            lag_features = {k: v for k, v in starting_features.items() 
                           if 'lag' in k.lower()}
            rolling_features = {k: v for k, v in starting_features.items() 
                              if 'roll' in k.lower() or 'mean' in k.lower() or 'std' in k.lower() or 'median' in k.lower()}
            other_features = {k: v for k, v in starting_features.items() 
                             if k not in temporal_features and k not in lag_features 
                             and k not in rolling_features}
            
            if temporal_features:
                logger.info(f"      📅 Temporal features ({len(temporal_features)}):")
                for key, value in sorted(temporal_features.items())[:15]:
                    logger.info(f"         {key}: {value}")
            
            if lag_features:
                logger.info(f"      ⏮️  Lag features ({len(lag_features)}):")
                for key, value in sorted(lag_features.items())[:10]:
                    logger.info(f"         {key}: {value:.2f}" if isinstance(value, (int, float)) else f"         {key}: {value}")
            
            if rolling_features:
                logger.info(f"      📈 Rolling features ({len(rolling_features)}):")
                for key, value in sorted(rolling_features.items())[:10]:
                    logger.info(f"         {key}: {value:.2f}" if isinstance(value, (int, float)) else f"         {key}: {value}")
            
            if other_features:
                logger.info(f"      📊 Other features ({len(other_features)}):")
                for key, value in sorted(other_features.items())[:15]:
                    logger.info(f"         {key}: {value:.2f}" if isinstance(value, (int, float)) else f"         {key}: {value}")
            
            for step in range(horizon):
                logger.debug(f"   Step {step + 1}/{horizon}: Predicting...")
                
                # Prepare row for prediction
                try:
                    expected = [f for f in self.metadata.required_features if f in current_row.columns]
                    if expected:
                        prediction_row = current_row[expected].copy(deep=True)
                    else:
                        prediction_row = current_row.copy()
                except Exception:
                    prediction_row = current_row.copy()
                
                # ✅ DEBUG: Log input features for first prediction (detailed analysis)
                if step == 0:
                    logger.info(f"   🔍 Detailed input features for FIRST prediction (Step 1):")
                    first_pred_features = prediction_row.iloc[0].to_dict()
                    
                    # Log key features that might influence prediction
                    key_feature_categories = {
                        'Date/Temporal': [k for k in first_pred_features.keys() 
                                        if any(t in k.lower() for t in ['year', 'month', 'day', 'quarter', 'week', 'date'])],
                        'Lag Features': [k for k in first_pred_features.keys() if 'lag' in k.lower()],
                        'Rolling Stats': [k for k in first_pred_features.keys() 
                                        if any(r in k.lower() for r in ['roll', 'mean', 'std', 'median'])],
                        'Derived/Trend': [k for k in first_pred_features.keys() 
                                        if any(d in k.lower() for d in ['trend', 'momentum', 'growth', 'expanding'])]
                    }
                    
                    for category, features in key_feature_categories.items():
                        if features:
                            logger.info(f"      {category}:")
                            for feat in features[:10]:
                                val = first_pred_features[feat]
                                if isinstance(val, (int, float, np.number)):
                                    logger.info(f"         {feat}: {val:.4f}")
                                else:
                                    logger.info(f"         {feat}: {val}")
                
                # Make prediction
                try:
                    pred = self.model.predict(prediction_row)
                    if isinstance(pred, (list, np.ndarray)):
                        pred_value = float(np.array(pred).flatten()[0])
                    else:
                        pred_value = float(pred)
                    predictions.append(pred_value)
                    prediction_history.append(pred_value)
                    
                    # ✅ DEBUG: Detailed logging for first prediction
                    if step == 0:
                        logger.info(f"   ✅ FIRST PREDICTION ANALYSIS:")
                        logger.info(f"      Predicted value: {pred_value:.4f}")
                        if historical_values:
                            hist_mean = np.array(historical_values).mean()
                            hist_median = np.median(historical_values)
                            logger.info(f"      Historical mean: {hist_mean:.4f}")
                            logger.info(f"      Historical median: {hist_median:.4f}")
                            logger.info(f"      Difference from mean: {pred_value - hist_mean:.4f} ({((pred_value / hist_mean) - 1) * 100:.2f}%)")
                            logger.info(f"      Difference from median: {pred_value - hist_median:.4f} ({((pred_value / hist_median) - 1) * 100:.2f}%)")
                        logger.info(f"      Last historical value: {historical_values[-1] if historical_values else 'N/A'}")
                        logger.info(f"      Difference from last: {pred_value - historical_values[-1]:.4f} ({((pred_value / historical_values[-1]) - 1) * 100:.2f}%)" if historical_values else "")
                    
                    logger.debug(f"      Step {step + 1}: Predicted {pred_value:.2f}")
                except Exception as e:
                    logger.error(f"   ❌ Prediction failed at step {step + 1}: {e}")
                    if prediction_history:
                        pred_value = prediction_history[-1]
                    else:
                        pred_value = 0.0
                    predictions.append(pred_value)
                    prediction_history.append(pred_value)
                
                # ✅ STEP 6: Update features for next period
                if step < horizon - 1:
                    if future_dates:
                        next_date = future_dates[step + 1]
                        current_row[date_col] = next_date
                    
                    if date_col and date_col in current_row.columns:
                        current_row = self._update_temporal_features(current_row, date_col)
                    
                    if target_col:
                        current_row = self._update_lag_features(
                            current_row, target_col, prediction_history, frequency, entity_col
                        )
                        current_row = self._update_rolling_features(
                            current_row, target_col, prediction_history, frequency, entity_col
                        )
                    
                    current_row = self._update_derived_features(
                        current_row, target_col, prediction_history, entity_col
                    )
                    
                    try:
                        expected = [f for f in self.metadata.required_features if f in current_row.columns]
                        missing = [f for f in self.metadata.required_features if f not in current_row.columns]
                        for feature in missing:
                            current_row[feature] = 0.0
                        if expected:
                            current_row = current_row[self.metadata.required_features].copy(deep=True)
                    except Exception:
                        pass
            
            predictions_array = np.array(predictions)
            logger.info(f"✅ XGBoost recursive forecasting complete: {len(predictions_array)} predictions")
            
            # ✅ DEBUG: Log prediction statistics
            if predictions:
                pred_array = np.array(predictions)
                logger.info(f"   📊 Prediction statistics:")
                logger.info(f"      Mean: {pred_array.mean():.4f}")
                logger.info(f"      Median: {np.median(pred_array):.4f}")
                logger.info(f"      Std: {pred_array.std():.4f}")
                logger.info(f"      Min: {pred_array.min():.4f}")
                logger.info(f"      Max: {pred_array.max():.4f}")
                logger.info(f"      Range: {pred_array.max() - pred_array.min():.4f}")
                logger.info(f"      First 5: {predictions[:5]}")
                logger.info(f"      Last 5: {predictions[-5:]}")
                
                # Check for clustering around a specific value
                unique_values = len(set([round(p, 2) for p in predictions]))
                if unique_values < len(predictions) * 0.1:
                    logger.warning(f"   ⚠️ PREDICTION CLUSTERING DETECTED:")
                    logger.warning(f"      Only {unique_values} unique values (rounded to 2 decimals) out of {len(predictions)} predictions")
                    logger.warning(f"      This suggests predictions are clustering around similar values")
                
                # Compare with historical statistics
                if historical_values:
                    hist_mean = np.array(historical_values).mean()
                    hist_std = np.array(historical_values).std()
                    logger.info(f"   📊 Comparison with historical data:")
                    logger.info(f"      Historical mean: {hist_mean:.4f}, Prediction mean: {pred_array.mean():.4f}")
                    logger.info(f"      Historical std: {hist_std:.4f}, Prediction std: {pred_array.std():.4f}")
                    if hist_std > 0:
                        logger.info(f"      Coefficient of variation (hist): {(hist_std / hist_mean) * 100:.2f}%")
                    if pred_array.std() > 0:
                        logger.info(f"      Coefficient of variation (pred): {(pred_array.std() / pred_array.mean()) * 100:.2f}%")
            
            return predictions_array

        except Exception as e:
            logger.error(f"❌ XGBoost prediction failed: {e}")
            logger.debug(traceback.format_exc())

            # If metadata requests debug dumping, write inputs + stacktrace
            try:
                if getattr(self.metadata, 'debug', False) or (isinstance(getattr(self.metadata, 'version', None), str) and 'debug' in self.metadata.version.lower()):
                    debug_dir = '/tmp/xgboost_executor_debug'
                    os.makedirs(debug_dir, exist_ok=True)
                    debug_payload = {
                        'model_name': self.metadata.model_name,
                        'error': str(e),
                        'traceback': traceback.format_exc(),
                        'input_columns': list(preprocessed_data.columns) if isinstance(preprocessed_data, pd.DataFrame) else None,
                        'input_sample': preprocessed_data.head(5).to_dict(orient='list') if isinstance(preprocessed_data, pd.DataFrame) else None
                    }
                    fname = os.path.join(debug_dir, f"debug_{self.metadata.model_name}_{int(pd.Timestamp.now().timestamp())}.json")
                    with open(fname, 'w') as fh:
                        json.dump(debug_payload, fh, default=str, indent=2)
                    logger.warning(f"🔍 Wrote debug dump: {fname}")
            except Exception:
                logger.debug("Failed to write debug dump")

            # Re-raise to allow upper layers to capture and surface the error
            raise


    def postprocess(self, raw_predictions: np.ndarray, horizon: int) -> ForecastResult:
        """Transform XGBoost predictions to standardized format with temporal context and validation"""
        logger.info("🔄 Postprocessing XGBoost predictions")

        try:
            predictions_array = np.array(raw_predictions).flatten()
            
            # ✅ STEP 1: Validate we have exactly horizon predictions
            if len(predictions_array) < horizon:
                logger.warning(f"   ⚠️ Only {len(predictions_array)} predictions but horizon is {horizon}")
                logger.warning(f"   Padding with last value to reach horizon")
                if len(predictions_array) > 0:
                    last_value = predictions_array[-1]
                    padding = np.full(horizon - len(predictions_array), last_value)
                    predictions_array = np.concatenate([predictions_array, padding])
                else:
                    predictions_array = np.zeros(horizon)
            elif len(predictions_array) > horizon:
                logger.warning(f"   ⚠️ Received {len(predictions_array)} predictions but horizon is {horizon}")
                logger.warning(f"   Taking last {horizon} predictions (ensuring future periods only)")
                predictions_array = predictions_array[-horizon:]
            
            # ✅ STEP 2: Ensure we have exactly horizon predictions
            if len(predictions_array) != horizon:
                logger.error(f"   ❌ Prediction count mismatch: {len(predictions_array)} != {horizon}")
                raise ValueError(f"Expected exactly {horizon} predictions, got {len(predictions_array)}")
            
            logger.info(f"   ✅ Validated: {len(predictions_array)} predictions for {horizon} periods")
            
            # ✅ STEP 3: Generate temporal context (forecast dates)
            forecast_dates = []
            forecast_start_date = None
            forecast_end_date = None
            
            if self._future_dates and len(self._future_dates) == horizon:
                forecast_dates = [date.isoformat() for date in self._future_dates]
                forecast_start_date = self._future_dates[0].isoformat() if self._future_dates else None
                forecast_end_date = self._future_dates[-1].isoformat() if self._future_dates else None
                logger.info(f"   📅 Using stored future dates: {forecast_start_date} to {forecast_end_date}")
            elif self._last_historical_date and self._frequency:
                future_dates = self._generate_future_dates(self._last_historical_date, horizon, self._frequency)
                forecast_dates = [date.isoformat() for date in future_dates]
                forecast_start_date = future_dates[0].isoformat() if future_dates else None
                forecast_end_date = future_dates[-1].isoformat() if future_dates else None
                logger.info(f"   📅 Generated future dates: {forecast_start_date} to {forecast_end_date}")
            else:
                logger.warning("   ⚠️ No temporal context available, using sequential date indices")
                from datetime import datetime, timedelta
                base_date = datetime.now()
                for i in range(horizon):
                    forecast_dates.append((base_date + timedelta(days=i)).isoformat())
                forecast_start_date = forecast_dates[0] if forecast_dates else None
                forecast_end_date = forecast_dates[-1] if forecast_dates else None
            
            # ✅ STEP 4: Ensure predictions are for future periods (not historical)
            if self._last_historical_date:
                first_forecast_date = pd.to_datetime(forecast_dates[0]) if forecast_dates else None
                if first_forecast_date and first_forecast_date <= self._last_historical_date:
                    logger.warning(f"   ⚠️ First forecast date ({first_forecast_date}) is not after last historical date ({self._last_historical_date})")
                else:
                    logger.info(f"   ✅ Forecasts are for future periods: starting {first_forecast_date} (after last historical {self._last_historical_date})")
            
            predictions = predictions_array.tolist()  # Convert to list for ForecastResult
            
            # confidence intervals
            confidence_lower, confidence_upper = self._calculate_xgboost_confidence(predictions_array)
            
            # Convert confidence intervals to list of tuples as expected by ForecastResult
            confidence_intervals = [
                (float(lower), float(upper)) 
                for lower, upper in zip(confidence_lower, confidence_upper)
            ]
            
            # feature importance
            feature_importance = self._get_feature_importance()

            # create a debug id for traceability
            debug_id = f"{self.metadata.model_name}-{int(pd.Timestamp.now().timestamp())}"

            metadata = {
                'model_name': self.metadata.model_name,
                'model_type': 'xgboost',
                'timestamp': pd.Timestamp.now().isoformat(),
                'feature_importance': feature_importance,
                'executor_version': '1.0',
                'debug_id': debug_id,
                'forecast_horizon': int(horizon),  # Ensure native Python int
                # ✅ Temporal context
                'forecast_start_date': forecast_start_date,
                'forecast_end_date': forecast_end_date,
                'forecast_dates': forecast_dates,
                'last_historical_date': self._last_historical_date.isoformat() if self._last_historical_date else None,
                'frequency': self._frequency,
                'prediction_count': len(predictions),
                'is_future_periods': True  # Explicitly mark as future predictions
            }

            # If preprocess attached a sample, include it
            # find a way to attach sample if available (best effort)
            try:
                # Some upstream code may have set attrs on DataFrame and we still have reference in memory - best effort only
                # Not guaranteed — but we try to include if available.
                metadata['input_sample'] = getattr(self, '_last_input_sample', None)
            except Exception:
                pass

            return ForecastResult(
                predictions=predictions,
                confidence_intervals=confidence_intervals,
                model_name=self.metadata.model_name,
                metadata=metadata
            )
        except Exception as e:
            logger.error(f"❌ Postprocessing failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise

    def _generate_future_dates(self, last_date: pd.Timestamp, horizon: int, frequency: str) -> list:
        """Generate future dates based on frequency"""
        try:
            future_dates = []
            current_date = last_date
            
            freq_map = {
                'daily': pd.DateOffset(days=1),
                'weekly': pd.DateOffset(weeks=1),
                'monthly': pd.DateOffset(months=1),
                'quarterly': pd.DateOffset(months=3),
                'yearly': pd.DateOffset(years=1)
            }
            
            date_offset = freq_map.get(frequency.lower(), pd.DateOffset(days=1))
            
            for i in range(horizon):
                current_date = current_date + date_offset
                future_dates.append(current_date)
            
            return future_dates
        except Exception as e:
            logger.error(f"❌ Failed to generate future dates: {e}")
            return [last_date + pd.DateOffset(days=i+1) for i in range(horizon)]
    
    def _update_temporal_features(self, row: pd.DataFrame, date_col: str) -> pd.DataFrame:
        """Update temporal features based on new date"""
        try:
            if date_col not in row.columns:
                return row
            
            date_value = pd.to_datetime(row[date_col].iloc[0])
            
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
            
            if 'month_sin' in row.columns:
                row.loc[row.index[0], 'month_sin'] = np.sin(2 * np.pi * date_value.month / 12)
            if 'month_cos' in row.columns:
                row.loc[row.index[0], 'month_cos'] = np.cos(2 * np.pi * date_value.month / 12)
            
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
    
    def _update_lag_features(self, row: pd.DataFrame, target_col: str, 
                            prediction_history: list, frequency: str,
                            entity_col: Optional[str] = None) -> pd.DataFrame:
        """Update lag features using prediction history"""
        try:
            if not prediction_history:
                return row
            
            if frequency == 'monthly':
                lag_periods = [1, 2, 3, 6, 12]
                prefix = 'monthly_sales_lag_'
            else:
                lag_periods = [1, 2, 3, 7, 14, 21, 30]
                prefix = 'sales_lag_' if 'sales_lag' in str(row.columns) else f'{target_col}_lag_'
            
            for lag in lag_periods:
                lag_col = f'{prefix}{lag}'
                if lag_col not in row.columns:
                    lag_col = f'{target_col}_lag_{lag}'
                
                if lag_col in row.columns:
                    if len(prediction_history) >= lag:
                        lag_value = prediction_history[-lag]
                        row.loc[row.index[0], lag_col] = lag_value
                    else:
                        row.loc[row.index[0], lag_col] = prediction_history[0] if prediction_history else 0.0
            
            return row
        except Exception as e:
            logger.error(f"❌ Failed to update lag features: {e}")
            return row
    
    def _update_rolling_features(self, row: pd.DataFrame, target_col: str,
                                prediction_history: list, frequency: str,
                                entity_col: Optional[str] = None) -> pd.DataFrame:
        """Update rolling statistics using prediction history"""
        try:
            if not prediction_history:
                return row
            
            history_series = pd.Series(prediction_history)
            
            if frequency == 'monthly':
                windows = [3, 6, 7, 12]
            else:
                windows = [3, 7, 14, 30, 60]
            
            for window in windows:
                roll_mean_col = f'roll_mean_{window}'
                roll_std_col = f'roll_std_{window}'
                
                if len(history_series) >= window:
                    window_data = history_series.tail(window)
                    if roll_mean_col in row.columns:
                        row.loc[row.index[0], roll_mean_col] = window_data.mean()
                    if roll_std_col in row.columns:
                        row.loc[row.index[0], roll_std_col] = window_data.std() if len(window_data) > 1 else 0.0
                else:
                    if len(history_series) > 0:
                        if roll_mean_col in row.columns:
                            row.loc[row.index[0], roll_mean_col] = history_series.mean()
                        if roll_std_col in row.columns:
                            row.loc[row.index[0], roll_std_col] = history_series.std() if len(history_series) > 1 else 0.0
            
            return row
        except Exception as e:
            logger.error(f"❌ Failed to update rolling features: {e}")
            return row
    
    def _update_derived_features(self, row: pd.DataFrame, target_col: str,
                                prediction_history: list,
                                entity_col: Optional[str] = None) -> pd.DataFrame:
        """Update derived features (trend, momentum, YoY growth, etc.)"""
        try:
            if not prediction_history or len(prediction_history) < 2:
                return row
            
            if 'monthly_trend_3m' in row.columns:
                if len(prediction_history) >= 3:
                    row.loc[row.index[0], 'monthly_trend_3m'] = prediction_history[-1] - prediction_history[-3]
                else:
                    row.loc[row.index[0], 'monthly_trend_3m'] = 0.0
            
            if 'sales_momentum' in row.columns:
                if len(prediction_history) >= 2:
                    row.loc[row.index[0], 'sales_momentum'] = prediction_history[-1] - prediction_history[-2]
                else:
                    row.loc[row.index[0], 'sales_momentum'] = 0.0
            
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
            
            if 'expanding_mean' in row.columns:
                history_series = pd.Series(prediction_history)
                row.loc[row.index[0], 'expanding_mean'] = history_series.mean()
            if 'expanding_std' in row.columns:
                history_series = pd.Series(prediction_history)
                row.loc[row.index[0], 'expanding_std'] = history_series.std() if len(history_series) > 1 else 0.0
            
            return row
        except Exception as e:
            logger.error(f"❌ Failed to update derived features: {e}")
            return row


    def _calculate_xgboost_confidence(self, predictions: np.ndarray) -> tuple:
        """Calculate confidence intervals for XGBoost predictions"""
        # XGBoost doesn't provide prediction intervals by default
        uncertainty = np.abs(predictions) * 0.1  # 10% uncertainty as heuristic
        confidence_lower = np.maximum(predictions - uncertainty, 0)
        confidence_upper = predictions + uncertainty
        return confidence_lower, confidence_upper

    def _get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Extract feature importance from XGBoost model"""
        try:
            # XGBoost models (sklearn wrapper or native) expose feature_importances_
            if hasattr(self.model, 'feature_importances_'):
                # if feature names exist, try to use them
                names = None
                if hasattr(self.model, 'feature_names_in_'):
                    names = self.model.feature_names_in_
                elif hasattr(self.model, 'get_booster'):
                    # Native XGBoost model
                    booster = self.model.get_booster()
                    if hasattr(booster, 'feature_names'):
                        names = booster.feature_names
                elif hasattr(self.model, 'get_feature_names'):
                    # Some XGBoost wrappers
                    names = self.model.get_feature_names()
                
                if names is not None:
                    importance = getattr(self.model, 'feature_importances_', None)
                    if importance is not None and len(names) == len(importance):
                        importance_dict = dict(zip(names, importance))
                        return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
                else:
                    # Fallback: use indices if no feature names available
                    importance = getattr(self.model, 'feature_importances_', None)
                    if importance is not None:
                        importance_dict = {f'feature_{i}': float(imp) for i, imp in enumerate(importance)}
                        return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
            # fallback: for sklearn pipeline with wrapped estimator - cannot reliably extract
        except Exception:
            logger.debug("Failed to extract feature importance", exc_info=True)
        return None

