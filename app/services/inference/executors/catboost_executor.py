# app/services/inference/executors/catboost_executor.py

"""
CatBoost Model Executor
CatBoost automatically handles categorical features, making preprocessing simpler than LightGBM
"""

import pandas as pd
import numpy as np
import joblib
import json
import logging
import glob
from pathlib import Path
from typing import Dict, Any, Optional, List

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    logging.warning("CatBoost not installed. Install with: pip install catboost")

from app.services.inference.base_model_executor import (
    BaseModelExecutor, ModelMetadata, ForecastResult,
    ModelType, register_executor
)

logger = logging.getLogger(__name__)


@register_executor(ModelType.CATBOOST)
class CatBoostExecutor(BaseModelExecutor):
    """
    CatBoost Model Executor
    CatBoost automatically handles categorical features during training and inference
    """

    def __init__(self, metadata: ModelMetadata):
        super().__init__(metadata)
        self.model_path: Optional[str] = None
        self.model_dir: Optional[Path] = None
        self.feature_schema: Optional[Dict[str, Any]] = None
        self._categorical_features: Optional[List[str]] = None
        # Store temporal context for postprocessing
        self._last_historical_date: Optional[pd.Timestamp] = None
        self._frequency: Optional[str] = None
        self._future_dates: Optional[List[pd.Timestamp]] = None

    def load_model(self, model_path: str) -> bool:
        """Load CatBoost model with support for .cbm and .pkl files"""
        try:
            if not CATBOOST_AVAILABLE:
                logger.error("❌ CatBoost is not installed. Install with: pip install catboost")
                self._is_loaded = False
                return False

            # Store model path and directory for later use
            self.model_path = model_path
            self.model_dir = Path(model_path).parent

            model_path_obj = Path(model_path)
            file_extension = model_path_obj.suffix.lower()

            # If a .json file is provided, look for the corresponding .cbm model file
            if file_extension == '.json':
                logger.warning(f"⚠️ JSON file provided instead of model file. Looking for .cbm file...")
                
                # Try to find corresponding .cbm file
                # Remove common suffixes like "_features", "_schema", "_feature_schema"
                base_name = model_path_obj.stem
                base_name = base_name.replace('_features', '').replace('_schema', '').replace('_feature_schema', '')
                
                # Look for .cbm files with similar names
                possible_cbm_files = [
                    self.model_dir / f"{base_name}.cbm",
                    self.model_dir / f"{model_path_obj.stem}.cbm",
                    self.model_dir / f"{base_name.replace('_predictor', '')}.cbm",
                ]
                
                # Also search for any .cbm file in the directory
                cbm_files = list(self.model_dir.glob("*.cbm"))
                
                if cbm_files:
                    # Use the first .cbm file found
                    actual_model_path = str(cbm_files[0])
                    logger.info(f"✅ Found CatBoost model file: {actual_model_path}")
                    model_path_obj = Path(actual_model_path)
                    model_path = actual_model_path
                    file_extension = '.cbm'
                elif any(f.exists() for f in possible_cbm_files):
                    # Use the first matching file
                    for f in possible_cbm_files:
                        if f.exists():
                            actual_model_path = str(f)
                            logger.info(f"✅ Found CatBoost model file: {actual_model_path}")
                            model_path_obj = Path(actual_model_path)
                            model_path = actual_model_path
                            file_extension = '.cbm'
                            break
                else:
                    logger.error(f"❌ Could not find .cbm model file in {self.model_dir}")
                    logger.error(f"   Searched for files matching: {[str(f) for f in possible_cbm_files]}")
                    logger.error(f"   Available files: {[f.name for f in self.model_dir.iterdir()]}")
                    self._is_loaded = False
                    return False

            # Try loading based on file extension
            if file_extension == '.cbm':
                # Native CatBoost model format
                self.model = cb.CatBoostRegressor()
                self.model.load_model(model_path)
                logger.info(f"✅ Model loaded as native CatBoost .cbm format")
            elif file_extension in ['.pkl', '.pickle']:
                # Scikit-learn wrapper saved with joblib
                try:
                    self.model = joblib.load(model_path)
                    logger.info(f"✅ Model loaded with joblib (scikit-learn wrapper)")
                except Exception as e:
                    # Fallback: try loading as native CatBoost model
                    logger.warning(f"⚠️ joblib.load failed: {e}, trying CatBoost native load")
                    self.model = cb.CatBoostRegressor()
                    self.model.load_model(model_path)
                    logger.info(f"✅ Model loaded as native CatBoost (fallback)")
            else:
                # Try both methods
                try:
                    self.model = joblib.load(model_path)
                    logger.info(f"✅ Model loaded with joblib")
                except Exception:
                    self.model = cb.CatBoostRegressor()
                    self.model.load_model(model_path)
                    logger.info(f"✅ Model loaded as native CatBoost")

            # Load feature schema if available
            # If original path was a JSON file, use it as the feature schema
            original_path_obj = Path(self.model_path)
            if original_path_obj.suffix.lower() == '.json' and original_path_obj.exists():
                try:
                    with open(self.model_path, 'r') as f:
                        self.feature_schema = json.load(f)
                    logger.info(f"✅ Loaded feature schema from original JSON file: {self.model_path}")
                except Exception as e:
                    logger.warning(f"⚠️ Could not load feature schema from {self.model_path}: {e}")
                    self.feature_schema = None
            
            # Also try loading from standard schema file patterns if not already loaded
            if not self.feature_schema:
                schema_path = self.model_dir / f"{model_path_obj.stem}_feature_schema.json"
                if schema_path.exists():
                    with open(schema_path, 'r') as f:
                        self.feature_schema = json.load(f)
                    logger.info(f"✅ Loaded feature schema from {schema_path}")
                else:
                    # Try alternative schema file patterns
                    schema_patterns = [
                        '*feature_schema*.json',
                        '*schema*.json',
                        '*features*.json'
                    ]
                    
                    for pattern in schema_patterns:
                        matches = glob.glob(str(self.model_dir / pattern))
                        if matches:
                            with open(matches[0], 'r') as f:
                                self.feature_schema = json.load(f)
                            logger.info(f"✅ Loaded feature schema from {matches[0]}")
                            break
                    
                    if not self.feature_schema:
                        logger.warning(f"⚠️ No feature schema found in {self.model_dir}")
                        self.feature_schema = None

            # ✅ CRITICAL: Set _is_loaded flag to True when model is successfully loaded
            self._is_loaded = True

            logger.info(f"✅ CatBoost model loaded: {model_path}")
            logger.info(f"   Model directory: {self.model_dir}")
            logger.info(f"   Model loaded flag: {self._is_loaded}")

            return True
        except Exception as e:
            # ✅ CRITICAL: Set _is_loaded flag to False when loading fails
            self._is_loaded = False
            logger.error(f"❌ Failed to load CatBoost model: {e}")
            logger.error(f"   Model loaded flag: {self._is_loaded}")
            import traceback
            logger.debug(traceback.format_exc())
            return False

    def _get_categorical_features(self) -> List[str]:
        """
        Extract categorical features from model's feature schema file.
        CatBoost handles categoricals automatically, but we track them for logging.
        """
        # Return cached value if available
        if self._categorical_features is not None:
            return self._categorical_features

        # Try to load from feature schema file
        if self.feature_schema:
            try:
                categorical_features = self.feature_schema.get('categorical_features', [])
                if categorical_features:
                    self._categorical_features = categorical_features
                    logger.info(f"✅ Found {len(categorical_features)} categorical features in schema")
                    return categorical_features
            except Exception as e:
                logger.warning(f"⚠️ Error extracting categorical features from schema: {e}")

        # Try to get from model if it's a scikit-learn wrapper
        if hasattr(self.model, 'cat_features_'):
            self._categorical_features = list(self.model.cat_features_)
            logger.info(f"✅ Found {len(self._categorical_features)} categorical features from model")
            return self._categorical_features

        # Fallback: empty list (CatBoost will auto-detect if needed)
        self._categorical_features = []
        logger.debug("⚠️ No categorical features found, CatBoost will auto-detect if needed")
        return []

    def _get_expected_features(self) -> List[str]:
        """
        Get expected features from model or schema.
        """
        try:
            # Try to get from feature schema first
            if self.feature_schema:
                expected_features = self.feature_schema.get('feature_names', [])
                if expected_features:
                    return expected_features

            # Try to get from model
            if hasattr(self.model, 'feature_names_'):
                # Scikit-learn wrapper
                return list(self.model.feature_names_)
            elif hasattr(self.model, 'feature_names'):
                # Native CatBoost model
                return list(self.model.feature_names)
            elif hasattr(self.model, 'get_feature_names'):
                # Alternative method
                return list(self.model.get_feature_names())

            # Fallback: empty list (will be handled in preprocessing)
            logger.warning("⚠️ Could not determine expected features from model or schema")
            return []

        except Exception as e:
            logger.error(f"❌ Error getting expected features: {e}")
            return []

    def validate_input(self, data: pd.DataFrame) -> bool:
        """Validate input data has required features"""
        try:
            logger.info(f"🔎 Validating input for model '{self.metadata.model_name}': shape={data.shape}")

            if self.feature_schema:
                expected_features = self.feature_schema.get('feature_names', [])
                missing_features = [f for f in expected_features if f not in data.columns]

                if missing_features:
                    logger.warning(f"⚠️ Missing features for {self.metadata.model_name}: {missing_features}")
                    # This is OK - we'll handle missing features in preprocessing

            logger.info(f"✅ CatBoost input validated: {data.shape}")
            return True

        except Exception as e:
            logger.error(f"❌ Input validation failed: {e}")
            return False

    def map_features_to_training_schema(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Map inference features to training schema.
        Fixes FEATURE SCHEMA MISMATCH between training and inference.
        """
        mapped = data.copy()

        logger.info("🔀 Mapping features to training schema...")

        # Map target column
        if 'sales' in mapped.columns and 'monthly_sales' not in mapped.columns:
            mapped['monthly_sales'] = mapped['sales']
            logger.debug("   ✅ Mapped 'sales' -> 'monthly_sales'")

        # Create missing training features
        if 'avg_monthly_price' not in mapped.columns:
            if 'avg_price' in mapped.columns:
                mapped['avg_monthly_price'] = mapped['avg_price']
                logger.debug("   ✅ Created 'avg_monthly_price' from 'avg_price'")
            else:
                mapped['avg_monthly_price'] = 100.0
                logger.debug("   ✅ Created 'avg_monthly_price' = 100.0 (default)")

        if 'unique_items' not in mapped.columns:
            if 'item_count' in mapped.columns:
                mapped['unique_items'] = mapped['item_count']
                logger.debug("   ✅ Created 'unique_items' from 'item_count'")
            else:
                mapped['unique_items'] = 50.0
                logger.debug("   ✅ Created 'unique_items' = 50.0 (default)")

        if 'unique_categories' not in mapped.columns:
            if 'category_count' in mapped.columns:
                mapped['unique_categories'] = mapped['category_count']
                logger.debug("   ✅ Created 'unique_categories' from 'category_count'")
            else:
                mapped['unique_categories'] = 5.0
                logger.debug("   ✅ Created 'unique_categories' = 5.0 (default)")

        if 'seasonal_index' not in mapped.columns:
            mapped['seasonal_index'] = 1.0
            logger.debug("   ✅ Created 'seasonal_index' = 1.0")

        if 'shop_avg_price' not in mapped.columns:
            if 'avg_monthly_price' in mapped.columns:
                mapped['shop_avg_price'] = mapped['avg_monthly_price']
                logger.debug("   ✅ Created 'shop_avg_price' from 'avg_monthly_price'")
            else:
                mapped['shop_avg_price'] = 100.0
                logger.debug("   ✅ Created 'shop_avg_price' = 100.0 (default)")

        if 'price_to_avg_ratio' not in mapped.columns:
            mapped['price_to_avg_ratio'] = 1.0
            logger.debug("   ✅ Created 'price_to_avg_ratio' = 1.0")

        if 'sales_per_active_day' not in mapped.columns:
            if 'sales' in mapped.columns:
                mapped['sales_per_active_day'] = mapped['sales'] / 30
                logger.debug("   ✅ Created 'sales_per_active_day' = sales / 30")
            else:
                mapped['sales_per_active_day'] = 0.0
                logger.debug("   ✅ Created 'sales_per_active_day' = 0.0 (no sales column)")

        logger.info(f"   ✅ Feature mapping complete: {len(mapped.columns)} features")

        return mapped

    def preprocess(self, data: pd.DataFrame, horizon: int = None) -> pd.DataFrame:
        """
        Preprocess with proper feature alignment.
        CatBoost automatically handles categorical features, so we don't need explicit conversion.
        """
        try:
            logger.info("🔧 CatBoost preprocessing start")

            # ✅ STEP 1: Map features to training schema FIRST
            processed = self.map_features_to_training_schema(data)

            # Get expected features from model
            expected_features = self._get_expected_features()

            if expected_features:
                logger.info(f"   Expected {len(expected_features)} features from model/schema")

                # ✅ CRITICAL FIX: Calculate missing features from actual data
                current_features = processed.columns.tolist()
                missing_features = [f for f in expected_features if f not in current_features]

                if missing_features:
                    logger.info(f"   🔧 Calculating {len(missing_features)} missing features from actual data...")
                    
                    # Get target column for calculations
                    target_col_for_calc = None
                    for col in ['sales', 'demand', 'revenue', 'value', 'y', 'target']:
                        if col in processed.columns:
                            target_col_for_calc = col
                            break
                    
                    for feature in missing_features:
                        # Calculate from actual data instead of zeros
                        if feature == 'shop_id' and ('store' in processed.columns or 'shop_id' in processed.columns):
                            if 'store' in processed.columns:
                                processed[feature] = processed['store']
                            else:
                                processed[feature] = processed['shop_id']
                            logger.info(f"   ✅ Created '{feature}' from actual 'store' column (range: {processed[feature].min():.0f} to {processed[feature].max():.0f})")
                            
                        elif feature == 'shop_avg_sales' and target_col_for_calc:
                            if 'store' in processed.columns:
                                processed[feature] = processed.groupby('store')[target_col_for_calc].transform('mean')
                            else:
                                mean_sales = processed[target_col_for_calc].mean()
                                processed[feature] = mean_sales
                            logger.info(f"   ✅ Created '{feature}' from actual {target_col_for_calc} (range: {processed[feature].min():.2f} to {processed[feature].max():.2f})")
                            
                        elif feature == 'unique_items' and ('item' in processed.columns or 'item_id' in processed.columns):
                            item_col = 'item' if 'item' in processed.columns else 'item_id'
                            if 'date' in processed.columns:
                                processed[feature] = processed.groupby('date')[item_col].transform('nunique')
                            else:
                                unique_count = processed[item_col].nunique()
                                processed[feature] = unique_count
                            logger.info(f"   ✅ Created '{feature}' from counting unique items (range: {processed[feature].min():.0f} to {processed[feature].max():.0f})")
                            
                        else:
                            # Last resort: use 0.0 for truly unknown features
                            processed[feature] = 0.0
                            logger.debug(f"   ➕ Created missing feature: {feature} = 0.0 (no calculation possible)")

                # ✅ CRITICAL: Reorder columns to match training schema EXACTLY
                # Keep extra features at the end
                final_columns = expected_features + [f for f in processed.columns if f not in expected_features]
                processed = processed[final_columns]
            else:
                logger.warning("⚠️ No expected features found, using all available features")

            # ✅ CatBoost automatically handles categorical features
            # We don't need to convert them explicitly like LightGBM
            # But we can log which features are categorical for debugging
            categorical_features = self._get_categorical_features()
            if categorical_features:
                logger.info(f"   ✅ CatBoost will auto-handle {len(categorical_features)} categorical features: {categorical_features[:5]}...")

            logger.info(f"   Processed shape: {processed.shape}")
            if expected_features:
                logger.info(f"   Features aligned: {len([f for f in expected_features if f in processed.columns])}/{len(expected_features)} expected features present")

            return processed

        except Exception as e:
            logger.error(f"❌ Preprocessing failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise

    def predict(self, preprocessed_data: pd.DataFrame, horizon: int) -> np.ndarray:
        """
        MULTI-STEP FORECASTING: Generate recursive predictions for future periods
        Uses last known period as starting point and recursively predicts horizon steps ahead
        CatBoost automatically handles categorical features during prediction.
        """
        try:
            logger.info(f"🔮 CatBoost predicting {horizon} periods for model {self.metadata.model_name}")
            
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
                logger.error("   ❌ No data available for forecasting")
                raise ValueError("No data available for forecasting")
            
            # ✅ STEP 2: Prepare feature schema - Calculate missing features from actual data
            expected_features = self._get_expected_features()
            
            if expected_features:
                missing_features = [f for f in expected_features if f not in starting_row.columns]
                if missing_features:
                    logger.info(f"   🔧 Calculating {len(missing_features)} missing features from actual data...")
                    
                    # Get target column for calculations
                    target_col_for_calc = None
                    for col in ['sales', 'demand', 'revenue', 'value', 'y', 'target']:
                        if col in starting_row.columns or col in preprocessed_data.columns:
                            target_col_for_calc = col
                            break
                    
                    for feature in missing_features:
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
                
                starting_row = starting_row[expected_features].copy(deep=True)
            else:
                logger.warning("⚠️ No expected features found, using all available features")
            
            # ✅ STEP 3: Generate future dates and store temporal context
            if not date_col:
                logger.warning("   ⚠️ No date column found, using simple sequential forecasting")
                future_dates = None
                self._last_historical_date = None
                self._frequency = frequency
                self._future_dates = None
            else:
                last_date = pd.to_datetime(starting_row[date_col].iloc[0])
                future_dates = self._generate_future_dates(last_date, horizon, frequency)
                logger.info(f"   📅 Generated {len(future_dates)} future dates: {future_dates[0]} to {future_dates[-1]}")
                
                # ✅ Store temporal context for postprocessing
                self._last_historical_date = last_date
                self._frequency = frequency
                self._future_dates = future_dates
            
            # ✅ STEP 4: Initialize forecasting state
            historical_values = []
            if target_col and target_col in preprocessed_data.columns:
                max_lag_needed = 12 if frequency == 'monthly' else 30
                historical_values = preprocessed_data[target_col].tail(max_lag_needed).tolist()
                logger.info(f"   📊 Loaded {len(historical_values)} historical values for lag features")
            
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
                feature_importance = self._get_feature_importance()
                if feature_importance:
                    top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
                    logger.info(f"   🎯 Top 10 Feature Importance:")
                    for feature, importance in top_features:
                        logger.info(f"      {feature}: {importance:.4f}")
            except Exception as e:
                logger.debug(f"   ⚠️ Could not retrieve feature importance: {e}")
            
            # ✅ DEBUG: Log starting point features (most recent data point)
            logger.info(f"   📋 Starting point feature values (most recent data point):")
            starting_features = starting_row.iloc[0].to_dict()
            
            # Group features for better readability
            categorical_features_list = self._get_categorical_features() or []
            temporal_features = {k: v for k, v in starting_features.items() 
                               if any(t in k.lower() for t in ['year', 'month', 'day', 'quarter', 'week', 'date'])}
            lag_features = {k: v for k, v in starting_features.items() 
                           if 'lag' in k.lower()}
            rolling_features = {k: v for k, v in starting_features.items() 
                              if 'roll' in k.lower() or 'mean' in k.lower() or 'std' in k.lower() or 'median' in k.lower()}
            categorical_features = {k: v for k, v in starting_features.items() 
                                  if k in categorical_features_list}
            other_features = {k: v for k, v in starting_features.items() 
                             if k not in temporal_features and k not in lag_features 
                             and k not in rolling_features and k not in categorical_features}
            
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
            
            if categorical_features:
                logger.info(f"      🏷️  Categorical features ({len(categorical_features)}):")
                for key, value in sorted(categorical_features.items()):
                    logger.info(f"         {key}: {value}")
            
            if other_features:
                logger.info(f"      📊 Other features ({len(other_features)}):")
                for key, value in sorted(other_features.items())[:15]:
                    logger.info(f"         {key}: {value:.2f}" if isinstance(value, (int, float)) else f"         {key}: {value}")
            
            for step in range(horizon):
                logger.debug(f"   Step {step + 1}/{horizon}: Predicting...")
                
                # Prepare row for prediction
                if expected_features:
                    prediction_row = current_row[expected_features].copy(deep=True)
                else:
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
                    if isinstance(pred, np.ndarray):
                        pred_value = float(pred.flatten()[0])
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
                    
                    if expected_features:
                        missing = [f for f in expected_features if f not in current_row.columns]
                        for feature in missing:
                            current_row[feature] = 0.0
                        current_row = current_row[expected_features].copy(deep=True)
            
            predictions_array = np.array(predictions)
            logger.info(f"✅ CatBoost recursive forecasting complete: {len(predictions_array)} predictions")
            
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
            logger.error(f"❌ CatBoost prediction failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise

    def postprocess(self, predictions: np.ndarray, horizon: int) -> Dict[str, Any]:
        """Format predictions with temporal context and validation"""
        try:
            predictions_array = np.array(predictions).flatten()
            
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
            
            predictions_list = predictions_array.tolist()
            
            # Calculate confidence intervals (CatBoost doesn't provide them by default)
            confidence_lower, confidence_upper = self._calculate_catboost_confidence(predictions_array)
            
            # Convert confidence intervals to list of tuples
            confidence_intervals = [
                (float(lower), float(upper)) 
                for lower, upper in zip(confidence_lower, confidence_upper)
            ]
            
            return {
                'predictions': predictions_list,
                'horizon': horizon,
                'model_type': 'catboost',
                'confidence_intervals': confidence_intervals,
                # ✅ Temporal context
                'metadata': {
                    'forecast_start_date': forecast_start_date,
                    'forecast_end_date': forecast_end_date,
                    'forecast_dates': forecast_dates,
                    'last_historical_date': self._last_historical_date.isoformat() if self._last_historical_date else None,
                    'frequency': self._frequency,
                    'prediction_count': len(predictions_list),
                    'is_future_periods': True
                }
            }
        except Exception as e:
            logger.error(f"❌ Postprocessing failed: {e}")
            raise
    
    def _calculate_catboost_confidence(self, predictions: np.ndarray) -> tuple:
        """Calculate confidence intervals for CatBoost predictions"""
        # CatBoost doesn't provide prediction intervals by default
        # Use a percentage-based uncertainty similar to XGBoost/LightGBM
        uncertainty = np.abs(predictions) * 0.15  # 15% uncertainty as heuristic
        confidence_lower = np.maximum(predictions - uncertainty, 0)
        confidence_upper = predictions + uncertainty
        return confidence_lower, confidence_upper
    
    def _generate_future_dates(self, last_date: pd.Timestamp, horizon: int, frequency: str) -> List[pd.Timestamp]:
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
            future_dates = [last_date + pd.DateOffset(days=i+1) for i in range(horizon)]
            return future_dates
    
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
                            prediction_history: List[float], frequency: str,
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
                                prediction_history: List[float], frequency: str,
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
                                prediction_history: List[float],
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

