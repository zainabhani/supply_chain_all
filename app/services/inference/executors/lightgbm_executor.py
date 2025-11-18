# app/services/inference/executors/lightgbm_executor.py

"""
FIXED LightGBM Executor - Resolves feature count mismatch issue
Problem: Only categorical features were being passed to model (6 features instead of 32)
Solution: Properly align ALL features with training schema before prediction
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import json
import logging
import glob
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

from app.services.inference.base_model_executor import (
    BaseModelExecutor, ModelMetadata, ForecastResult,
    ModelType, register_executor
)

logger = logging.getLogger(__name__)


@register_executor(ModelType.LIGHTGBM)
class LightGBMExecutor(BaseModelExecutor):
    """
    LightGBM Model Executor with FIXED feature alignment
    """

    def __init__(self, metadata: ModelMetadata):
        super().__init__(metadata)
        # Store temporal context for postprocessing
        self._last_historical_date: Optional[pd.Timestamp] = None
        self._frequency: Optional[str] = None
        self._future_dates: Optional[List[pd.Timestamp]] = None

    def load_model(self, model_path: str) -> bool:
        """Load LightGBM model with feature schema"""
        try:
            # Store model path and directory for later use
            self.model_path = model_path
            self.model_dir = Path(model_path).parent
            self._categorical_features = None  # Cache categorical features
            
            # Try loading with joblib first (scikit-learn wrapper), then native LightGBM
            try:
                self.model = joblib.load(model_path)
                logger.info(f"✅ Model loaded with joblib (scikit-learn wrapper)")
            except Exception:
                # Fallback: try native LightGBM Booster format
                self.model = lgb.Booster(model_file=model_path)
                logger.info(f"✅ Model loaded with native LightGBM Booster")
            
            # Load feature schema if available
            schema_path = self.model_dir / f"{Path(model_path).stem}_feature_schema.json"
            if schema_path.exists():
                with open(schema_path, 'r') as f:
                    self.feature_schema = json.load(f)
                logger.info(f"✅ Loaded feature schema from {schema_path}")
            else:
                self.feature_schema = None
                logger.warning(f"⚠️ No feature schema found at {schema_path}")
            
            # ✅ CRITICAL: Set _is_loaded flag to True when model is successfully loaded
            self._is_loaded = True
            
            logger.info(f"✅ LightGBM model loaded: {model_path}")
            logger.info(f"   Model directory: {self.model_dir}")
            logger.info(f"   Model loaded flag: {self._is_loaded}")
            
            return True
        except Exception as e:
            # ✅ CRITICAL: Set _is_loaded flag to False when loading fails
            self._is_loaded = False
            logger.error(f"❌ Failed to load LightGBM model: {e}")
            logger.error(f"   Model loaded flag: {self._is_loaded}")
            import traceback
            logger.debug(traceback.format_exc())
            return False

    def _get_categorical_features(self) -> List[str]:
        """
        Extract categorical features from model's feature schema file.
        Falls back to hardcoded list if schema file is not available.
        """
        # Return cached value if available
        if self._categorical_features is not None:
            return self._categorical_features
        
        # Try to load from feature schema file
        if self.model_dir:
            try:
                # Look for feature schema file (common naming patterns)
                schema_patterns = [
                    '*feature_schema*.json',
                    '*schema*.json',
                    '*features*.json'
                ]
                
                schema_file = None
                for pattern in schema_patterns:
                    matches = glob.glob(str(self.model_dir / pattern))
                    if matches:
                        schema_file = matches[0]
                        break
                
                if schema_file:
                    logger.info(f"   📄 Loading categorical features from: {Path(schema_file).name}")
                    with open(schema_file, 'r') as f:
                        schema = json.load(f)
                    
                    # Extract categorical features from schema
                    categorical_features = schema.get('categorical_features', [])
                    if categorical_features:
                        self._categorical_features = categorical_features
                        logger.info(f"   ✅ Loaded {len(categorical_features)} categorical features from schema")
                        logger.debug(f"   Features: {categorical_features}")
                        return categorical_features
                    else:
                        logger.warning(f"   ⚠️ Schema file found but no 'categorical_features' field")
            except Exception as e:
                logger.warning(f"   ⚠️ Could not load feature schema: {e}")
        
        # Fallback to hardcoded list
        logger.info("   📋 Using fallback categorical features list")
        fallback_features = [
            'shop_id', 'store_id', 'location_id',  # Entity identifiers
            'day_of_week', 'month', 'year', 'quarter',  # Temporal categorical
            'is_weekend', 'is_month_start', 'is_month_end', 
            'is_holiday_season', 'is_summer', 'is_new_year', 
            'is_summer_holiday', 'is_quarter_end', 'is_q4',
            'is_year_end', 'is_year_start'  # Seasonal indicators
        ]
        self._categorical_features = fallback_features
        return fallback_features

    def validate_input(self, data: pd.DataFrame) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Validate input data has required features
        
        Returns:
            Tuple of (is_valid, validation_details)
            If invalid, validation_details contains recommendations
        """
        try:
            logger.info(f"🔎 Validating input for model '{self.metadata.model_name}': shape={data.shape}")
            
            # Perform comprehensive validation
            validation_result = self._validate_dataset_requirements(data)
            
            if not validation_result["valid"]:
                logger.warning(f"⚠️ Dataset validation failed for {self.metadata.model_name}")
                logger.warning(f"   Issues: {validation_result['issues']}")
                logger.warning(f"   Missing features: {len(validation_result['missing_features'])}")
                
                # Return validation details for user feedback
                return False, validation_result
            
            if self.feature_schema:
                expected_features = self.feature_schema.get('feature_names', [])
                missing_features = [f for f in expected_features if f not in data.columns]

                if missing_features:
                    logger.warning(f"⚠️ Missing features for {self.metadata.model_name}: {missing_features}")
                    # This is OK - we'll handle missing features in preprocessing
                    # But still mark as valid since we can create them

            logger.info(f"✅ LightGBM input validated: {data.shape}")
            return True, None

        except Exception as e:
            logger.error(f"❌ Input validation failed: {e}")
            return False, {
                "valid": False,
                "issues": [f"Validation error: {str(e)}"],
                "recommendations": ["Check data format and try again"],
                "required_format": None,
                "missing_features": []
            }
    
    def _detect_target_column(self, data: pd.DataFrame) -> Optional[str]:
        """Detect target column from common names"""
        target_candidates = ['sales', 'demand', 'revenue', 'totalrevenue', 'value', 'y', 'target', 'quantity', 'count']
        for col in data.columns:
            if col.lower() in target_candidates:
                if pd.api.types.is_numeric_dtype(data[col]):
                    return col
        return None
    
    def _validate_dataset_requirements(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate dataset against model requirements and provide recommendations
        
        Returns:
            Dict with validation results and recommendations
        """
        issues = []
        recommendations = []
        critical_missing = []
        
        # Get expected features from model schema
        if not self.feature_schema:
            return {
                "valid": True,
                "issues": [],
                "recommendations": [],
                "required_format": None,
                "missing_features": []
            }
        
        expected_features = self.feature_schema.get('feature_names', [])
        current_features = set(data.columns)
        missing_features = [f for f in expected_features if f not in current_features]
        
        # Detect target column
        target_col = self._detect_target_column(data)
        
        # Detect date column
        date_col = None
        for col in ['date', 'ds', 'timestamp', 'time', 'datetime']:
            if col in data.columns:
                date_col = col
                break
        
        # ✅ FIX: Only check for truly required INPUT columns, not derived features
        # Derived features (shop_avg_sales, sales_trend_7d, etc.) are created during preprocessing
        # Entity identifier can be mapped (store -> shop_id)
        entity_col = None
        for col in ['shop_id', 'store', 'store_id', 'store_nbr', 'shop']:
            if col in data.columns:
                entity_col = col
                break
        
        # Only truly critical missing features that can't be derived
        truly_critical = []
        if not target_col:
            truly_critical.append("target column (sales/demand/revenue)")
            issues.append("No target column detected (expected: sales, demand, revenue, or similar)")
            recommendations.append("Add a target column with sales/demand/revenue values")
        
        if not date_col:
            truly_critical.append("date column")
            issues.append("No date column detected (expected: date, ds, timestamp)")
            recommendations.append("Add a date column with time series dates")
        
        if not entity_col:
            truly_critical.append("entity identifier (shop_id/store/store_nbr)")
            issues.append("No entity identifier detected (expected: shop_id, store, store_nbr, or similar)")
            recommendations.append("Add an entity identifier column (shop_id, store, store_nbr)")
        
        if truly_critical:
            critical_missing = truly_critical
            issues.insert(0, f"Missing critical input columns: {', '.join(truly_critical)}")
        
        # Filter out derived features from missing features list for recommendations
        # These will be created during preprocessing
        derived_features = [
            'shop_avg_sales', 'shop_std_sales', 'shop_max_sales', 'shop_min_sales',
            'shop_avg_price', 'shop_avg_items',
            'sales_trend_7d', 'sales_momentum',
            'unique_items', 'unique_categories',  # Can be calculated from item column
            'avg_price', 'price_to_avg_ratio',  # Can be calculated or defaulted
            'transaction_count', 'items_per_transaction',  # Can be calculated
            'day_of_month',  # Can be derived from date
            'is_new_year', 'is_summer', 'is_holiday_season'  # Can be derived from date
        ]
        
        # Separate missing features into: truly missing vs can be derived
        truly_missing = [f for f in missing_features if f not in derived_features]
        can_be_derived = [f for f in missing_features if f in derived_features]
        
        if can_be_derived:
            logger.info(f"   ℹ️ {len(can_be_derived)} missing features will be created during preprocessing: {can_be_derived[:5]}...")
        
        # Generate required format recommendations
        required_format = {
            "required_columns": {
                "date": "Date/time column (e.g., 'date', 'ds', 'timestamp')",
                "target": "Target variable (e.g., 'sales', 'demand', 'revenue')",
                "entity": "Entity identifier (e.g., 'shop_id', 'store', 'store_nbr')"
            },
            "recommended_columns": {
                "item": "Item/product identifier (e.g., 'item', 'item_id', 'product_id')",
                "category": "Category identifier (e.g., 'category', 'family', 'type')",
                "price": "Price information (e.g., 'price', 'avg_price', 'unit_price')"
            },
            "example_format": {
                "date": "2023-01-01",
                "store_nbr": 1,
                "sales": 1000.50,
                "item": "item_123",
                "family": "GROCERIES"
            }
        }
        
        # Generate specific recommendations based on truly missing features (not derived)
        if truly_missing:
            recommendations.append(f"Model expects {len(expected_features)} features total")
            recommendations.append(f"Missing input features that need to be provided: {', '.join(truly_missing[:10])}{'...' if len(truly_missing) > 10 else ''}")
            
            # Specific recommendations for common missing features
            if 'shop_id' in truly_missing and not entity_col:
                recommendations.append("Add 'shop_id' or 'store' column to identify entities (will be mapped automatically)")
            if any('price' in f for f in truly_missing):
                recommendations.append("Optional: Add price information ('price', 'avg_price', 'unit_price') for better predictions")
            if 'unique_items' in truly_missing and 'item' not in data.columns:
                recommendations.append("Optional: Add item identifier ('item', 'item_id', 'product_id') for better predictions")
        
        if can_be_derived:
            recommendations.append(f"Note: {len(can_be_derived)} features will be automatically created during preprocessing")
        
        # ✅ FIX: Validation passes if we have the core inputs (date, target, entity)
        # Derived features will be created during preprocessing
        is_valid = (target_col is not None and date_col is not None and entity_col is not None)
        
        return {
            "valid": is_valid,
            "issues": issues,
            "recommendations": recommendations,
            "required_format": required_format,
            "missing_features": truly_missing,  # Only show truly missing, not derived
            "derived_features": can_be_derived,  # Features that will be created
            "detected_target": target_col,
            "detected_date": date_col,
            "detected_entity": entity_col,
            "current_columns": list(data.columns),
            "expected_features": expected_features[:20]  # Show first 20
        }
    
    def map_features_to_training_schema(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Map inference features to training schema.
        Fixes FEATURE SCHEMA MISMATCH between training and inference.
        """
        mapped = data.copy()
        
        logger.info("🔀 Mapping features to training schema...")
        
        # ✅ FIX: Detect target column first
        target_col = self._detect_target_column(mapped)
        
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
                logger.info("   ✅ Created 'unique_items' from 'item_count' using actual data")
            elif 'item' in mapped.columns or 'item_id' in mapped.columns or 'product_id' in mapped.columns:
                # ✅ CRITICAL: Calculate from actual item column in the data
                item_col = 'item' if 'item' in mapped.columns else ('item_id' if 'item_id' in mapped.columns else 'product_id')
                # Count unique items in the dataset (per period if grouped)
                if 'date' in mapped.columns or 'ds' in mapped.columns:
                    date_col = 'date' if 'date' in mapped.columns else 'ds'
                    unique_counts = mapped.groupby(date_col)[item_col].transform('nunique')
                    mapped['unique_items'] = unique_counts
                    logger.info(f"   ✅ Created 'unique_items' from counting unique '{item_col}' per date using actual data (range: {mapped['unique_items'].min():.0f} to {mapped['unique_items'].max():.0f})")
                else:
                    # Single value: count unique in entire dataset
                    unique_count = mapped[item_col].nunique()
                    mapped['unique_items'] = unique_count
                    logger.info(f"   ✅ Created 'unique_items' = {unique_count} from counting unique '{item_col}' in dataset")
            else:
                # Calculate from target values as estimate
                if target_col and target_col in mapped.columns:
                    # Estimate based on target values (higher sales typically = more items)
                    target_mean = mapped[target_col].mean() if len(mapped) > 0 else 1
                    mapped['unique_items'] = (mapped[target_col] / max(target_mean / 50, 1)).clip(lower=1, upper=1000)
                    logger.info(f"   ✅ Created 'unique_items' dynamically estimated from {target_col} (range: {mapped['unique_items'].min():.0f} to {mapped['unique_items'].max():.0f})")
                else:
                    mapped['unique_items'] = 50.0
                    logger.warning("   ⚠️ Created 'unique_items' = 50.0 (default - no item data available)")
        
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
            # Calculate from sales if available, otherwise use default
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
        FIXED: Preprocess with proper feature alignment - NO FEATURE DROPPING!
        """
        try:
            logger.info("🔧 LightGBM preprocessing start")
            
            # ✅ STEP 0: Validate dataset requirements before processing
            validation_result = self._validate_dataset_requirements(data)
            if not validation_result["valid"]:
                # Format error message with recommendations
                error_msg = f"Dataset does not meet requirements for {self.metadata.model_name}\n\n"
                
                if validation_result.get("issues"):
                    error_msg += "Issues:\n"
                    for issue in validation_result["issues"]:
                        error_msg += f"  - {issue}\n"
                    error_msg += "\n"
                
                if validation_result.get("recommendations"):
                    error_msg += "Recommendations:\n"
                    for rec in validation_result["recommendations"]:
                        error_msg += f"  - {rec}\n"
                    error_msg += "\n"
                
                if validation_result.get("required_format"):
                    fmt = validation_result["required_format"]
                    error_msg += "Required Format:\n"
                    if fmt.get("required_columns"):
                        error_msg += "  Required Columns:\n"
                        for key, desc in fmt["required_columns"].items():
                            error_msg += f"    - {key}: {desc}\n"
                    if fmt.get("recommended_columns"):
                        error_msg += "  Recommended Columns:\n"
                        for key, desc in fmt["recommended_columns"].items():
                            error_msg += f"    - {key}: {desc}\n"
                    if fmt.get("example_format"):
                        import json
                        error_msg += "  Example Format:\n"
                        error_msg += f"    {json.dumps(fmt['example_format'], indent=6)}\n"
                
                # Attach validation details to exception
                error = ValueError(error_msg.strip())
                error.validation_details = validation_result
                raise error
            
            # ✅ STEP 1: Map features to training schema FIRST
            processed = self.map_features_to_training_schema(data)
            
            # Get expected features from model
            if self.feature_schema:
                expected_features = self.feature_schema.get('feature_names', [])
                logger.info(f"   Expected {len(expected_features)} features from schema")
            else:
                # Fallback: get from model directly
                expected_features = self.model.feature_name()
                logger.info(f"   Expected {len(expected_features)} features from model")
            
            # ✅ CRITICAL FIX: Calculate missing features from actual data
            current_features = processed.columns.tolist()
            missing_features = [f for f in expected_features if f not in current_features]
            
            if missing_features:
                logger.info(f"   🔧 Calculating {len(missing_features)} missing features from actual data...")
                
                # Get target column for calculations
                target_col = None
                for col in ['sales', 'demand', 'revenue', 'value', 'y', 'target']:
                    if col in processed.columns:
                        target_col = col
                        break
                
                for feature in missing_features:
                    # Calculate from actual data instead of zeros
                    if feature == 'shop_id' and ('store' in processed.columns or 'shop_id' in processed.columns):
                        if 'store' in processed.columns:
                            # Map store to shop_id (use store value directly)
                            processed[feature] = processed['store']
                        else:
                            processed[feature] = processed['shop_id']
                        logger.info(f"   ✅ Created '{feature}' from actual 'store' column (range: {processed[feature].min():.0f} to {processed[feature].max():.0f})")
                        
                    elif feature == 'shop_avg_sales' and target_col:
                        # Calculate per store if store column exists, otherwise overall mean
                        if 'store' in processed.columns:
                            processed[feature] = processed.groupby('store')[target_col].transform('mean')
                        else:
                            mean_sales = processed[target_col].mean()
                            processed[feature] = mean_sales
                        logger.info(f"   ✅ Created '{feature}' from actual {target_col} (range: {processed[feature].min():.2f} to {processed[feature].max():.2f})")
                        
                    elif feature == 'shop_std_sales' and target_col:
                        if 'store' in processed.columns:
                            processed[feature] = processed.groupby('store')[target_col].transform('std').fillna(0)
                        else:
                            std_sales = processed[target_col].std()
                            processed[feature] = std_sales
                        logger.info(f"   ✅ Created '{feature}' from actual {target_col}")
                        
                    elif feature == 'shop_max_sales' and target_col:
                        if 'store' in processed.columns:
                            processed[feature] = processed.groupby('store')[target_col].transform('max')
                        else:
                            max_sales = processed[target_col].max()
                            processed[feature] = max_sales
                        logger.info(f"   ✅ Created '{feature}' from actual {target_col}")
                        
                    elif feature == 'shop_min_sales' and target_col:
                        if 'store' in processed.columns:
                            processed[feature] = processed.groupby('store')[target_col].transform('min')
                        else:
                            min_sales = processed[target_col].min()
                            processed[feature] = min_sales
                        logger.info(f"   ✅ Created '{feature}' from actual {target_col}")
                        
                    elif feature == 'unique_items' and ('item' in processed.columns or 'item_id' in processed.columns):
                        item_col = 'item' if 'item' in processed.columns else 'item_id'
                        # Count unique items per date/period
                        if 'date' in processed.columns:
                            processed[feature] = processed.groupby('date')[item_col].transform('nunique')
                        else:
                            unique_count = processed[item_col].nunique()
                            processed[feature] = unique_count
                        logger.info(f"   ✅ Created '{feature}' from counting unique items (range: {processed[feature].min():.0f} to {processed[feature].max():.0f})")
                        
                    elif feature == 'transaction_count' and target_col:
                        # Estimate transaction count from sales (if available) or use 1
                        if 'item' in processed.columns:
                            # Count rows as transactions
                            processed[feature] = 1.0  # Each row is a transaction
                        else:
                            processed[feature] = 1.0
                        logger.debug(f"   ✅ Created '{feature}' = 1.0 (transaction count)")
                        
                    else:
                        # Last resort: use 0.0 for truly unknown features
                        processed[feature] = 0.0
                        logger.debug(f"   ➕ Created missing feature: {feature} = 0.0 (no calculation possible)")
            
            # ✅ CRITICAL FIX: REMOVED FEATURE DROPPING!
            # We KEEP extra features - they might be needed for the prediction pipeline
            
            # ✅ CRITICAL FIX: Reorder columns to match training schema EXACTLY
            # But only reorder the expected features, keep extras at the end
            final_columns = expected_features + [f for f in processed.columns if f not in expected_features]
            processed = processed[final_columns]
            
            logger.info(f"   Processed shape: {processed.shape}")
            logger.info(f"   Features aligned: {len([f for f in expected_features if f in processed.columns])}/{len(expected_features)} expected features present")
            
            return processed
            
        except Exception as e:
            logger.error(f"❌ Preprocessing failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise

    def _get_expected_features(self) -> List[str]:
        """
        Get expected features from model (ALL features, not just categorical).
        Should return 32 features for Monthly_Shop_Sales_Forecaster.
        """
        try:
            # Try to get expected features from model
            if hasattr(self.model, 'feature_name'):
                # Native LightGBM Booster
                expected_features = self.model.feature_name()
            elif hasattr(self.model, 'booster_') and hasattr(self.model.booster_, 'feature_name'):
                # Scikit-learn wrapper (LGBMRegressor/LGBMClassifier)
                expected_features = self.model.booster_.feature_name()
            elif hasattr(self.model, 'feature_names_in_'):
                # Scikit-learn wrapper (alternative)
                expected_features = list(self.model.feature_names_in_)
            elif hasattr(self.metadata, 'required_features') and self.metadata.required_features:
                # Fallback to metadata
                expected_features = self.metadata.required_features
                logger.warning("   ⚠️ Using required_features from metadata as fallback")
            else:
                # Last resort: use all columns in order
                expected_features = []
                logger.warning("   ⚠️ Could not get expected features from model")
                
            return expected_features
                
        except Exception as e:
            logger.warning(f"   ⚠️ Could not get expected features from model: {e}")
            return []
    

    def predict(self, preprocessed_data: pd.DataFrame, horizon: int) -> np.ndarray:
        """
        MULTI-STEP FORECASTING: Generate recursive predictions for future periods
        Uses last known period as starting point and recursively predicts horizon steps ahead
        """
        try:
            logger.info(f"🤖 LightGBM predicting {horizon} periods for model {self.metadata.model_name}")

            # Get metadata from data attributes
            date_col = preprocessed_data.attrs.get('date_column')
            target_col = preprocessed_data.attrs.get('target_column')
            frequency = preprocessed_data.attrs.get('model_frequency', 'daily')
            entity_col = preprocessed_data.attrs.get('entity_column')
            
            logger.info(f"   📊 Forecasting {horizon} periods ahead")
            logger.info(f"   📅 Frequency: {frequency}, Date column: {date_col}, Target: {target_col}")
            
            # Prepare starting point and feature schema
            starting_row, expected_features, found_categorical = self._prepare_forecasting_start(
                preprocessed_data, date_col
            )
            
            # Generate future dates and store temporal context
            if date_col and date_col in starting_row.columns:
                last_date = pd.to_datetime(starting_row[date_col].iloc[0])
                future_dates = self._generate_future_dates(last_date, horizon, frequency)
                logger.info(f"   📅 Generated {len(future_dates)} future dates: {future_dates[0]} to {future_dates[-1]}")
                
                # ✅ Store temporal context for postprocessing
                self._last_historical_date = last_date
                self._frequency = frequency
                self._future_dates = future_dates
            else:
                logger.warning("   ⚠️ No date column found, using simple sequential forecasting")
                future_dates = None
                last_date = None
                self._last_historical_date = None
                self._frequency = frequency
                self._future_dates = None
            
            # Initialize historical context for lag/rolling features
            historical_values = []
            if target_col and target_col in preprocessed_data.columns:
                max_lag_needed = 12 if frequency == 'monthly' else 30
                historical_values = preprocessed_data[target_col].tail(max_lag_needed).tolist()
                logger.info(f"   📊 Loaded {len(historical_values)} historical values for lag features")
            
            # Execute recursive forecasting
            predictions = self._recursive_forecast(
                starting_row=starting_row,
                horizon=horizon,
                future_dates=future_dates,
                date_col=date_col,
                target_col=target_col,
                frequency=frequency,
                entity_col=entity_col,
                expected_features=expected_features,
                found_categorical=found_categorical,
                historical_values=historical_values
            )
            
            predictions_array = np.array(predictions)
            logger.info(f"✅ LightGBM recursive forecasting complete: {len(predictions_array)} predictions")
            logger.info(f"   Prediction range: {predictions_array.min():.2f} to {predictions_array.max():.2f}")
            
            return predictions_array

        except Exception as e:
            logger.error(f"❌ LightGBM prediction failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise
    
    def _prepare_forecasting_start(self, preprocessed_data: pd.DataFrame, date_col: Optional[str]) -> tuple:
        """
        FIXED: Prepare starting point for recursive forecasting
        Properly handles aggregation while preserving date and all necessary features
        """
        # Sort by date if available
        if date_col and date_col in preprocessed_data.columns:
            preprocessed_data = preprocessed_data.sort_values(date_col).reset_index(drop=True)
            logger.info(f"   📅 Data sorted by {date_col}: {preprocessed_data[date_col].min()} to {preprocessed_data[date_col].max()}")
        
            # Check if we have multiple rows per date
            date_counts = preprocessed_data.groupby(date_col).size()
            max_rows_per_date = date_counts.max()
            
            if max_rows_per_date > 1:
                logger.info(f"   📊 Detected multiple rows per date (max {max_rows_per_date} rows/date)")
                logger.info(f"   🔄 Aggregating by date to get single row per day...")
                
                # Get target column
                target_col = None
                for col in ['sales', 'demand', 'revenue', 'value', 'y', 'target']:
                    if col in preprocessed_data.columns:
                        target_col = col
                        break
                
                # ✅ CRITICAL FIX: Create proper aggregation that preserves date and all features
                agg_dict = {date_col: 'first'}  # Keep date
                
                for col in preprocessed_data.columns:
                    if col == date_col:
                        continue
                    elif col == target_col:
                        agg_dict[col] = 'sum'  # Sum sales across stores/items
                    elif pd.api.types.is_numeric_dtype(preprocessed_data[col]):
                        # Preserve all numeric features
                        if any(x in col.lower() for x in ['year', 'month', 'day', 'quarter', 'week']):
                            agg_dict[col] = 'first'  # Temporal features same per date
                        elif 'lag' in col.lower():
                            agg_dict[col] = 'mean'  # Lag features use mean
                        elif 'roll' in col.lower():
                            agg_dict[col] = 'mean'  # Rolling features use mean
                        else:
                            agg_dict[col] = 'mean'  # Other features use mean
                    else:
                        agg_dict[col] = 'first'
                
                # Aggregate by date
                aggregated = preprocessed_data.groupby(date_col, as_index=False).agg(agg_dict)
                
                # ✅ CRITICAL: Ensure date column is preserved
                if date_col not in aggregated.columns:
                    logger.error(f"   ❌ Date column '{date_col}' lost during aggregation!")
                    # Try to recover from index
                    if date_col in aggregated.index.names:
                        aggregated = aggregated.reset_index()
                
                preprocessed_data = aggregated
                logger.info(f"   ✅ Aggregated to {len(preprocessed_data)} rows (one per date)")
                logger.info(f"   ✅ Date column preserved: {date_col in preprocessed_data.columns}")
                if target_col:
                    logger.info(f"   📊 Example aggregated {target_col} for last date: {preprocessed_data[target_col].iloc[-1]}")
        
        # Take last row as starting point
        if len(preprocessed_data) == 0:
            logger.error("   ❌ No data available for forecasting")
            raise ValueError("No data available for forecasting")
        
        starting_row = preprocessed_data.iloc[-1:].copy()
        logger.info(f"   ✅ Using last period as starting point: {len(starting_row)} row(s)")
        
        # ✅ CRITICAL: Verify date column is present
        if date_col and date_col in starting_row.columns:
            last_date = pd.to_datetime(starting_row[date_col].iloc[0])
            logger.info(f"   📅 Starting date: {last_date}")
            self._last_historical_date = last_date
        else:
            logger.warning(f"   ⚠️ Date column '{date_col}' not found in starting row!")
            logger.warning(f"   Available columns: {starting_row.columns.tolist()}")
            self._last_historical_date = None
        
        # Get expected features and categorical features
        categorical_features = self._get_categorical_features()
        expected_features = self._get_expected_features()
        
        if not expected_features:
            logger.error("   ❌ Could not get expected features from model!")
            raise ValueError("Could not determine expected features from model")
        
        logger.info(f"   📋 Model expects {len(expected_features)} features")
        
        # Calculate missing features from actual data
        missing_features = [f for f in expected_features if f not in starting_row.columns]
        if missing_features:
            logger.info(f"   🔧 Creating {len(missing_features)} missing features...")
            
            # Get target column for calculations
            target_col = None
            for col in ['sales', 'demand', 'revenue', 'value', 'y', 'target']:
                if col in starting_row.columns:
                    target_col = col
                    break
            
            for feature in missing_features:
                # Calculate from historical data in preprocessed_data
                if feature == 'shop_id' and 'store' in starting_row.columns:
                    starting_row[feature] = starting_row['store'].iloc[0]
                elif feature == 'shop_avg_sales' and target_col and target_col in preprocessed_data.columns:
                    starting_row[feature] = preprocessed_data[target_col].mean()
                elif feature == 'shop_std_sales' and target_col and target_col in preprocessed_data.columns:
                    starting_row[feature] = preprocessed_data[target_col].std()
                elif feature == 'shop_max_sales' and target_col and target_col in preprocessed_data.columns:
                    starting_row[feature] = preprocessed_data[target_col].max()
                elif feature == 'shop_min_sales' and target_col and target_col in preprocessed_data.columns:
                    starting_row[feature] = preprocessed_data[target_col].min()
                else:
                    starting_row[feature] = 0.0
        
        # Reorder to match training schema
        starting_row = starting_row[expected_features].copy(deep=True)
        
        # Convert categorical features
        found_categorical = []
        if categorical_features:
            found_categorical = [col for col in categorical_features if col in starting_row.columns]
            if found_categorical:
                dtype_mapping = {col: 'category' for col in found_categorical 
                               if not pd.api.types.is_categorical_dtype(starting_row[col].dtype)}
                if dtype_mapping:
                    starting_row = starting_row.astype(dtype_mapping, copy=True)
                    logger.info(f"   ✅ Converted {len(dtype_mapping)} categorical features")
        
        return starting_row, expected_features, found_categorical
    
    def _recursive_forecast(self, starting_row: pd.DataFrame, horizon: int,
                           future_dates: Optional[List[pd.Timestamp]], date_col: Optional[str],
                           target_col: Optional[str], frequency: str, entity_col: Optional[str],
                           expected_features: List[str], found_categorical: List[str],
                           historical_values: List[float]) -> List[float]:
        """
        Recursive forecasting method for LightGBM
        
        Takes the most recent data point as starting point and for each future period:
        1. Updates date-based features (year, month, day, etc.)
        2. Updates lag features using previous predictions
        3. Updates rolling statistics
        4. Generates prediction for that period
        
        Args:
            starting_row: Most recent data point (single-row DataFrame)
            horizon: Number of future periods to forecast
            future_dates: List of future dates for each period
            date_col: Date column name
            target_col: Target column name
            frequency: Data frequency (daily, weekly, monthly)
            entity_col: Entity column name (for entity-level features)
            expected_features: List of expected feature names
            found_categorical: List of categorical feature names
            historical_values: Historical target values for lag features
            
        Returns:
            List of horizon future predictions
        """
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
        temporal_features = {k: v for k, v in starting_features.items() 
                           if any(t in k.lower() for t in ['year', 'month', 'day', 'quarter', 'week', 'date'])}
        lag_features = {k: v for k, v in starting_features.items() 
                       if 'lag' in k.lower()}
        rolling_features = {k: v for k, v in starting_features.items() 
                          if 'roll' in k.lower() or 'mean' in k.lower() or 'std' in k.lower() or 'median' in k.lower()}
        categorical_features = {k: v for k, v in starting_features.items() 
                              if k in found_categorical}
        other_features = {k: v for k, v in starting_features.items() 
                         if k not in temporal_features and k not in lag_features 
                         and k not in rolling_features and k not in categorical_features}
        
        if temporal_features:
            logger.info(f"      📅 Temporal features ({len(temporal_features)}):")
            for key, value in sorted(temporal_features.items())[:15]:  # Limit to first 15
                logger.info(f"         {key}: {value}")
        
        if lag_features:
            logger.info(f"      ⏮️  Lag features ({len(lag_features)}):")
            for key, value in sorted(lag_features.items())[:10]:  # Limit to first 10
                logger.info(f"         {key}: {value:.2f}" if isinstance(value, (int, float)) else f"         {key}: {value}")
        
        if rolling_features:
            logger.info(f"      📈 Rolling features ({len(rolling_features)}):")
            for key, value in sorted(rolling_features.items())[:10]:  # Limit to first 10
                logger.info(f"         {key}: {value:.2f}" if isinstance(value, (int, float)) else f"         {key}: {value}")
        
        if categorical_features:
            logger.info(f"      🏷️  Categorical features ({len(categorical_features)}):")
            for key, value in sorted(categorical_features.items()):
                logger.info(f"         {key}: {value}")
        
        if other_features:
            logger.info(f"      📊 Other features ({len(other_features)}):")
            for key, value in sorted(other_features.items())[:15]:  # Limit to first 15
                logger.info(f"         {key}: {value:.2f}" if isinstance(value, (int, float)) else f"         {key}: {value}")
        
        # Initialize forecasting state
        predictions = []
        current_row = starting_row.copy()
        prediction_history = historical_values.copy()  # Start with historical values
        
        # For each future period, recursively predict and update features
        for step in range(horizon):
            logger.debug(f"   Step {step + 1}/{horizon}: Predicting...")
            
            # ✅ STEP 1: Prepare row for prediction (ensure all features are present and correct types)
            prediction_row = self._prepare_prediction_row(
                current_row, expected_features, found_categorical
            )
            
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
                        for feat in features[:10]:  # Limit to first 10 per category
                            val = first_pred_features[feat]
                            if isinstance(val, (int, float, np.number)):
                                logger.info(f"         {feat}: {val:.4f}")
                            else:
                                logger.info(f"         {feat}: {val}")
            
            # ✅ STEP 2: Generate prediction for this period
            try:
                # ✅ DETAILED LOGGING: Log model input before prediction
                if step < 3 or step % 10 == 0:  # Log first 3 steps + every 10th
                    logger.debug(f"   🔍 [STEP {step + 1}] Model input shape: {prediction_row.shape}")
                    # Log sample of feature values that might affect prediction
                    sample_features = prediction_row.iloc[0].to_dict()
                    key_feats = ['sales_lag_1', 'sales_lag_12', 'roll_mean_3', 'roll_mean_12', 
                                'monthly_trend_3m', 'year', 'month', 'day']
                    available_key_feats = {k: v for k, v in sample_features.items() if any(kf in k.lower() for kf in key_feats)}
                    if available_key_feats:
                        logger.debug(f"   🔍 [STEP {step + 1}] Key feature values:")
                        for feat, val in list(available_key_feats.items())[:10]:
                            if isinstance(val, (int, float, np.number)):
                                logger.debug(f"         {feat}: {val:.6f}")
                            else:
                                logger.debug(f"         {feat}: {val}")
                
                pred = self.model.predict(prediction_row)
                
                # ✅ DETAILED LOGGING: Log raw model output
                raw_pred_value = None
                if isinstance(pred, np.ndarray):
                    raw_pred_value = float(pred.flatten()[0])
                    if step < 3 or step % 10 == 0:
                        logger.debug(f"   🔍 [STEP {step + 1}] Raw model output: {raw_pred_value:.6f} (shape: {pred.shape})")
                else:
                    raw_pred_value = float(pred)
                    if step < 3 or step % 10 == 0:
                        logger.debug(f"   🔍 [STEP {step + 1}] Raw model output: {raw_pred_value:.6f}")
                
                pred_value = raw_pred_value
                predictions.append(pred_value)
                prediction_history.append(pred_value)  # Add to history for next steps
                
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
                # Fallback: use last known value or last prediction
                if prediction_history:
                    pred_value = prediction_history[-1]
                else:
                    pred_value = 0.0
                predictions.append(pred_value)
                prediction_history.append(pred_value)
            
            # ✅ STEP 3: Update features for next period (unless this is the last step)
            if step < horizon - 1:
                # ✅ DETAILED LOGGING: Log feature update for clustering diagnostics
                if step < 3 or step % 10 == 0:
                    logger.debug(f"   🔍 [STEP {step + 1}] Before feature update:")
                    logger.debug(f"      Prediction history length: {len(prediction_history)}")
                    logger.debug(f"      Last 3 predictions: {prediction_history[-3:] if len(prediction_history) >= 3 else prediction_history}")
                    
                    # Log current feature values before update
                    before_update = current_row.iloc[0].to_dict()
                    key_before = {k: v for k, v in before_update.items() 
                                if any(kf in k.lower() for kf in ['lag', 'roll', 'trend', 'month', 'year'])}
                    if key_before:
                        logger.debug(f"      Key features before update:")
                        for feat, val in list(key_before.items())[:5]:
                            if isinstance(val, (int, float, np.number)):
                                logger.debug(f"         {feat}: {val:.6f}")
                            else:
                                logger.debug(f"         {feat}: {val}")
                
                current_row = self._update_features_for_next_period(
                    current_row=current_row,
                    step=step,
                    horizon=horizon,
                    future_dates=future_dates,
                    date_col=date_col,
                    target_col=target_col,
                    frequency=frequency,
                    entity_col=entity_col,
                    prediction_history=prediction_history,
                    expected_features=expected_features,
                    found_categorical=found_categorical
                )
                
                # ✅ DETAILED LOGGING: Log feature values after update
                if step < 3 or step % 10 == 0:
                    after_update = current_row.iloc[0].to_dict()
                    key_after = {k: v for k, v in after_update.items() 
                               if any(kf in k.lower() for kf in ['lag', 'roll', 'trend', 'month', 'year'])}
                    if key_after:
                        logger.debug(f"      Key features after update:")
                        for feat, val in list(key_after.items())[:5]:
                            if isinstance(val, (int, float, np.number)):
                                logger.debug(f"         {feat}: {val:.6f}")
                            else:
                                logger.debug(f"         {feat}: {val}")
                        
                        # Check if features actually changed
                        if key_before:
                            changed_features = []
                            for feat in key_before.keys():
                                if feat in key_after:
                                    if isinstance(key_before[feat], (int, float, np.number)) and isinstance(key_after[feat], (int, float, np.number)):
                                        if abs(key_before[feat] - key_after[feat]) > 1e-6:
                                            changed_features.append(feat)
                            if changed_features:
                                logger.debug(f"      ✅ {len(changed_features)} features changed")
                            else:
                                logger.warning(f"      ⚠️ NO key features changed - may indicate feature update issue")
        
        logger.info(f"   ✅ Recursive forecasting complete: {len(predictions)} predictions generated")
        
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
            
            # Check for clustering around a specific value with detailed diagnostics
            unique_values = len(set([round(p, 2) for p in predictions]))
            unique_ratio = unique_values / len(predictions) if predictions else 0
            
            if unique_ratio < 0.1:  # Less than 10% unique values
                # Calculate clustering statistics
                pred_series = pd.Series(predictions)
                clustering_value = pred_series.mode().iloc[0] if len(pred_series.mode()) > 0 else pred_series.mean()
                clustering_count = (pred_series.round(2) == round(clustering_value, 2)).sum()
                clustering_percentage = (clustering_count / len(predictions)) * 100 if predictions else 0
                
                logger.warning(f"   ⚠️ PREDICTION CLUSTERING DETECTED:")
                logger.warning(f"      Only {unique_values} unique values (rounded to 2 decimals) out of {len(predictions)} predictions")
                logger.warning(f"      Clustering value: ~{clustering_value:.6f}")
                logger.warning(f"      {clustering_count} out of {len(predictions)} predictions ({clustering_percentage:.1f}%) cluster around this value")
                
                # ✅ DETAILED DIAGNOSTICS: Log model and feature information
                logger.warning(f"   🔍 CLUSTERING DIAGNOSTICS:")
                logger.warning(f"      Model: {self.metadata.model_name}")
                logger.warning(f"      Prediction variance: {pred_array.std():.6f}")
                logger.warning(f"      Coefficient of variation: {(pred_array.std() / pred_array.mean() * 100):.4f}%" if pred_array.mean() > 0 else "      Coefficient of variation: N/A")
                
                # Log feature importance if available
                try:
                    feature_importance = self._get_feature_importance()
                    if feature_importance:
                        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
                        logger.warning(f"      Top 10 feature importance:")
                        for feat, importance in top_features:
                            logger.warning(f"         {feat}: {importance:.4f}")
                        
                        # Check if top features are temporal/lag features
                        temporal_feats = [f for f, _ in top_features if any(t in f.lower() for t in ['year', 'month', 'day', 'quarter', 'week', 'lag', 'roll'])]
                        if temporal_feats:
                            logger.warning(f"      ✅ Temporal/lag features in top 10: {len(temporal_feats)}")
                        else:
                            logger.warning(f"      ⚠️ NO temporal/lag features in top 10 - model may not be using temporal patterns")
                except Exception as e:
                    logger.debug(f"      Could not retrieve feature importance: {e}")
                
                # Log prediction pattern
                logger.warning(f"      First 10 predictions: {[round(p, 4) for p in predictions[:10]]}")
                logger.warning(f"      Last 10 predictions: {[round(p, 4) for p in predictions[-10:]]}")
                
                # Check for constant predictions
                if pred_array.std() < 0.01:
                    logger.warning(f"      ⚠️ EXTREMELY LOW VARIANCE (< 0.01) - predictions are nearly constant")
                    logger.warning(f"         Possible causes:")
                    logger.warning(f"         1. Features not updating between prediction steps")
                    logger.warning(f"         2. Model always outputs similar values (model issue)")
                    logger.warning(f"         3. Lag features stuck at same historical values")
                    logger.warning(f"         4. Temporal features not advancing for future periods")
            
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
        
        return predictions
    
    def _prepare_prediction_row(self, current_row: pd.DataFrame, 
                               expected_features: List[str],
                               found_categorical: List[str]) -> pd.DataFrame:
        """
        Prepare a single row for prediction, ensuring all features exist and types are correct
        
        Args:
            current_row: Current row DataFrame
            expected_features: List of expected feature names
            found_categorical: List of categorical feature names
            
        Returns:
            Prepared prediction row
        """
        # Ensure all expected features exist
        missing = [f for f in expected_features if f not in current_row.columns]
        for feature in missing:
            current_row[feature] = 0.0
        
        # Reorder to match training schema
        prediction_row = current_row[expected_features].copy(deep=True)
        
        # Convert categorical features if needed
        if found_categorical:
            dtype_mapping = {col: 'category' for col in found_categorical 
                           if col in prediction_row.columns and 
                           not pd.api.types.is_categorical_dtype(prediction_row[col].dtype)}
            if dtype_mapping:
                prediction_row = prediction_row.astype(dtype_mapping, copy=True)
        
        return prediction_row
    
    def _update_features_for_next_period(self, current_row: pd.DataFrame, step: int, horizon: int,
                                        future_dates: Optional[List[pd.Timestamp]],
                                        date_col: Optional[str], target_col: Optional[str],
                                        frequency: str, entity_col: Optional[str],
                                        prediction_history: List[float],
                                        expected_features: List[str],
                                        found_categorical: List[str]) -> pd.DataFrame:
        """
        FIXED: Update all features for the next forecasting period
        Ensures features actually change between steps
        """
        # ✅ DIAGNOSTIC: Log current state before update
        if step < 3:  # Log first 3 steps
            logger.info(f"   🔍 [BEFORE UPDATE - Step {step + 1}]")
            if target_col and f'{target_col}_lag_1' in current_row.columns:
                logger.info(f"      {target_col}_lag_1: {current_row[f'{target_col}_lag_1'].iloc[0]:.4f}")
            if 'month' in current_row.columns:
                logger.info(f"      month: {current_row['month'].iloc[0]}")
            logger.info(f"      Prediction history length: {len(prediction_history)}")
            logger.info(f"      Last 3 predictions: {prediction_history[-3:] if len(prediction_history) >= 3 else prediction_history}")
        
        # ✅ 1. Update date if available
        if future_dates and step + 1 < len(future_dates):
            next_date = future_dates[step + 1]
            if date_col and date_col in current_row.columns:
                current_row.loc[current_row.index[0], date_col] = next_date
                logger.debug(f"      ✅ Updated {date_col} to {next_date}")
        
        # ✅ 2. Update temporal features FIRST (before lag features)
        if date_col and date_col in current_row.columns:
            current_row = self._update_temporal_features(current_row, date_col)
            if step < 3:
                logger.info(f"      ✅ Updated temporal features")
        
        # ✅ 3. Update lag features using ACTUAL prediction history
        if target_col and prediction_history:
            current_row = self._update_lag_features(
                current_row, target_col, prediction_history, frequency, entity_col
            )
            if step < 3:
                logger.info(f"      ✅ Updated lag features from {len(prediction_history)} historical values")
        
        # ✅ 4. Update rolling statistics
        if target_col and prediction_history:
            current_row = self._update_rolling_features(
                current_row, target_col, prediction_history, frequency, entity_col
            )
            if step < 3:
                logger.info(f"      ✅ Updated rolling features")
        
        # ✅ 5. Update derived features
        current_row = self._update_derived_features(
            current_row, target_col, prediction_history, entity_col
        )
        
        # ✅ DIAGNOSTIC: Log state after update
        if step < 3:
            logger.info(f"   🔍 [AFTER UPDATE - Step {step + 1}]")
            if target_col and f'{target_col}_lag_1' in current_row.columns:
                new_lag_1 = current_row[f'{target_col}_lag_1'].iloc[0]
                logger.info(f"      {target_col}_lag_1: {new_lag_1:.4f}")
                if len(prediction_history) > 0:
                    logger.info(f"      Expected lag_1: {prediction_history[-1]:.4f}")
                    if abs(new_lag_1 - prediction_history[-1]) < 1e-6:
                        logger.info(f"      ✅ Lag feature correctly updated")
                    else:
                        logger.warning(f"      ⚠️ Lag feature mismatch!")
            if 'month' in current_row.columns:
                logger.info(f"      month: {current_row['month'].iloc[0]}")
        
        # ✅ 6. Ensure all expected features exist
        missing = [f for f in expected_features if f not in current_row.columns]
        for feature in missing:
            current_row[feature] = 0.0
        
        # ✅ 7. Reorder and ensure correct types
        current_row = current_row[expected_features].copy(deep=True)
        if found_categorical:
            dtype_mapping = {col: 'category' for col in found_categorical 
                           if col in current_row.columns and 
                           not pd.api.types.is_categorical_dtype(current_row[col].dtype)}
            if dtype_mapping:
                current_row = current_row.astype(dtype_mapping, copy=True)
        
        return current_row


    def postprocess(self, predictions: np.ndarray, horizon: int) -> ForecastResult:
        """Transform LightGBM predictions to standardized format with temporal context"""
        logger.info("🔄 Postprocessing LightGBM predictions")

        try:
            predictions_array = np.array(predictions).flatten()
            
            # ✅ STEP 1: Validate we have exactly horizon predictions
            if len(predictions_array) < horizon:
                logger.warning(f"   ⚠️ Only {len(predictions_array)} predictions but horizon is {horizon}")
                logger.warning(f"   Padding with last value to reach horizon")
                # Pad with last known value
                if len(predictions_array) > 0:
                    last_value = predictions_array[-1]
                    padding = np.full(horizon - len(predictions_array), last_value)
                    predictions_array = np.concatenate([predictions_array, padding])
                else:
                    predictions_array = np.zeros(horizon)
            
            elif len(predictions_array) > horizon:
                logger.warning(f"   ⚠️ Received {len(predictions_array)} predictions but horizon is {horizon}")
                logger.warning(f"   Taking last {horizon} predictions (ensuring future periods only)")
                # Take last 'horizon' predictions (these are the most recent/future predictions)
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
                # Use stored future dates from predict()
                forecast_dates = [date.isoformat() for date in self._future_dates]
                forecast_start_date = self._future_dates[0].isoformat() if self._future_dates else None
                forecast_end_date = self._future_dates[-1].isoformat() if self._future_dates else None
                logger.info(f"   📅 Using stored future dates: {forecast_start_date} to {forecast_end_date}")
            elif self._last_historical_date and self._frequency:
                # Generate future dates if not stored
                future_dates = self._generate_future_dates(self._last_historical_date, horizon, self._frequency)
                forecast_dates = [date.isoformat() for date in future_dates]
                forecast_start_date = future_dates[0].isoformat() if future_dates else None
                forecast_end_date = future_dates[-1].isoformat() if future_dates else None
                logger.info(f"   📅 Generated future dates: {forecast_start_date} to {forecast_end_date}")
            else:
                # No temporal context available - create placeholder dates
                logger.warning("   ⚠️ No temporal context available, using sequential date indices")
                from datetime import datetime, timedelta
                base_date = datetime.now()
                for i in range(horizon):
                    forecast_dates.append((base_date + timedelta(days=i)).isoformat())
                forecast_start_date = forecast_dates[0] if forecast_dates else None
                forecast_end_date = forecast_dates[-1] if forecast_dates else None
            
            # ✅ STEP 4: Ensure predictions are for future periods (not historical)
            # This is already ensured by recursive forecasting which only generates future predictions
            # But we log this for clarity
            if self._last_historical_date:
                first_forecast_date = pd.to_datetime(forecast_dates[0]) if forecast_dates else None
                if first_forecast_date and first_forecast_date <= self._last_historical_date:
                    logger.warning(f"   ⚠️ First forecast date ({first_forecast_date}) is not after last historical date ({self._last_historical_date})")
                else:
                    logger.info(f"   ✅ Forecasts are for future periods: starting {first_forecast_date} (after last historical {self._last_historical_date})")
            
            predictions_list = predictions_array.tolist()
            
            # Calculate confidence intervals (LightGBM doesn't provide them by default)
            confidence_lower, confidence_upper = self._calculate_lightgbm_confidence(predictions_array)
            
            # Convert confidence intervals to list of tuples as expected by ForecastResult
            confidence_intervals = [
                (float(lower), float(upper)) 
                for lower, upper in zip(confidence_lower, confidence_upper)
            ]
            
            # Feature importance
            feature_importance = self._get_feature_importance()

            # Create debug id for traceability
            debug_id = f"{self.metadata.model_name}-{int(pd.Timestamp.now().timestamp())}"

            metadata = {
                'model_name': self.metadata.model_name,
                'model_type': 'lightgbm',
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
                'prediction_count': len(predictions_list),
                'is_future_periods': True  # Explicitly mark as future predictions
            }
            
            return ForecastResult(
                predictions=predictions_list,
                confidence_intervals=confidence_intervals,
                model_name=self.metadata.model_name,
                metadata=metadata
            )
        except Exception as e:
            logger.error(f"❌ Postprocessing failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise

    def _calculate_lightgbm_confidence(self, predictions: np.ndarray) -> tuple:
        """Calculate confidence intervals for LightGBM predictions"""
        # LightGBM doesn't provide prediction intervals by default
        # Use a percentage-based uncertainty similar to XGBoost
        uncertainty = np.abs(predictions) * 0.15  # 15% uncertainty as heuristic
        confidence_lower = np.maximum(predictions - uncertainty, 0)
        confidence_upper = predictions + uncertainty
        return confidence_lower, confidence_upper

    def _get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Extract feature importance from LightGBM model"""
        try:
            if hasattr(self.model, 'feature_importances_'):
                # Scikit-learn wrapper
                importance = self.model.feature_importances_
                feature_names = None
                
                if hasattr(self.model, 'feature_names_in_'):
                    feature_names = self.model.feature_names_in_
                elif hasattr(self.model, 'feature_name'):
                    # Try LightGBM native method
                    feature_names = self.model.feature_name()
                
                if feature_names is not None and len(feature_names) == len(importance):
                    importance_dict = dict(zip(feature_names, importance))
                    return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
                else:
                    # Fallback: use indices
                    importance_dict = {f'feature_{i}': float(imp) for i, imp in enumerate(importance)}
                    return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
            elif hasattr(self.model, 'feature_importance'):
                # Native LightGBM Booster
                importance = self.model.feature_importance(importance_type='gain')
                feature_names = self.model.feature_name()
                
                if feature_names and len(feature_names) == len(importance):
                    importance_dict = dict(zip(feature_names, importance))
                    return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        except Exception as e:
            logger.debug(f"Failed to extract feature importance: {e}", exc_info=True)
        return None

    def _generate_future_dates(self, last_date: pd.Timestamp, horizon: int, frequency: str) -> List[pd.Timestamp]:
        """
        Generate future dates based on frequency (inspired by Prophet's make_future_dataframe)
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
    
    def _update_temporal_features(self, row: pd.DataFrame, date_col: str) -> pd.DataFrame:
        """
        Update temporal features based on new date (inspired by Prophet's date regressors)
        """
        try:
            if date_col not in row.columns:
                return row
            
            date_value = pd.to_datetime(row[date_col].iloc[0])
            
            # Basic temporal features
            if 'year' in row.columns:
                row['year'] = date_value.year
            if 'month' in row.columns:
                row['month'] = date_value.month
            if 'day' in row.columns:
                row['day'] = date_value.day
            if 'day_of_week' in row.columns or 'dayofweek' in row.columns:
                col = 'day_of_week' if 'day_of_week' in row.columns else 'dayofweek'
                row[col] = date_value.dayofweek
            if 'quarter' in row.columns:
                row['quarter'] = date_value.quarter
            if 'week_of_year' in row.columns:
                row['week_of_year'] = date_value.isocalendar().week
            
            # Cyclical encoding
            if 'day_sin' in row.columns:
                row['day_sin'] = np.sin(2 * np.pi * date_value.dayofweek / 7)
            if 'day_cos' in row.columns:
                row['day_cos'] = np.cos(2 * np.pi * date_value.dayofweek / 7)
            if 'month_sin' in row.columns:
                row['month_sin'] = np.sin(2 * np.pi * date_value.month / 12)
            if 'month_cos' in row.columns:
                row['month_cos'] = np.cos(2 * np.pi * date_value.month / 12)
            
            # Seasonal indicators (assign numeric values; categorical conversion happens in main loop)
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
            
            # Quarter
            if 'quarter' in row.columns:
                row.loc[row.index[0], 'quarter'] = date_value.quarter
            
            return row
        except Exception as e:
            logger.error(f"❌ Failed to update temporal features: {e}")
            return row
    
    def _update_lag_features(self, row: pd.DataFrame, target_col: str, 
                            prediction_history: List[float], frequency: str,
                            entity_col: Optional[str] = None) -> pd.DataFrame:
        """
        FIXED: Update lag features using ACTUAL prediction history
        Uses the most recent predictions to update lag_1, lag_2, etc.
        """
        try:
            if not prediction_history or len(prediction_history) == 0:
                logger.warning("      ⚠️ No prediction history available for lag features")
                return row
            
            # Determine lag periods based on frequency
            if frequency == 'monthly':
                lag_periods = [1, 2, 3, 6, 12]
            else:  # daily or weekly
                lag_periods = [1, 2, 3, 7, 14, 21, 30]
            
            # Update each lag feature
            updates_made = 0
            for lag in lag_periods:
                # Try multiple naming conventions
                possible_names = [
                    f'{target_col}_lag_{lag}',
                    f'sales_lag_{lag}',
                    f'lag_{lag}'
                ]
                
                lag_col = None
                for name in possible_names:
                    if name in row.columns:
                        lag_col = name
                        break
                
                if lag_col:
                    # ✅ CRITICAL: Get value from END of prediction history (most recent)
                    if len(prediction_history) >= lag:
                        lag_value = prediction_history[-lag]  # Go backwards from end
                        row.loc[row.index[0], lag_col] = lag_value
                        updates_made += 1
                        logger.debug(f"         Updated {lag_col} = {lag_value:.4f} (from position -{lag})")
                    else:
                        # Not enough history, use oldest available
                        lag_value = prediction_history[0]
                        row.loc[row.index[0], lag_col] = lag_value
                        updates_made += 1
                        logger.debug(f"         Updated {lag_col} = {lag_value:.4f} (insufficient history, using oldest)")
            
            if updates_made > 0:
                logger.debug(f"      ✅ Updated {updates_made} lag features from {len(prediction_history)} historical values")
            else:
                logger.warning(f"      ⚠️ No lag features were updated!")
            
            return row
        except Exception as e:
            logger.error(f"❌ Failed to update lag features: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return row
    
    def _update_rolling_features(self, row: pd.DataFrame, target_col: str,
                                prediction_history: List[float], frequency: str,
                                entity_col: Optional[str] = None) -> pd.DataFrame:
        """
        Update rolling statistics using prediction history
        """
        try:
            if not prediction_history:
                return row
            
            # Convert to series for rolling calculations
            history_series = pd.Series(prediction_history)
            
            # Determine rolling windows based on frequency
            if frequency == 'monthly':
                windows = [3, 6, 7, 12]
            else:  # daily or weekly
                windows = [3, 7, 14, 30, 60]
            
            # Update rolling mean and std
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
    
    def _update_derived_features(self, row: pd.DataFrame, target_col: str,
                                prediction_history: List[float],
                                entity_col: Optional[str] = None) -> pd.DataFrame:
        """
        Update derived features (trend, momentum, YoY growth, etc.)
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
            if 'sales_momentum' in row.columns:
                if len(prediction_history) >= 2:
                    row.loc[row.index[0], 'sales_momentum'] = prediction_history[-1] - prediction_history[-2]
                else:
                    row.loc[row.index[0], 'sales_momentum'] = 0.0
            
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


# ============================================================================
# DEBUGGING UTILITIES
# ============================================================================

def debug_feature_alignment(data: pd.DataFrame, model: lgb.Booster, 
                           feature_schema: Dict = None) -> None:
    """
    Debug helper to check feature alignment issues
    """
    print("\n" + "="*80)
    print("🔍 LIGHTGBM FEATURE ALIGNMENT DEBUG")
    print("="*80)
    
    # Get expected features
    expected_features = model.feature_name()
    current_features = data.columns.tolist()
    
    print(f"\n📊 Feature Count:")
    print(f"   Expected: {len(expected_features)}")
    print(f"   Current:  {len(current_features)}")
    
    # Check alignment
    missing = [f for f in expected_features if f not in current_features]
    extra = [f for f in current_features if f not in expected_features]
    
    if missing:
        print(f"\n❌ Missing Features ({len(missing)}):")
        for f in missing[:10]:  # Show first 10
            print(f"   - {f}")
        if len(missing) > 10:
            print(f"   ... and {len(missing) - 10} more")
    
    if extra:
        print(f"\n⚠️ Extra Features ({len(extra)}):")
        for f in extra[:10]:
            print(f"   - {f}")
        if len(extra) > 10:
            print(f"   ... and {len(extra) - 10} more")
    
    # Check categorical features
    if feature_schema and 'categorical_features' in feature_schema:
        cat_features = feature_schema['categorical_features']
        print(f"\n🏷️ Categorical Features ({len(cat_features)}):")
        for f in cat_features:
            if f in current_features:
                dtype = data[f].dtype
                print(f"   ✓ {f}: {dtype}")
            else:
                print(f"   ✗ {f}: MISSING")
    
    # Check data types
    print(f"\n📋 Data Types Summary:")
    dtype_counts = data.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        print(f"   {dtype}: {count} columns")
    
    print("="*80 + "\n")


# ============================================================================
# STANDALONE TESTING
# ============================================================================

if __name__ == "__main__":
    # Test the executor with sample data
    print("Testing LightGBM Executor...")
    
    # Create sample data matching Monthly_Shop_Sales_Forecaster
    sample_data = pd.DataFrame({
        'date': pd.date_range('2023-01-01', periods=24, freq='MS'),
        'shop_id': ['shop_1'] * 12 + ['shop_2'] * 12,
        'sales': np.random.randint(10000, 15000, 24),
        'month': [i % 12 + 1 for i in range(24)],
        'year': [2023] * 12 + [2024] * 12,
        'quarter': [(i % 12) // 3 + 1 for i in range(24)]
    })
    
    print(f"Sample data shape: {sample_data.shape}")
    print(f"Columns: {sample_data.columns.tolist()}")
    
    # Initialize executor
    executor = LightGBMExecutor()
    executor.model_name = "Monthly_Shop_Sales_Forecaster"
    
    # Try loading model
    model_path = "models/forecasting/lightgbm/monthly_sales_forecaster/monthly_shop_sales_predictor.pkl"
    
    if Path(model_path).exists():
        print(f"\nLoading model from: {model_path}")
        success = executor.load_model(model_path)
        
        if success:
            print("✅ Model loaded successfully")
            
            # Debug feature alignment
            if executor.model:
                debug_feature_alignment(sample_data, executor.model, executor.feature_schema)
    else:
        print(f"⚠️ Model not found at: {model_path}")