# app/services/transformation/feature_engineering.py

"""
Enhanced Forecast Data Preprocessor - WITH SEMANTIC TYPE CHECKING
Solves the 'y' vs 'year' ambiguity and provides explicit column mapping
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Optional, List, Tuple
import json
from datetime import datetime, timedelta
from app.repositories.model_repository import ModelRepository
logger = logging.getLogger(__name__)

class ForecastDataPreprocessor:
    """
    Production-ready data preprocessor with SEMANTIC TYPE CHECKING
    to prevent ambiguous mappings like 'y' vs 'year'
    """
    
    def __init__(self):
        self.model_requirements = self._load_model_requirements()
        self.feature_specs = self._load_feature_specifications()
        self.column_semantics = self._define_column_semantics()
        
    
    def _define_column_semantics(self) -> Dict[str, Dict[str, Any]]:
        """Define semantic meaning and data types for column mapping"""
        return {
            # DATE/TIME columns - should be datetime type
            "date_columns": {
                "candidates": ["date", "ds", "workdate", "timestamp", "time", "datetime"],
                "expected_dtype": "datetime",
                "description": "Date/time index for time series"
            },
            
            # TARGET VARIABLES - should be numeric, used for prediction
            "target_columns": {
                "candidates": ["sales", "revenue", "demand", "quantity", "value", "orders", "price"],
                "expected_dtype": "numeric", 
                "description": "Target variable to predict",
                # Prophet-specific: map to 'y' but with validation
                "prophet_mapping": "y"
            },
            "XGBoost Multi-Location NumberOfPieces Forecaster": {
            "type": "xgboost",
            "required_columns": ["WorkDate", "Customer", "Location", "BusinessType", "NumberOfPieces", "TotalRevenue"],
            "target_column": "NumberOfPieces",
            "feature_engineering": "monthly_aggregation_with_lags",
            "preprocessing": "onehot_encoding",
            "frequency": "monthly",
            "column_mapping": {
                "date_columns": "WorkDate",
                "target_columns": "NumberOfPieces",
                "business_columns": ["Customer", "Location", "BusinessType"]
            }
        },
            
            # ENTITY IDENTIFIERS - categorical identifiers
            "entity_columns": {
                "candidates": ["shop_id", "store_id", "location_id", "customer_id", "entity_id"],
                "expected_dtype": "categorical",
                "description": "Entity identifiers for grouping"
            },
            
            # BUSINESS ENTITIES - categorical business concepts  
            "business_columns": {
                "candidates": ["customer", "client", "location", "city", "businesstype", "service_type"],
                "expected_dtype": "categorical",
                "description": "Business entity names"
            },
            
            # COUNT/VOLUME metrics - numeric counts
            "count_columns": {
                "candidates": ["ordercount", "order_count", "count", "volume", "transactions", "quantity"],
                "expected_dtype": "numeric",
                "description": "Count or volume metrics"
            },
            
            # AMBIGUOUS COLUMNS - require special handling
            "ambiguous_columns": {
                "y": {
                    "description": "Prophet target variable - DO NOT MAP FROM USER DATA",
                    "handling": "reserved_for_prophet_only",
                    "conflicts_with": ["year"]  # Explicit conflict definition
                },
                "year": {
                    "description": "Year extracted from date - NOT a target variable", 
                    "handling": "date_derived_feature",
                    "conflicts_with": ["y"]
                }
            }
        }
    
    
    def _load_model_requirements(self) -> Dict[str, Any]:
        """Load model-specific input requirements with EXPLICIT mappings"""
        return {
            "Supply_Chain_Prophet_Forecaster": {
                "type": "prophet", 
                "required_columns": ["ds", "y"],
                "required_regressors": ["is_saturday", "is_sunday"],
                "optional_regressors": ["unique_customers", "avg_revenue"],
                "feature_engineering": "light",
                "preprocessing": "none",
                "column_mapping": {
                    "date_columns": "ds",
                    "target_columns": "y"
                }
            },
            "Daily_Shop_Sales_Forecaster": {
                "type": "lightgbm",
                "required_columns": ["shop_id", "date", "sales"],
                "target_column": "sales", 
                "feature_engineering": "extensive_lags_rollings",
                "preprocessing": "categorical_encoding",
                "frequency": "daily",
                "column_mapping": {
                    "date_columns": "date",
                    "target_columns": "sales", 
                    "entity_columns": "shop_id"
                }
            },
            "Monthly_Shop_Sales_Forecaster": {
                "type": "lightgbm", 
                "required_columns": ["shop_id", "date", "sales"],
                "target_column": "sales",
                "feature_engineering": "monthly_lags", 
                "preprocessing": "categorical_encoding",
                "frequency": "monthly",
                "column_mapping": {
                    "date_columns": "date",
                    "target_columns": "sales",
                    "entity_columns": "shop_id"
                }
            },
            # LSTM DISABLED: LSTM support has been removed from the system
            # "LSTM Daily TotalRevenue Forecaster": {
            #     "type": "lstm",
            #     "required_columns": ["WorkDate", "Customer", "Location", "BusinessType", "OrderCount"],
            #     "target_column": "TotalRevenue", 
            #     "feature_engineering": "sequence_preparation",
            #     "preprocessing": "normalization",
            #     "frequency": "daily",
            #     "column_mapping": {
            #         "date_columns": "WorkDate",
            #         "target_columns": "TotalRevenue",
            #         "business_columns": ["Customer", "Location", "BusinessType"],
            #         "numeric_columns": ["OrderCount"]
            #     }
            # },
            # ✅ UPDATED XGBOOST REQUIREMENTS (Based on your metadata)
            "XGBoost Multi-Location NumberOfPieces Forecaster": {
                "type": "xgboost", 
                "required_columns": ["WorkDate", "Customer", "Location", "BusinessType", "NumberOfPieces", "TotalRevenue"],
                "target_column": "NumberOfPieces",
                "feature_engineering": "monthly_aggregation_with_lags",
                "preprocessing": "onehot_encoding",
                "frequency": "monthly",
                "column_mapping": {
                    "date_columns": "WorkDate",
                    "target_columns": "NumberOfPieces",
                    "business_columns": ["Customer", "Location", "BusinessType"],
                    "numeric_columns": ["TotalRevenue"]
                },
                "metadata_based": {
                    "aggregation": {
                        "level": "monthly",
                        "grouping": ["Customer", "Location", "BusinessType", "YearMonth"],
                        "methods": {
                            "NumberOfPieces": "sum",
                            "TotalRevenue": "sum"
                        }
                    },
                    "temporal_features": ["month", "quarter", "year"],
                    "lag_features": [1, 3, 6],
                    "rolling_windows": [3, 6, 12],
                    "rolling_metrics": ["mean", "std"],
                    "preprocessing": {
                        "categorical_encoding": "OneHotEncoder", 
                        "numeric_scaling": "none"
                    }
                }
            },
            # Add support for the test models used in diagnostic
            "lightgbm_demand_forecaster": {
                "type": "lightgbm",
                "required_columns": ["date", "sales"],
                "target_column": "sales",
                "feature_engineering": "basic",
                "preprocessing": "none",
                "column_mapping": {
                    "date_columns": "date",
                    "target_columns": "sales"
                }
            },
            "prophet_forecaster": {
                "type": "prophet",
                "required_columns": ["ds", "y"],
                "target_column": "y",
                "feature_engineering": "light", 
                "preprocessing": "none",
                "column_mapping": {
                    "date_columns": "ds",
                    "target_columns": "y"
                }
            },
            "Monthly_Shop_Sales_Forecaster_CatBoost": {
                "type": "catboost",
                "required_columns": ["shop_id", "date", "sales"],
                "target_column": "monthly_sales",
                "feature_engineering": "monthly_lags_catboost",
                "preprocessing": "categorical_encoding",
                "frequency": "monthly",
                "column_mapping": {
                    "date_columns": "date",
                    "target_columns": "monthly_sales",
                    "entity_columns": "shop_id"
                },
                "metadata_based": {
                    "aggregation": {
                        "level": "monthly",
                        "grouping": ["shop_id", "YearMonth"],
                        "methods": {
                            "monthly_sales": "sum",
                            "monthly_revenue": "sum",
                            "avg_monthly_price": "mean",
                            "unique_items": "sum",
                            "unique_categories": "sum",
                            "active_days": "sum"
                        }
                    },
                    "temporal_features": ["month", "quarter", "year", "day_of_week"],
                    "lag_features": [1, 2, 3, 6, 12],
                    "rolling_windows": [3, 6, 7, 12],
                    "rolling_metrics": ["mean", "std"],
                    "categorical_features": ["shop_id", "quarter", "is_q4", "is_year_end", "is_year_start"],
                    "preprocessing": {
                        "categorical_encoding": "auto",
                        "numeric_scaling": "none"
                    }
                }
            },
            "Superstore_Weekly_Sales_Forecaster": {
                "type": "sklearn",
                "required_columns": ["Category", "Region", "Segment", "Order Date", "Sales"],
                "target_column": "Sales",
                "feature_engineering": "weekly_aggregation_comprehensive",
                "preprocessing": "categorical_encoding",
                "frequency": "weekly",
                "column_mapping": {
                    "date_columns": "Order Date",
                    "target_columns": "Sales",
                    "business_columns": ["Category", "Region", "Segment"]
                },
                "metadata_based": {
                    "aggregation": {
                        "level": "weekly",
                        "grouping": ["Category", "Region", "Segment", "Year_Week"],
                        "methods": {
                            "Sales": "sum",
                            "Profit": "sum",
                            "Quantity": "sum",
                            "Discount": "mean"
                        }
                    },
                    "temporal_features": ["Week", "Month", "Quarter", "Year"],
                    "lag_features": [1, 2, 4, 8, 13, 52],
                    "rolling_windows": [4, 8, 13, 26],
                    "rolling_metrics": ["mean", "std"],
                    "categorical_features": ["Category", "Region", "Segment", "Quarter", "is_q4", "is_year_end"],
                    "derived_features": ["profit_margin", "avg_discount", "sales_per_quantity", "category_avg_sales", "region_avg_sales", "segment_avg_sales"]
                }
            }
        }


    def _load_feature_specifications(self) -> Dict[str, Any]:
        """Load detailed feature specifications for each model"""
        return {
            "Daily_Shop_Sales_Forecaster": {
                "lags": [1, 2, 3, 7, 14, 21, 30],
                "rolling_windows": [3, 7, 14, 30, 60],
                "rolling_types": ["mean", "std", "median"],
                "expanding_stats": ["mean", "std"],
                "seasonal_features": True
            },
            "Monthly_Shop_Sales_Forecaster": {
                "lags": [1, 2, 3, 6, 12],
                "rolling_windows": [3, 6, 12],
                "rolling_types": ["mean", "std"],
                "expanding_stats": ["mean", "std"],
                "seasonal_features": True
            }
        }
    

    def _apply_semantic_mapping(self, data: pd.DataFrame, model_name: str) -> pd.DataFrame:
        """
        ✅ FIXED: Apply SEMANTIC mapping with proper index handling
        Prevents ValueError from index misalignment
        """
        logger.info(f"🔍 Applying semantic mapping for {model_name}")
        
        # Reset index to ensure clean assignment
        data = data.copy().reset_index(drop=True)
        
        requirements = self.model_requirements.get(model_name, {})
        mapping_rules = requirements.get("column_mapping", {})
        
        applied_mappings = {}
        
        # Process each semantic group
        for semantic_group, target_column in mapping_rules.items():
            if semantic_group not in self.column_semantics:
                continue
                
            group_info = self.column_semantics[semantic_group]
            candidates = group_info.get("candidates", [])
            expected_dtype = group_info.get("expected_dtype")
            
            # If the configured target is a list (e.g., business columns), don't assign a Series to multiple columns
            if isinstance(target_column, list):
                # Ensure listed columns exist and types are sane; no remapping needed
                missing = [col for col in target_column if col not in data.columns]
                if missing:
                    logger.warning(f"⚠️ Missing columns for '{semantic_group}': {missing} (skipping semantic remap)")
                # Optionally enforce dtype expectations for existing columns
                continue
            
            # From here, target_column is a single column name (str)
            best_candidate = self._find_best_column_candidate(data, candidates, expected_dtype)
            
            if best_candidate and best_candidate != target_column:
                # Check for conflicts with ambiguous columns
                if not self._has_column_conflict(target_column, best_candidate, data):
                    # Assign safely
                    data[target_column] = data[best_candidate].copy()
                    applied_mappings[best_candidate] = target_column
                    logger.info(f"   📋 Mapped '{best_candidate}' → '{target_column}' ({semantic_group})")
        
        # SPECIAL HANDLING FOR PROPHET 'y' COLUMN
        if model_name == "Supply_Chain_Prophet_Forecaster":
            self._handle_prophet_special_cases(data, applied_mappings)
        
        logger.info(f"✅ Applied mappings: {applied_mappings}")
        return data

    def _find_best_column_candidate(self, data: pd.DataFrame, candidates: List[str], 
                                  expected_dtype: str) -> Optional[str]:
        """Find the best column candidate with type validation"""
        available_candidates = []
        
        for col in data.columns:
            col_lower = col.lower()
            # Check if column matches any candidate (case-insensitive)
            for candidate in candidates:
                if col_lower == candidate.lower():
                    # Validate data type
                    if self._validate_column_type(data[col], expected_dtype):
                        available_candidates.append(col)
                    break
        
        if not available_candidates:
            return None
        
        # Return the first available candidate (could be enhanced with scoring)
        return available_candidates[0]
    
    def _validate_column_type(self, series: pd.Series, expected_type: str) -> bool:
        """Validate that a column matches the expected data type"""
        if expected_type == "datetime":
            return pd.api.types.is_datetime64_any_dtype(series) or \
                   pd.api.types.is_string_dtype(series)  # Could be converted
        elif expected_type == "numeric":
            return pd.api.types.is_numeric_dtype(series)
        elif expected_type == "categorical":
            return pd.api.types.is_string_dtype(series) or \
                   pd.api.types.is_categorical_dtype(series)
        return True  # No type requirement
    
    def _has_column_conflict(self, target_col: str, source_col: str, data: pd.DataFrame) -> bool:
        """Check for column mapping conflicts"""
        # Special case: prevent mapping to 'y' if 'year' exists and looks like a date component
        if target_col == "y" and source_col.lower() == "year":
            if data[source_col].dtype in [np.int64, np.float64]:
                # Check if values look like years (e.g., 2023, 2024) not revenue
                unique_vals = data[source_col].unique()
                if all(1900 <= val <= 2100 for val in unique_vals if pd.notna(val)):
                    logger.warning(f"⚠️  Conflict: '{source_col}' appears to be year values, not target variable")
                    return True
        return False
    
    def _handle_prophet_special_cases(self, data: pd.DataFrame, applied_mappings: Dict[str, str]):
        """Special handling for Prophet model to avoid 'y' ambiguity"""
        # If 'y' column exists but wasn't mapped, check if it's actually year values
        if 'y' in data.columns and 'y' not in applied_mappings.values():
            if data['y'].dtype in [np.int64, np.float64]:
                unique_vals = data['y'].unique()
                # If values look like years, rename to avoid confusion
                if all(1900 <= val <= 2100 for val in unique_vals if pd.notna(val)):
                    logger.warning("⚠️  'y' column contains year values - renaming to 'year_column'")
                    data['year_column'] = data['y']
                    data.drop('y', axis=1, inplace=True)
    
    def prepare_data_for_model(self, user_data: pd.DataFrame, model_name: str, 
                          forecast_horizon: int = None) -> Optional[pd.DataFrame]:
        """
        Main method with SEMANTIC MAPPING integration
        Now supports DYNAMIC forecast horizons
        """
        logger.info(f"🔄 Preparing data for model: {model_name}")
        
        try:
            requirements = self.model_requirements.get(model_name)
            if not requirements:
                logger.error(f"❌ Unknown model: {model_name}")
                return None
            
            # STEP 1: Apply semantic mapping
            mapped_data = self._apply_semantic_mapping(user_data, model_name)
            
            # STEP 2: Determine optimal forecast horizon if not provided
            if forecast_horizon is None:
                logger.warning("⚠️ Horizon is None, determining optimal horizon from data")
                forecast_horizon = self._determine_optimal_horizon(mapped_data, requirements)
                logger.info(f"📊 Determined optimal horizon: {forecast_horizon} periods")
            else:
                logger.info(f"📅 Using provided forecast horizon: {forecast_horizon} periods")
            
            # STEP 3: Model-specific transformation with horizon
            if requirements["type"] == "prophet":
                return self._prepare_prophet_data(mapped_data, requirements, forecast_horizon)
            elif requirements["type"] == "lightgbm":
                return self._prepare_lightgbm_data(mapped_data, requirements, model_name, forecast_horizon)
            elif requirements["type"] == "lstm":  # ✅ ADD LSTM SUPPORT
                return self._prepare_lstm_data(mapped_data, requirements, model_name, forecast_horizon)
            elif requirements["type"] == "xgboost":
                return self._prepare_xgboost_data(mapped_data, requirements, model_name, forecast_horizon)
            elif requirements["type"] == "catboost":
                return self._prepare_catboost_data(mapped_data, requirements, model_name, forecast_horizon)
            elif requirements["type"] == "sklearn":
                return self._prepare_sklearn_data(mapped_data, requirements, model_name, forecast_horizon)
            else:
                logger.error(f"❌ Unsupported model type: {requirements['type']}")
                return None
                
        except Exception as e:
            logger.error(f"❌ Data preparation failed for {model_name}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None

    def _find_date_column(self, data: pd.DataFrame) -> Optional[str]:
        """Find the date column in dataset"""
        date_patterns = ['date', 'ds', 'workdate', 'timestamp', 'time', 'datetime']
        
        for col in data.columns:
            col_lower = col.lower()
            if any(pattern in col_lower for pattern in date_patterns):
                return col
            
            # Check if column can be parsed as datetime
            try:
                pd.to_datetime(data[col].head(10))
                return col
            except:
                continue
        
        return None



    def _determine_optimal_horizon(self, data: pd.DataFrame, requirements: Dict[str, Any]) -> int:
        """
        Intelligently determine optimal forecast horizon based on data characteristics
        """
        # Default horizons by frequency
        frequency = requirements.get("frequency", "daily")
        horizon_map = {
            "daily": 30,      # 30 days ≈ 1 month
            "weekly": 13,     # 13 weeks ≈ 1 quarter  
            "monthly": 12,    # 12 months = 1 year
            "quarterly": 8,   # 8 quarters = 2 years
            "yearly": 3       # 3 years
        }
        
        base_horizon = horizon_map.get(frequency, 30)
        
        # Adjust based on data length
        if len(data) > 0:
            date_col = self._find_date_column(data)
            if date_col:
                try:
                    dates = pd.to_datetime(data[date_col])
                    data_length_days = (dates.max() - dates.min()).days
                    
                    # Cap horizon at 50% of available history
                    if frequency == "daily":
                        max_reasonable = max(7, int(data_length_days * 0.5))
                        base_horizon = min(base_horizon, max_reasonable)
                    elif frequency == "monthly":
                        data_length_months = data_length_days // 30
                        max_reasonable = max(3, int(data_length_months * 0.5))
                        base_horizon = min(base_horizon, max_reasonable)
                        
                except Exception as e:
                    logger.warning(f"⚠️ Could not adjust horizon based on data length: {e}")
        
        logger.info(f"📊 Determined optimal horizon: {base_horizon} for {frequency} data")
        return base_horizon


    def _prepare_lightgbm_data(self, user_data: pd.DataFrame, requirements: Dict[str, Any],
                            model_name: str, forecast_horizon: int) -> pd.DataFrame:
        """
        Prepare data for LightGBM models with comprehensive feature engineering
        """
        logger.info(f"📊 Preparing LightGBM data for {model_name} (horizon: {forecast_horizon})")
        logger.info(f"   📥 Input data shape: {user_data.shape}")
        logger.info(f"   📥 Input data columns: {list(user_data.columns)[:10]}...")
        logger.info(f"   📥 Input data memory: {user_data.memory_usage(deep=True).sum() / 1024:.2f} KB")
        
        # ✅ CRITICAL: Use actual uploaded data, not cached/default
        data = user_data.copy()
        logger.info(f"   ✅ Using uploaded dataset with {len(data)} rows and {len(data.columns)} columns")
        
        # Find date and target columns
        date_col = self._find_date_column(data)
        target_col = self._find_target_candidate(data, requirements, model_name)
        
        logger.info(f"   📅 Detected date column: {date_col}")
        logger.info(f"   🎯 Detected target column: {target_col}")
        
        if not date_col:
            logger.error("❌ Could not find date column for LightGBM feature engineering")
            return data
        
        if not target_col:
            logger.warning("⚠️ Could not find target column, proceeding with available features")
            target_col = None
        else:
            # ✅ Log actual target values from uploaded dataset
            if target_col in data.columns:
                target_stats = data[target_col].describe()
                logger.info(f"   📊 Target '{target_col}' statistics from uploaded data:")
                logger.info(f"      Count: {target_stats.get('count', 'N/A')}")
                logger.info(f"      Mean: {target_stats.get('mean', 'N/A'):.2f}")
                logger.info(f"      Std: {target_stats.get('std', 'N/A'):.2f}")
                logger.info(f"      Min: {target_stats.get('min', 'N/A'):.2f}")
                logger.info(f"      Max: {target_stats.get('max', 'N/A'):.2f}")
        
        # Convert date column to datetime
        if date_col in data.columns:
            data[date_col] = pd.to_datetime(data[date_col], errors='coerce')
            data = data.dropna(subset=[date_col])
        
        # ✅ STEP 0: Limit historical data to what's needed (before feature engineering)
        frequency = requirements.get("frequency", "daily")
        min_history_needed = self._calculate_min_history_needed(requirements)
        logger.info(f"   📊 Minimum history needed: {min_history_needed} periods")
        data = self._limit_history_to_needed(data, date_col, min_history_needed, frequency)
        
        # ✅ CRITICAL FIX: For daily models, aggregate by date FIRST before feature engineering
        # This ensures lag/rolling features are calculated on daily totals, not per store/item
        if model_name == "Daily_Shop_Sales_Forecaster" and date_col and date_col in data.columns:
            # Check if we have multiple rows per date (multiple stores/items per day)
            # For Daily_Shop_Sales_Forecaster, we need to check if shop_id exists
            # If shop_id exists, aggregate by (date, shop_id); otherwise aggregate by date
            entity_col = None
            for col in ['shop_id', 'store', 'store_id', 'shop']:
                if col in data.columns:
                    entity_col = col
                    break
            
            if entity_col:
                # Aggregate by date and shop_id (one row per shop per day)
                group_cols = [date_col, entity_col]
                date_shop_counts = data.groupby(group_cols).size()
                max_rows_per_date_shop = date_shop_counts.max()
                
                if max_rows_per_date_shop > 1:
                    logger.info(f"   📊 Detected multiple rows per (date, {entity_col}) (max {max_rows_per_date_shop} rows) for Daily_Shop_Sales_Forecaster")
                    logger.info(f"   🔄 Aggregating by ({date_col}, {entity_col}) BEFORE feature engineering...")
                    
                    # Aggregate numeric columns by date and shop_id
                    agg_dict = {date_col: 'first', entity_col: 'first'}  # Keep date and shop_id
                    
                    for col in data.columns:
                        if col in group_cols:
                            continue
                        elif col == target_col:
                            agg_dict[col] = 'sum'  # Sum sales across items for same shop/date
                        elif pd.api.types.is_numeric_dtype(data[col]):
                            agg_dict[col] = 'mean'  # Mean for other numeric features
                        else:
                            agg_dict[col] = 'first'  # Categorical/string columns use first
                    
                    # Aggregate by date and shop_id
                    aggregated = data.groupby(group_cols, as_index=False).agg(agg_dict)
                    data = aggregated
                    logger.info(f"   ✅ Aggregated to {len(data)} rows (one per {date_col}+{entity_col}) before feature engineering")
                    if target_col:
                        logger.info(f"   📊 Example aggregated {target_col} for last row: {data[target_col].iloc[-1]}")
            else:
                # No shop_id, aggregate by date only
                date_counts = data.groupby(date_col).size()
                max_rows_per_date = date_counts.max()
                
                if max_rows_per_date > 1:
                    logger.info(f"   📊 Detected multiple rows per date (max {max_rows_per_date} rows/date) for Daily_Shop_Sales_Forecaster")
                    logger.info(f"   🔄 Aggregating by date BEFORE feature engineering...")
                    
                    # Aggregate numeric columns by date (sum for sales, mean for other numeric features)
                    agg_dict = {date_col: 'first'}  # Keep date
                    
                    for col in data.columns:
                        if col == date_col:
                            continue
                        elif col == target_col:
                            agg_dict[col] = 'sum'  # Sum sales across stores/items
                        elif pd.api.types.is_numeric_dtype(data[col]):
                            # For numeric features, use mean (they'll be recalculated anyway)
                            agg_dict[col] = 'mean'
                        else:
                            agg_dict[col] = 'first'  # Categorical/string columns use first
                    
                    # Aggregate by date
                    aggregated = data.groupby(date_col, as_index=False).agg(agg_dict)
                    
                    # Verify date column is preserved
                    if date_col not in aggregated.columns:
                        logger.error(f"   ❌ Date column '{date_col}' lost during aggregation!")
                        if date_col in aggregated.index.names:
                            aggregated = aggregated.reset_index()
                    
                    data = aggregated
                    logger.info(f"   ✅ Aggregated to {len(data)} rows (one per date) before feature engineering")
                    logger.info(f"   ✅ Date column preserved: {date_col in data.columns}")
                    if target_col:
                        logger.info(f"   📊 Example aggregated {target_col} for last date: {data[target_col].iloc[-1]}")
        
        # Special handling for Monthly_Shop_Sales_Forecaster
        if model_name == "Monthly_Shop_Sales_Forecaster":
            data = self._prepare_monthly_shop_sales_features(data, date_col, target_col, requirements)
        else:
            # Generic LightGBM feature engineering for other models
            if date_col:
                data = self._generate_basic_time_features(data, date_col)
            
            if target_col:
                data = self._generate_time_series_features(data, target_col, model_name)
                data = self._generate_entity_features(data, target_col)
            
            data = self._finalize_features(data, model_name)
        
        # Store horizon and metadata in data attributes for later use
        data.attrs['forecast_horizon'] = forecast_horizon
        data.attrs['model_frequency'] = requirements.get("frequency", "daily")
        data.attrs['date_column'] = date_col  # Store date column name for future generation
        data.attrs['target_column'] = target_col  # Store target column name
        data.attrs['model_name'] = model_name  # Store model name
        
        logger.info(f"✅ LightGBM data prepared: {data.shape}")
        logger.info(f"   Features: {list(data.columns)[:20]}...")  # Show first 20 features
        logger.info(f"   Date column: {date_col}")
        logger.info(f"   Target column: {target_col}")
        logger.info(f"   Frequency: {requirements.get('frequency', 'daily')}")
        
        return data
    
    def _calculate_min_history_needed(self, requirements: Dict[str, Any]) -> int:
        """
        Calculate minimum history needed based on feature requirements
        
        Args:
            requirements: Model requirements dictionary
            
        Returns:
            Minimum number of periods needed for features
        """
        # Get lag features from requirements
        metadata_based = requirements.get("metadata_based", {})
        lag_features = metadata_based.get("lag_features", [1, 3, 6, 12])
        max_lag = max(lag_features) if lag_features else 12
        
        # Get rolling windows from requirements
        rolling_windows = metadata_based.get("rolling_windows", [3, 6, 12])
        max_rolling = max(rolling_windows) if rolling_windows else 12
        
        # Add buffer for stability
        buffer_periods = 3
        
        min_history = max_lag + max_rolling + buffer_periods
        
        logger.debug(f"   Calculated min history: {min_history} (max lag: {max_lag}, max rolling: {max_rolling}, buffer: {buffer_periods})")
        
        return min_history
    
    def _limit_history_to_needed(self, data: pd.DataFrame, date_col: str, 
                                  min_history_needed: int, frequency: str = 'monthly') -> pd.DataFrame:
        """
        Limit historical data to what's needed for feature engineering
        
        Args:
            data: Input DataFrame
            date_col: Date column name
            min_history_needed: Minimum periods needed
            frequency: Data frequency (daily, weekly, monthly)
            
        Returns:
            Filtered DataFrame with only needed history
        """
        if date_col not in data.columns:
            return data
        
        # Sort by date
        data = data.sort_values(date_col).reset_index(drop=True)
        
        # Create period identifier based on frequency
        if frequency == 'monthly':
            data['Period'] = data[date_col].dt.to_period('M')
        elif frequency == 'weekly':
            data['Period'] = data[date_col].dt.to_period('W')
        else:  # daily
            data['Period'] = data[date_col].dt.to_period('D')
        
        unique_periods = data['Period'].nunique()
        logger.info(f"   📅 Data spans {unique_periods} unique periods")
        
        # If we have more periods than needed, keep only recent history
        if unique_periods > min_history_needed:
            logger.info(f"   ⚡ Limiting to last {min_history_needed} periods (from {unique_periods} total)")
            
            # Get the last N unique periods
            last_periods = sorted(data['Period'].unique())[-min_history_needed:]
            
            # Filter data to these periods
            data = data[data['Period'].isin(last_periods)].copy()
            logger.info(f"   ✅ Reduced to {len(data)} rows covering {data['Period'].nunique()} periods")
        else:
            logger.info(f"   ✅ Keeping all {unique_periods} periods (sufficient for features)")
        
        # Remove Period column
        if 'Period' in data.columns:
            data = data.drop('Period', axis=1)
        
        return data
    
    def _prepare_monthly_shop_sales_features(self, data: pd.DataFrame, date_col: str, 
                                        target_col: Optional[str], 
                                        requirements: Dict[str, Any]) -> pd.DataFrame:
        """
        FIXED: Generate ALL required features for Monthly_Shop_Sales_Forecaster
        Missing features were: sales_per_active_day, unique_items, price_to_avg_ratio, 
                            avg_monthly_price, unique_categories
        
        OPTIMIZED: Only processes historical data needed for features (lag/rolling windows)
        Future periods are handled by recursive forecasting in executors
        """
        logger.info("🔧 Generating COMPLETE ALIGNED features for Monthly_Shop_Sales_Forecaster")

        # ✅ STEP 0: Limit historical data to what's needed for feature engineering
        # Calculate minimum history needed based on requirements
        min_history_needed = self._calculate_min_history_needed(requirements)
        logger.info(f"   📊 Minimum history needed: {min_history_needed} periods")
        
        # Convert date to datetime if needed
        if date_col in data.columns:
            if not data[date_col].dtype.name.startswith('datetime'):
                data[date_col] = pd.to_datetime(data[date_col], errors='coerce')
                data = data.dropna(subset=[date_col])
        
        # Limit history BEFORE aggregation for efficiency
        if date_col in data.columns:
            data = self._limit_history_to_needed(data, date_col, min_history_needed, 'monthly')
        
        # Check if data needs aggregation to monthly level
        entity_col = None
        for col in ['shop_id', 'store_id', 'location_id']:
            if col in data.columns:
                entity_col = col
                break
        
        # Aggregate to monthly level if needed (existing logic)
        if date_col in data.columns:
            # Ensure date is datetime
            if not data[date_col].dtype.name.startswith('datetime'):
                data[date_col] = pd.to_datetime(data[date_col])
            
            # Create YearMonth for aggregation check
            if 'YearMonth' not in data.columns:
                data['YearMonth'] = data[date_col].dt.to_period('M')
            
            unique_dates = data[date_col].nunique()
            unique_months = data['YearMonth'].nunique()
            
            rows_per_date = len(data) / unique_dates if unique_dates > 0 else 1
            dates_to_months_ratio = unique_dates / unique_months if unique_months > 0 else 1
            needs_aggregation = rows_per_date > 1.5 or (dates_to_months_ratio > 1.5 and unique_months < unique_dates * 0.5)
            
            if needs_aggregation:
                logger.info(f"   Aggregating data to monthly level")
                
                agg_dict = {}
                if target_col:
                    agg_dict[target_col] = 'sum'
                
                # ✅ FIX: Preserve additional columns for creating missing features
                # Look for price, items, categories columns in original data
                for col in data.columns:
                    col_lower = col.lower()
                    if pd.api.types.is_numeric_dtype(data[col]) and col not in agg_dict:
                        if any(x in col_lower for x in ['price', 'amount', 'value']):
                            agg_dict[col] = 'mean'  # Average price
                        elif any(x in col_lower for x in ['items', 'products', 'sku']):
                            agg_dict[col] = 'sum'  # Total items
                        elif any(x in col_lower for x in ['category', 'categories']):
                            agg_dict[col] = 'nunique'  # Unique categories
                        elif any(x in col_lower for x in ['active', 'days', 'open']):
                            agg_dict[col] = 'sum'  # Active days
                
                if entity_col:
                    group_cols = [entity_col, 'YearMonth']
                else:
                    group_cols = ['YearMonth']
                
                monthly_data = data.groupby(group_cols).agg(agg_dict).reset_index()
                monthly_data[date_col] = monthly_data['YearMonth'].dt.to_timestamp()
                monthly_data = monthly_data.drop('YearMonth', axis=1)
                
                data = monthly_data
                logger.info(f"   Aggregated to {len(data)} monthly records")
                
                # After aggregation, limit history again if needed (should already be limited, but double-check)
                data = self._limit_history_to_needed(data, date_col, min_history_needed, 'monthly')
            
            # Remove YearMonth column if it exists (we'll recreate it later if needed)
            if 'YearMonth' in data.columns:
                data = data.drop('YearMonth', axis=1)
        
        # Sort by entity and date
        if entity_col:
            data = data.sort_values([entity_col, date_col]).reset_index(drop=True)
        else:
            data = data.sort_values(date_col).reset_index(drop=True)
        
        # 1. BASIC TEMPORAL FEATURES
        logger.info("   Generating aligned temporal features...")
        if date_col in data.columns:
            data['month'] = data[date_col].dt.month
            data['quarter'] = (data['month'] - 1) // 3 + 1
            data['year'] = data[date_col].dt.year  # ✅ ADD YEAR
            data['day_of_week'] = data[date_col].dt.dayofweek  # ✅ ADD DAY_OF_WEEK
            
            # Cyclical encoding
            data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
            data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
            
            # Business cycles
            data['is_q4'] = data['quarter'].isin([4]).astype(int)
            data['is_year_end'] = data['month'].isin([11, 12]).astype(int)
            data['is_year_start'] = data['month'].isin([1, 2]).astype(int)
        
        # 2. MONTHLY LAG FEATURES
        if target_col:
            logger.info(f"   Generating monthly lag features for {target_col}...")
            
            monthly_lags = [1, 2, 3, 6, 12]
            
            for lag in monthly_lags:
                col_name = f'monthly_sales_lag_{lag}'
                if entity_col:
                    data[col_name] = data.groupby(entity_col)[target_col].shift(lag)
                else:
                    data[col_name] = data[target_col].shift(lag)
            
            # ✅ ALSO CREATE BASIC LAG FEATURES (sales_lag_1, sales_lag_7)
            # These might be in training schema
            if entity_col:
                data['sales_lag_1'] = data.groupby(entity_col)[target_col].shift(1)
                data['sales_lag_7'] = data.groupby(entity_col)[target_col].shift(7)
            else:
                data['sales_lag_1'] = data[target_col].shift(1)
                data['sales_lag_7'] = data[target_col].shift(7)
        
        # 3. YEAR-OVER-YEAR FEATURES
        if target_col and 'monthly_sales_lag_1' in data.columns and 'monthly_sales_lag_12' in data.columns:
            logger.info("   Generating YoY growth features...")
            data['yoy_growth'] = (data['monthly_sales_lag_1'] / 
                                data['monthly_sales_lag_12'].replace(0, np.nan)) - 1.0
        
        # 4. ROLLING STATISTICS
        if target_col:
            logger.info("   Generating monthly rolling statistics...")
            
            monthly_windows = [3, 6, 7, 12]  # ✅ ADDED 7 for roll_mean_7, roll_std_7
            
            for window in monthly_windows:
                if entity_col:
                    data[f'roll_mean_{window}'] = data.groupby(entity_col)[target_col].transform(
                        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
                    )
                    data[f'roll_std_{window}'] = data.groupby(entity_col)[target_col].transform(
                        lambda x: x.shift(1).rolling(window, min_periods=1).std()
                    )
                else:
                    data[f'roll_mean_{window}'] = data[target_col].rolling(window=window, min_periods=1).mean().shift(1)
                    data[f'roll_std_{window}'] = data[target_col].rolling(window=window, min_periods=1).std().shift(1)
        
        # 5. SHOP-LEVEL STATISTICS
        if entity_col and target_col:
            logger.info(f"   Generating {entity_col}-level statistics...")
            
            data['shop_avg_monthly'] = data.groupby(entity_col)[target_col].transform('mean')
            data['shop_std_monthly'] = data.groupby(entity_col)[target_col].transform('std')
        
        # ✅ CRITICAL: Generate the 7 missing features with REALISTIC values
        logger.info("   Creating missing training features with realistic values...")
        
        # 1. avg_monthly_price - Use actual price data or calculate from sales/quantity
        if 'price' in data.columns:
            if entity_col:
                data['avg_monthly_price'] = data.groupby([entity_col, 'YearMonth'])['price'].transform('mean')
            else:
                data['avg_monthly_price'] = data.groupby('YearMonth')['price'].transform('mean')
            logger.info("   ✅ Created avg_monthly_price from 'price' column using actual data")
        elif target_col and 'quantity' in data.columns:
            # Calculate price from sales/quantity if available
            data['avg_monthly_price'] = (data[target_col] / data['quantity'].replace(0, np.nan)).fillna(0)
            if entity_col:
                data['avg_monthly_price'] = data.groupby([entity_col, 'YearMonth'])['avg_monthly_price'].transform('mean')
            else:
                data['avg_monthly_price'] = data.groupby('YearMonth')['avg_monthly_price'].transform('mean')
            logger.info("   ✅ Created avg_monthly_price from sales/quantity using actual data")
        else:
            # Calculate from target values themselves (e.g., sales/unit estimate)
            if target_col:
                # Use a percentage of target as price estimate (e.g., 10% of sales)
                data['avg_monthly_price'] = data[target_col] * 0.10  # Dynamic based on actual sales
                logger.info(f"   ✅ Created avg_monthly_price dynamically from {target_col} (10% of sales)")
            else:
                data['avg_monthly_price'] = 100.0  # Last resort default
                logger.warning("   ⚠️ Created avg_monthly_price = 100.0 (default - no price or sales data)")
        
        # 2. unique_items - Use actual item count or calculate from data
        if 'item_count' in data.columns or 'items' in data.columns:
            col = 'item_count' if 'item_count' in data.columns else 'items'
            data['unique_items'] = data[col]
            logger.info(f"   ✅ Created unique_items from '{col}' column using actual data")
        elif 'item_id' in data.columns or 'product_id' in data.columns:
            # Count unique items per period
            id_col = 'item_id' if 'item_id' in data.columns else 'product_id'
            if entity_col:
                data['unique_items'] = data.groupby([entity_col, 'YearMonth'])[id_col].transform('nunique')
            else:
                data['unique_items'] = data.groupby('YearMonth')[id_col].transform('nunique')
            logger.info(f"   ✅ Created unique_items from counting unique '{id_col}' using actual data")
        elif target_col:
            # Estimate from target values (e.g., higher sales = more items typically)
            # Use a dynamic estimate based on actual target values
            target_mean = data[target_col].mean() if len(data) > 0 else 1
            data['unique_items'] = (data[target_col] / max(target_mean / 50, 1)).clip(lower=1, upper=1000)
            logger.info(f"   ✅ Created unique_items dynamically estimated from {target_col} values")
        else:
            data['unique_items'] = 50  # Last resort default
            logger.warning("   ⚠️ Created unique_items = 50 (default - no item data available)")
        
        # 3. unique_categories - Use actual categories or default  
        if 'category_count' in data.columns:
            data['unique_categories'] = data['category_count']
            logger.info("   ✅ Created unique_categories from 'category_count'")
        else:
            data['unique_categories'] = 5  # Reasonable default
            logger.warning("   ⚠️ Created unique_categories = 5 (default)")
        
        # 4. seasonal_index - Calculate properly
        if entity_col and target_col:
            monthly_avg = data.groupby([entity_col, 'month'])[target_col].transform('mean')
            overall_avg = data.groupby(entity_col)[target_col].transform('mean')
            data['seasonal_index'] = monthly_avg / overall_avg.replace(0, np.nan)
            logger.info("   ✅ Created seasonal_index from monthly vs overall averages")
        else:
            data['seasonal_index'] = 1.0
            logger.warning("   ⚠️ Created seasonal_index = 1.0 (default)")
        
        # 5. shop_avg_price - Same as monthly price for now
        data['shop_avg_price'] = data['avg_monthly_price']
        logger.debug("   ✅ Created shop_avg_price from avg_monthly_price")
        
        # 6. price_to_avg_ratio - Calculate ratio
        data['price_to_avg_ratio'] = data['avg_monthly_price'] / data['shop_avg_price'].replace(0, np.nan)
        data['price_to_avg_ratio'] = data['price_to_avg_ratio'].fillna(1.0)  # Handle division by zero
        logger.debug("   ✅ Created price_to_avg_ratio")
        
        # 7. sales_per_active_day - Most important feature! Use actual data
        if 'active_days' in data.columns and target_col:
            data['sales_per_active_day'] = data[target_col] / data['active_days'].replace(0, np.nan)
            data['sales_per_active_day'] = data['sales_per_active_day'].fillna(0.0)
            logger.info(f"   ✅ Created sales_per_active_day from active_days column using actual data (range: {data['sales_per_active_day'].min():.2f} to {data['sales_per_active_day'].max():.2f})")
        elif target_col:
            # Calculate from actual dates - count actual days per month
            if date_col in data.columns:
                # Calculate actual days in each month from the data
                data['days_in_month'] = data[date_col].dt.days_in_month
                data['sales_per_active_day'] = data[target_col] / data['days_in_month'].replace(0, np.nan)
                data['sales_per_active_day'] = data['sales_per_active_day'].fillna(0.0)
                data = data.drop('days_in_month', axis=1)  # Temporary column
                logger.info(f"   ✅ Created sales_per_active_day from actual days in month using {target_col} (range: {data['sales_per_active_day'].min():.2f} to {data['sales_per_active_day'].max():.2f})")
            else:
                # Assume 30 active days per month for retail (but use actual target values)
                data['sales_per_active_day'] = data[target_col] / 30
                logger.warning(f"   ⚠️ Created sales_per_active_day = {target_col} / 30 (no date column, range: {data['sales_per_active_day'].min():.2f} to {data['sales_per_active_day'].max():.2f})")
        else:
            data['sales_per_active_day'] = 0.0
            logger.warning("   ⚠️ Created sales_per_active_day = 0.0 (no target column)")
        
        # 7. EXPANDING WINDOW FEATURES
        if target_col and 'monthly_sales_lag_1' in data.columns:
            logger.info("   Generating expanding window features...")
            
            if entity_col:
                data['expanding_mean'] = data.groupby(entity_col)['monthly_sales_lag_1'].transform(
                    lambda x: x.expanding().mean()
                )
                data['expanding_std'] = data.groupby(entity_col)['monthly_sales_lag_1'].transform(
                    lambda x: x.expanding().std()
                )
            else:
                data['expanding_mean'] = data['monthly_sales_lag_1'].expanding().mean()
                data['expanding_std'] = data['monthly_sales_lag_1'].expanding().std()
        
        # 8. TREND AND MOMENTUM
        if 'monthly_sales_lag_1' in data.columns and 'monthly_sales_lag_3' in data.columns:
            data['monthly_trend_3m'] = data['monthly_sales_lag_1'] - data['monthly_sales_lag_3']
        
        if 'monthly_sales_lag_1' in data.columns and 'monthly_sales_lag_2' in data.columns:
            data['sales_momentum'] = data['monthly_sales_lag_1'] - data['monthly_sales_lag_2']
        
        # Fill missing values
        logger.info("   Filling missing values...")
        lag_columns = [col for col in data.columns if any(x in col for x in ['lag_', 'roll_', 'yoy_', 'expanding_'])]
        for col in lag_columns:
            if col in data.columns:
                if entity_col:
                    data[col] = data.groupby(entity_col)[col].transform(lambda x: x.fillna(0))
                else:
                    data[col] = data[col].fillna(0)
        
        # Fill any remaining NaN values
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        data[numeric_cols] = data[numeric_cols].fillna(0)
        
        # Final cleanup
        data = self._finalize_features(data, "Monthly_Shop_Sales_Forecaster")
        
        # Store metadata in attributes for recursive forecasting
        data.attrs['date_column'] = date_col
        data.attrs['target_column'] = target_col
        data.attrs['entity_column'] = entity_col
        
        # ✅ VERIFY we have all 32 features
        expected_features = [
            'shop_id', 'avg_monthly_price', 'unique_items', 'unique_categories', 'quarter',
            'month_sin', 'month_cos', 'is_q4', 'is_year_end', 'is_year_start',
            'monthly_sales_lag_1', 'monthly_sales_lag_2', 'monthly_sales_lag_3', 
            'monthly_sales_lag_6', 'monthly_sales_lag_12', 'yoy_growth', 'roll_mean_3',
            'roll_std_3', 'roll_mean_6', 'roll_std_6', 'roll_mean_12', 'roll_std_12',
            'seasonal_index', 'shop_avg_monthly', 'shop_std_monthly', 'shop_avg_price',
            'monthly_trend_3m', 'sales_momentum', 'price_to_avg_ratio', 
            'sales_per_active_day', 'expanding_mean', 'expanding_std'
        ]
        
        missing = [f for f in expected_features if f not in data.columns]
        if missing:
            logger.error(f"❌ STILL MISSING: {missing}")
            # Create any remaining missing features
            for feature in missing:
                data[feature] = 0.0
                logger.warning(f"   ⚠️ Created {feature} with default 0.0")
        
        logger.info(f"✅ FINAL: Generated {len(data.columns)} features")
        logger.info(f"🎯 Expected: 32 features, Got: {len([f for f in expected_features if f in data.columns])}")
        logger.info(f"🔍 Final features: {sorted(list(data.columns))}")
        
        return data
    

    def _prepare_lstm_data(self, user_data: pd.DataFrame, requirements: Dict[str, Any],
                      model_name: str, forecast_horizon: int) -> pd.DataFrame:
        """
        SIMPLIFIED LSTM data preparation - without metadata_based dependency
        """
        logger.info(f"📊 Preparing LSTM data for {model_name} (horizon: {forecast_horizon})")
        
        data = user_data.copy()
        
        # Basic validation
        required_cols = requirements.get("required_columns", [])
        missing_cols = [col for col in required_cols if col not in data.columns]
        
        if missing_cols:
            logger.error(f"❌ Missing required columns for LSTM: {missing_cols}")
            return None
        
        # ✅ SIMPLIFIED: Extract basic date features
        if 'WorkDate' in data.columns:
            data['WorkDate'] = pd.to_datetime(data['WorkDate'])
            data['year'] = data['WorkDate'].dt.year
            data['month'] = data['WorkDate'].dt.month  
            data['day'] = data['WorkDate'].dt.day
            data['dayofweek'] = data['WorkDate'].dt.dayofweek
            data['quarter'] = data['WorkDate'].dt.quarter
        
        # ✅ FIX: Use One-Hot Encoding (OHE) for categorical features instead of Label Encoding
        # The trained model expects OHE, which creates multiple binary columns per categorical feature
        categorical_cols = ['Customer', 'Location', 'BusinessType']
        for col in categorical_cols:
            if col in data.columns:
                # One-Hot Encoding: creates one binary column per unique category
                ohe_cols = pd.get_dummies(data[col], prefix=col, dtype=int)
                # Drop original categorical column
                data = data.drop(col, axis=1)
                # Add OHE columns
                data = pd.concat([data, ohe_cols], axis=1)
                logger.info(f"   One-Hot Encoded {col}: {len(ohe_cols.columns)} columns created ({ohe_cols.columns.tolist()})")
        
        # Drop WorkDate if it exists (keep only numeric features)
        if 'WorkDate' in data.columns:
            data = data.drop('WorkDate', axis=1)
        
        # Ensure all remaining columns are numeric
        for col in data.columns:
            if not pd.api.types.is_numeric_dtype(data[col]):
                try:
                    data[col] = pd.to_numeric(data[col], errors='coerce')
                    data[col] = data[col].fillna(0)
                except Exception as e:
                    logger.warning(f"   Could not convert {col} to numeric: {e}")
        
        # Store metadata
        data.attrs['forecast_horizon'] = forecast_horizon
        data.attrs['model_frequency'] = requirements.get("frequency", "daily")
        data.attrs['preprocessing_required'] = True
        data.attrs['model_type'] = 'lstm'
        
        logger.info(f"✅ LSTM data prepared: {data.shape}")
        logger.info(f"   Features: {data.columns.tolist()}")
        
        return data

    def _prepare_xgboost_data(self, user_data: pd.DataFrame, requirements: Dict[str, Any],
                         model_name: str, forecast_horizon: int) -> pd.DataFrame:
        """
        Prepare data for XGBoost models - Based on actual metadata requirements
        Requires MONTHLY AGGREGATION with lag features exactly as specified
        """
        logger.info(f"📊 Preparing XGBoost data for {model_name} (horizon: {forecast_horizon})")
        
        data = user_data.copy()
        
        # Apply semantic mapping
        mapped_data = self._apply_semantic_mapping(data, model_name)
        
        # Validate required columns
        required_cols = requirements["required_columns"]
        missing_cols = [col for col in required_cols if col not in mapped_data.columns]
        if missing_cols:
            logger.error(f"❌ Missing required columns for XGBoost: {missing_cols}")
            return None
        
        # Convert date column
        date_col = 'WorkDate'
        mapped_data[date_col] = pd.to_datetime(mapped_data[date_col])
        
        # ✅ STEP 0: Calculate minimum history needed and limit before aggregation
        min_history_needed = self._calculate_min_history_needed(requirements)
        logger.info(f"   📊 Minimum history needed: {min_history_needed} periods")
        
        # Limit history BEFORE aggregation for efficiency
        frequency = requirements.get("frequency", "monthly")
        mapped_data = self._limit_history_to_needed(mapped_data, date_col, min_history_needed, frequency)

        # ✅ STEP 1: AGGREGATE TO MONTHLY LEVEL (EXACTLY as per metadata)
        mapped_data['YearMonth'] = mapped_data[date_col].dt.to_period('M')
        
        # Aggregation methods from metadata
        agg_dict = {
            'NumberOfPieces': 'sum',
            'TotalRevenue': 'sum'
        }
        
        # Group by Customer + Location + BusinessType + YearMonth (as per metadata)
        monthly_data = mapped_data.groupby(
            ['Customer', 'Location', 'BusinessType', 'YearMonth']
        ).agg(agg_dict).reset_index()
        
        # Convert YearMonth back to datetime
        monthly_data['WorkDate'] = monthly_data['YearMonth'].dt.to_timestamp()
        monthly_data = monthly_data.drop('YearMonth', axis=1)
        
        # Sort by Customer, Location, BusinessType, and Date (important for lags)
        monthly_data = monthly_data.sort_values(
            ['Customer', 'Location', 'BusinessType', 'WorkDate']
        ).reset_index(drop=True)
        
        logger.info(f"   Aggregated to monthly: {len(mapped_data)} rows → {len(monthly_data)} rows")
        
        # ✅ STEP 2: EXTRACT TIME FEATURES (as per metadata)
        monthly_data['month'] = monthly_data['WorkDate'].dt.month
        monthly_data['quarter'] = monthly_data['WorkDate'].dt.quarter  
        monthly_data['year'] = monthly_data['WorkDate'].dt.year
        
        # ✅ STEP 3: CREATE LAG FEATURES (EXACTLY as specified in metadata: 1, 3, 6 months)
        target_col = 'NumberOfPieces'
        
        for lag in [1, 3, 6]:  # Exactly as per metadata
            lag_col = f'lag_{lag}'
            monthly_data[lag_col] = monthly_data.groupby(
                ['Customer', 'Location', 'BusinessType']
            )[target_col].shift(lag)
        
        # ✅ STEP 4: CREATE ROLLING STATISTICS (EXACTLY as per metadata: windows 3, 6, 12)
        for window in [3, 6, 12]:  # Exactly as per metadata
            # Rolling mean
            roll_mean_col = f'roll_mean_{window}'
            monthly_data[roll_mean_col] = monthly_data.groupby(
                ['Customer', 'Location', 'BusinessType']
            )[target_col].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean().shift(1)
            )
            
            # Rolling std
            roll_std_col = f'roll_std_{window}'
            monthly_data[roll_std_col] = monthly_data.groupby(
                ['Customer', 'Location', 'BusinessType']  
            )[target_col].transform(
                lambda x: x.rolling(window=window, min_periods=1).std().shift(1)
            )
        
        # ✅ STEP 5: FILL MISSING VALUES (from lags and rolling stats)
        numeric_cols = monthly_data.select_dtypes(include=[np.number]).columns
        monthly_data[numeric_cols] = monthly_data[numeric_cols].fillna(0)
        
        # ✅ STEP 6: DROP DATE COLUMN (keep only features for prediction)
        monthly_data = monthly_data.drop('WorkDate', axis=1)
        
        # Store metadata
        monthly_data.attrs['forecast_horizon'] = forecast_horizon
        monthly_data.attrs['model_frequency'] = 'monthly'
        monthly_data.attrs['preprocessing_required'] = True
        monthly_data.attrs['model_type'] = 'xgboost'
        monthly_data.attrs['original_columns'] = user_data.columns.tolist()
        
        logger.info(f"✅ XGBoost data prepared: {monthly_data.shape}")
        logger.info(f"   Features: {monthly_data.columns.tolist()}")
        logger.info(f"   Lag features created: lag_1, lag_3, lag_6")
        logger.info(f"   Rolling features created: 3, 6, 12 month windows")
        
        return monthly_data

    def _prepare_catboost_data(self, user_data: pd.DataFrame, requirements: Dict[str, Any],
                              model_name: str, forecast_horizon: int) -> pd.DataFrame:
        """Prepare data for CatBoost models - optimized for categorical feature handling"""
        logger.info(f"📊 Preparing CatBoost data for {model_name} (horizon: {forecast_horizon})")
        
        # For Monthly_Shop_Sales_Forecaster_CatBoost, use monthly shop sales features
        if model_name == "Monthly_Shop_Sales_Forecaster_CatBoost":
            data = user_data.copy()
            
            # Find date and target columns
            date_col = self._find_date_column(data)
            target_col = self._find_target_candidate(data, requirements, model_name)
            
            if not date_col:
                logger.error("❌ Could not find date column for CatBoost feature engineering")
                return data
            
            # Use the same feature engineering as LightGBM monthly
            processed = self._prepare_monthly_shop_sales_features(data, date_col, target_col, requirements)
            
            # Store CatBoost-specific metadata
            processed.attrs['forecast_horizon'] = forecast_horizon
            processed.attrs['model_frequency'] = 'monthly'
            processed.attrs['preprocessing_required'] = True
            processed.attrs['model_type'] = 'catboost'
            processed.attrs['categorical_features'] = ['shop_id', 'quarter', 'is_q4', 'is_year_end', 'is_year_start']
            
            logger.info(f"✅ CatBoost data prepared: {processed.shape}")
            return processed
        else:
            # Generic CatBoost preparation - use LightGBM as base
            return self._prepare_lightgbm_data(user_data, requirements, model_name, forecast_horizon)

    def _prepare_sklearn_data(self, user_data: pd.DataFrame, requirements: Dict[str, Any],
                             model_name: str, forecast_horizon: int) -> pd.DataFrame:
        """Prepare data for sklearn models"""
        if model_name == "Superstore_Weekly_Sales_Forecaster":
            return self._prepare_superstore_weekly_features(user_data, requirements, forecast_horizon)
        else:
            # Generic sklearn preparation
            return self._prepare_lightgbm_data(user_data, requirements, model_name, forecast_horizon)

    def _prepare_superstore_weekly_features(self, user_data: pd.DataFrame, requirements: Dict[str, Any],
                                          forecast_horizon: int) -> pd.DataFrame:
        """
        Prepare Superstore weekly sales data with comprehensive feature engineering
        Specifically designed for HistGradientBoostingRegressor model
        """
        logger.info(f"📊 Preparing Superstore weekly data for HistGradientBoosting (horizon: {forecast_horizon})")
        
        data = user_data.copy()
        
        # STEP 1: Apply semantic mapping first
        mapped_data = self._apply_semantic_mapping(data, "Superstore_Weekly_Sales_Forecaster")

        # STEP 2: Basic data validation
        required_cols = ["Category", "Region", "Segment", "Order Date", "Sales"]
        missing_cols = [col for col in required_cols if col not in mapped_data.columns]
        if missing_cols:
            logger.error(f"❌ Missing required columns for Superstore: {missing_cols}")
            return None

        # ✅ STEP 0: Calculate minimum history needed and limit before processing
        min_history_needed = self._calculate_min_history_needed(requirements)
        logger.info(f"   📊 Minimum history needed: {min_history_needed} periods")
        
        # Parse dates first
        mapped_data['Order Date'] = pd.to_datetime(mapped_data['Order Date'])
        
        # Limit history BEFORE aggregation for efficiency
        mapped_data = self._limit_history_to_needed(mapped_data, "Order Date", min_history_needed, 'weekly')

        # STEP 3: Parse dates and create weekly aggregation
        logger.info("   Creating weekly aggregation...")
        
        # Extract time features before aggregation
        mapped_data['Year'] = mapped_data['Order Date'].dt.year
        mapped_data['Month'] = mapped_data['Order Date'].dt.month
        mapped_data['Week'] = mapped_data['Order Date'].dt.isocalendar().week
        mapped_data['Quarter'] = mapped_data['Order Date'].dt.quarter
        mapped_data['DayOfWeek'] = mapped_data['Order Date'].dt.dayofweek
        mapped_data['DayOfYear'] = mapped_data['Order Date'].dt.dayofyear
        
        # Create weekly identifier
        mapped_data['Year_Week'] = mapped_data['Year'].astype(str) + '_W' + mapped_data['Week'].astype(str).str.zfill(2)
        
        # Create unique entity identifier
        mapped_data['Cat_Reg_Seg'] = (mapped_data['Category'] + '_' +
                                     mapped_data['Region'] + '_' +
                                     mapped_data['Segment'])
        
        # STEP 4: Weekly aggregation (as per training)
        weekly_agg = mapped_data.groupby(['Year_Week', 'Category', 'Region', 'Segment', 'Year', 'Week', 'Quarter']).agg({
            'Sales': 'sum',
            'Profit': 'sum',
            'Quantity': 'sum',
            'Discount': 'mean',
            'Order Date': 'first'
        }).reset_index()
        
        weekly_agg = weekly_agg.rename(columns={'Order Date': 'Week_Start_Date'})
        weekly_agg = weekly_agg.sort_values('Week_Start_Date').reset_index(drop=True)
        
        # Recreate entity identifier after aggregation
        weekly_agg['Cat_Reg_Seg'] = (weekly_agg['Category'] + '_' +
                                    weekly_agg['Region'] + '_' +
                                    weekly_agg['Segment'])
        
        logger.info(f"   Weekly aggregation: {len(mapped_data)} daily → {len(weekly_agg)} weekly records")
        
        # STEP 5: Comprehensive feature engineering
        logger.info("   Engineering weekly features...")
        
        # 5.1 Cyclical encoding for weekly seasonality
        weekly_agg['Week_sin'] = np.sin(2 * np.pi * weekly_agg['Week'] / 52)
        weekly_agg['Week_cos'] = np.cos(2 * np.pi * weekly_agg['Week'] / 52)
        weekly_agg['Month_sin'] = np.sin(2 * np.pi * weekly_agg['Month'] / 12)
        weekly_agg['Month_cos'] = np.cos(2 * np.pi * weekly_agg['Month'] / 12)
        
        # 5.2 Seasonal indicators
        weekly_agg['is_q4'] = (weekly_agg['Quarter'] == 4).astype(int)
        weekly_agg['is_year_end'] = weekly_agg['Month'].isin([11, 12]).astype(int)
        
        # 5.3 Derived business metrics
        weekly_agg['profit_margin'] = weekly_agg['Profit'] / (weekly_agg['Sales'] + 1)
        weekly_agg['avg_discount'] = weekly_agg['Discount']
        weekly_agg['sales_per_quantity'] = weekly_agg['Sales'] / (weekly_agg['Quantity'] + 1)
        
        # 5.4 Weekly lag features (as per training: 1, 2, 4, 8, 13, 52 weeks)
        logger.info("   Creating weekly lag features...")
        weekly_lags = [1, 2, 4, 8, 13, 52]
        
        for lag in weekly_lags:
            weekly_agg[f'sales_lag_{lag}'] = weekly_agg.groupby('Cat_Reg_Seg')['Sales'].shift(lag)
        
        # 5.5 Rolling statistics (as per training: 4, 8, 13, 26 weeks)
        logger.info("   Creating rolling statistics...")
        weekly_windows = [4, 8, 13, 26]  # 1 month, 2 months, quarter, half year
        
        for window in weekly_windows:
            weekly_agg[f'roll_mean_{window}'] = weekly_agg.groupby('Cat_Reg_Seg')['Sales'].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            ).shift(1)
            weekly_agg[f'roll_std_{window}'] = weekly_agg.groupby('Cat_Reg_Seg')['Sales'].transform(
                lambda x: x.rolling(window, min_periods=1).std()
            ).shift(1)
        
        # 5.6 Category-level features
        weekly_agg['category_avg_sales'] = weekly_agg.groupby('Category')['Sales'].transform('mean')
        weekly_agg['category_std_sales'] = weekly_agg.groupby('Category')['Sales'].transform('std')
        
        # 5.7 Region-level features
        weekly_agg['region_avg_sales'] = weekly_agg.groupby('Region')['Sales'].transform('mean')
        weekly_agg['region_std_sales'] = weekly_agg.groupby('Region')['Sales'].transform('std')
        
        # 5.8 Segment-level features
        weekly_agg['segment_avg_sales'] = weekly_agg.groupby('Segment')['Sales'].transform('mean')
        
        # 5.9 Combination entity features
        weekly_agg['cat_reg_seg_avg'] = weekly_agg.groupby('Cat_Reg_Seg')['Sales'].transform('mean')
        weekly_agg['cat_reg_seg_std'] = weekly_agg.groupby('Cat_Reg_Seg')['Sales'].transform('std')
        
        # 5.10 Expanding statistics
        weekly_agg['expanding_mean'] = weekly_agg.groupby('Cat_Reg_Seg')['Sales'].transform(
            lambda x: x.expanding().mean()
        ).shift(1)
        weekly_agg['expanding_std'] = weekly_agg.groupby('Cat_Reg_Seg')['Sales'].transform(
            lambda x: x.expanding().std()
        ).shift(1)
        
        # 5.11 Seasonal index (historical average for each week)
        weekly_agg['seasonal_index'] = weekly_agg.groupby(['Cat_Reg_Seg', 'Week'])['Sales'].transform('mean')
        
        # 5.12 Growth features
        weekly_agg['yoy_growth'] = weekly_agg.groupby('Cat_Reg_Seg')['Sales'].pct_change(52)
        weekly_agg['wow_growth'] = weekly_agg.groupby('Cat_Reg_Seg')['Sales'].pct_change(1)
        
        # STEP 6: Handle categorical encoding for sklearn
        logger.info("   Encoding categorical features...")
        
        # For sklearn models, we need to encode categorical features
        categorical_cols = ['Category', 'Region', 'Segment']
        
        for col in categorical_cols:
            if col in weekly_agg.columns:
                # Use one-hot encoding for sklearn models
                ohe_cols = pd.get_dummies(weekly_agg[col], prefix=col, dtype=int)
                weekly_agg = pd.concat([weekly_agg, ohe_cols], axis=1)
                weekly_agg = weekly_agg.drop(col, axis=1)
                logger.info(f"   One-Hot Encoded {col}: {len(ohe_cols.columns)} columns")
        
        # STEP 7: Final cleanup
        logger.info("   Final data cleanup...")
        
        # Drop identifier columns that won't be used in prediction
        columns_to_drop = ['Year_Week', 'Cat_Reg_Seg', 'Week_Start_Date']
        for col in columns_to_drop:
            if col in weekly_agg.columns:
                weekly_agg = weekly_agg.drop(col, axis=1)
        
        # Fill NaN values from lag features
        numeric_cols = weekly_agg.select_dtypes(include=[np.number]).columns
        weekly_agg[numeric_cols] = weekly_agg[numeric_cols].fillna(0)
        
        # Replace infinities
        weekly_agg = weekly_agg.replace([np.inf, -np.inf], 0)
        
        # STEP 8: Store metadata
        weekly_agg.attrs['forecast_horizon'] = forecast_horizon
        weekly_agg.attrs['model_frequency'] = 'weekly'
        weekly_agg.attrs['preprocessing_required'] = True
        weekly_agg.attrs['model_type'] = 'sklearn'
        weekly_agg.attrs['model_subtype'] = 'hist_gradient_boosting'
        weekly_agg.attrs['original_columns'] = user_data.columns.tolist()
        
        logger.info(f"✅ Superstore weekly data prepared: {weekly_agg.shape}")
        logger.info(f"   Final features: {len(weekly_agg.columns)}")
        logger.info(f"   Feature examples: {list(weekly_agg.columns)[:15]}...")
        
        return weekly_agg

    def _find_target_candidate(self, data: pd.DataFrame, requirements: Dict, model_name: str = None) -> str:
        """
        Find the target column in the dataset based on requirements, model name, and data patterns
        
        Args:
            data: Preprocessed DataFrame
            requirements: Model requirements from _load_model_requirements
            model_name: Name of the model (for context-aware target selection)
            
        Returns:
            Target column name
        """
        logger.info("🎯 Finding target candidate column")
        logger.info(f"   Model: {model_name}")
        
        # 1. Try requirements first
        target_from_req = requirements.get("target_column")
        if target_from_req and target_from_req in data.columns:
            logger.info(f"✅ Using target from requirements: {target_from_req}")
            return target_from_req
        
        # 2. Try column mapping from requirements
        column_mapping = requirements.get("column_mapping", {})
        target_from_mapping = column_mapping.get("target_columns")
        if target_from_mapping and target_from_mapping in data.columns:
            logger.info(f"✅ Using target from mapping: {target_from_mapping}")
            return target_from_mapping
        
        # 3. Model-based explicit target mapping (context-aware selection)
        if model_name:
            target_by_model = self._get_target_by_model_context(model_name, data)
            if target_by_model:
                logger.info(f"✅ Using model-context target: {target_by_model}")
                return target_by_model
        
        # 4. Auto-detect from common target names with business-relevant prioritization
        # Always prioritize business-relevant targets (revenue/sales) over operational metrics
        # unless explicitly a quantity/pieces model
        
        # Check if this is explicitly a quantity/pieces forecasting scenario
        is_quantity_explicit = model_name and (
            'numberofpieces' in model_name.lower() or 
            'pieces' in model_name.lower() and 'revenue' not in model_name.lower() and 'sales' not in model_name.lower()
        )
        
        if is_quantity_explicit:
            # For explicitly quantity/pieces models: prioritize quantity columns
            logger.info("   📦 Detected explicit quantity/pieces forecasting context - prioritizing quantity columns")
            quantity_priority_targets = [
                'numberofpieces', 'number_of_pieces', 'pieces',
                'quantity', 'qty', 'order_count', 'ordercount',
                'item_cnt_day', 'item_cnt', 'cnt_day', 'count', 'cnt',
                'y', 'target'  # Generic fallbacks only
            ]
            
            for target in quantity_priority_targets:
                if target in data.columns:
                    logger.info(f"✅ Auto-detected target (quantity context): {target}")
                    return target
                # Also check case-insensitive
                if target.lower() in [col.lower() for col in data.columns]:
                    matching_col = [col for col in data.columns if col.lower() == target.lower()][0]
                    logger.info(f"✅ Auto-detected target (quantity context, case-insensitive): {matching_col}")
                    return matching_col
        else:
            # ✅ DEFAULT: Prioritize business-relevant targets (revenue/sales) over quantity
            # This is the default behavior as revenue/sales are more important for business decisions
            logger.info("   📊 Prioritizing business-relevant targets (revenue/sales) over operational metrics")
            business_priority_targets = [
                'totalrevenue', 'total_revenue', 'total revenue',  # Most specific - highest priority
                'revenue', 'total_sales', 'total sales',
                'sales', 'sales_amount', 'sales_amounts',
                'demand', 'orders', 'value', 'amount',
                'y', 'target'  # Generic fallbacks
            ]
            
            for target in business_priority_targets:
                if target in data.columns:
                    logger.info(f"✅ Auto-detected target (business-relevant priority): {target}")
                    return target
                # Also check case-insensitive
                if target.lower() in [col.lower() for col in data.columns]:
                    matching_col = [col for col in data.columns if col.lower() == target.lower()][0]
                    logger.info(f"✅ Auto-detected target (business-relevant priority, case-insensitive): {matching_col}")
                    return matching_col
            
            # Only check quantity/pieces if no business-relevant targets found
            logger.info("   📦 No business-relevant targets found - checking operational metrics")
            quantity_priority_targets = [
                'numberofpieces', 'number_of_pieces', 'pieces',
                'quantity', 'qty', 'order_count', 'ordercount',
                'item_cnt_day', 'item_cnt', 'cnt_day', 'count', 'cnt',
                'volume'  # Volume is less business-critical
            ]
            
            for target in quantity_priority_targets:
                if target in data.columns:
                    logger.info(f"✅ Auto-detected target (operational fallback): {target}")
                    return target
                # Also check case-insensitive
                if target.lower() in [col.lower() for col in data.columns]:
                    matching_col = [col for col in data.columns if col.lower() == target.lower()][0]
                    logger.info(f"✅ Auto-detected target (operational fallback, case-insensitive): {matching_col}")
                    return matching_col
        
        # 5. Fallback: General auto-detection with business-relevant priority
        # Prioritize business-relevant targets over operational metrics
        common_targets_business = ['totalrevenue', 'total_revenue', 'revenue', 'sales', 'total_sales', 
                                  'demand', 'orders', 'value', 'amount', 'y', 'target']
        common_targets_operational = ['numberofpieces', 'quantity', 'qty', 'ordercount',
                                     'item_cnt_day', 'item_cnt', 'cnt_day', 'count', 'cnt', 'total']
        
        # First try business-relevant
        common_targets = common_targets_business + common_targets_operational
        
        for target in common_targets:
            if target in data.columns:
                logger.info(f"✅ Auto-detected target (fallback): {target}")
                return target
            # Also check case-insensitive
            if target.lower() in [col.lower() for col in data.columns]:
                matching_col = [col for col in data.columns if col.lower() == target.lower()][0]
                logger.info(f"✅ Auto-detected target (fallback, case-insensitive): {matching_col}")
                return matching_col
        
        # 6. Check for partial matches (e.g., 'cnt' in 'item_cnt_day') - PRIORITIZE THIS
        numeric_cols = data.select_dtypes(include=['number']).columns.tolist()
        target_indicators = ['cnt', 'count', 'qty', 'quantity', 'sales', 'revenue', 
                           'demand', 'orders', 'amount', 'total', 'value']
        
        # First, check for columns with target indicators (prioritize these)
        candidates_with_indicators = []
        for col in numeric_cols:
            col_lower = col.lower()
            # Skip actual ID columns (ending with '_id' or just 'id'), date columns, and block/num columns
            is_id_column = col_lower.endswith('_id') or col_lower == 'id'
            is_date_column = any(skip in col_lower for skip in ['date', 'time', 'timestamp'])
            is_block_column = 'block' in col_lower or col_lower.endswith('_num')
            
            if is_id_column or is_date_column or is_block_column:
                continue
            
            # Check if column name contains target indicators
            for indicator in target_indicators:
                if indicator in col_lower:
                    candidates_with_indicators.append((col, indicator))
                    break
        
        # Sort by indicator priority (cnt, count, qty are highest priority)
        indicator_priority = {'cnt': 1, 'count': 2, 'qty': 3, 'quantity': 4, 
                            'sales': 5, 'revenue': 6, 'demand': 7, 'orders': 8,
                            'amount': 9, 'total': 10, 'value': 11}
        if candidates_with_indicators:
            candidates_with_indicators.sort(key=lambda x: indicator_priority.get(x[1], 99))
            selected_col = candidates_with_indicators[0][0]
            logger.info(f"✅ Auto-detected target by pattern: {selected_col} (contains '{candidates_with_indicators[0][1]}')")
            return selected_col
        
        # 7. Use first numeric column as fallback (excluding IDs and dates)
        if len(numeric_cols) > 0:
            # Filter out actual ID columns (ending with '_id' or just 'id'), date columns, and block/num columns
            filtered_cols = []
            for col in numeric_cols:
                col_lower = col.lower()
                is_id_column = col_lower.endswith('_id') or col_lower == 'id'
                is_date_column = any(skip in col_lower for skip in ['date', 'time', 'timestamp'])
                is_block_column = 'block' in col_lower or col_lower.endswith('_num')
                
                if not (is_id_column or is_date_column or is_block_column):
                    filtered_cols.append(col)
            
            if filtered_cols:
                fallback = filtered_cols[0]
                logger.warning(f"⚠️ Using first numeric column as target (no pattern match): {fallback}")
                return fallback
            # If all columns are IDs/dates, use first numeric anyway
            fallback = numeric_cols[0]
            logger.warning(f"⚠️ Using first numeric column as target (all others filtered): {fallback}")
            return fallback
        
        # 8. Ultimate fallback
        logger.error("❌ No target column found!")
        return "y"  # Prophet default
    
    def _get_target_by_model_context(self, model_name: str, data: pd.DataFrame) -> Optional[str]:
        """
        Get target column based on explicit model name mapping and business context
        
        Args:
            model_name: Name of the model
            data: DataFrame to search for target columns
            
        Returns:
            Target column name if found, None otherwise
        """
        # Explicit model-to-target mappings based on business context
        model_target_mapping = {
            # Sales/Revenue forecasting models - prioritize revenue
            "Monthly_Shop_Sales_Forecaster": ["sales", "totalrevenue", "revenue", "monthly_sales"],
            "Daily_Shop_Sales_Forecaster": ["sales", "totalrevenue", "revenue", "daily_sales"],
            "Monthly_Shop_Sales_Forecaster_CatBoost": ["sales", "monthly_sales", "totalrevenue", "revenue"],
            "Superstore_Weekly_Sales_Forecaster": ["Sales", "sales", "totalrevenue", "revenue"],
            "Supply_Chain_Prophet_Forecaster": ["y", "sales", "revenue", "totalrevenue"],
            
            # Quantity/Pieces forecasting models - prioritize quantity/pieces
            "XGBoost Multi-Location NumberOfPieces Forecaster": ["NumberOfPieces", "numberofpieces", "pieces"],
            
            # Generic revenue/sales models
            "prophet_forecaster": ["y", "sales", "revenue", "totalrevenue"],
            "sales_forecaster": ["sales", "totalrevenue", "revenue"],
            "revenue_forecaster": ["totalrevenue", "revenue", "total_revenue"],
        }
        
        if not model_name:
            return None
        
        # Get target candidates for this model
        target_candidates = model_target_mapping.get(model_name, [])
        
        # Try each candidate in order of priority
        for candidate in target_candidates:
            if candidate in data.columns:
                logger.info(f"   ✅ Found explicit target mapping for {model_name}: {candidate}")
                return candidate
            # Also check case-insensitive
            matching_cols = [col for col in data.columns if col.lower() == candidate.lower()]
            if matching_cols:
                logger.info(f"   ✅ Found explicit target mapping for {model_name} (case-insensitive): {matching_cols[0]}")
                return matching_cols[0]
        
        return None
    
    def _is_sales_forecasting_context(self, model_name: Optional[str], requirements: Dict, data: pd.DataFrame) -> bool:
        """
        Determine if this is a sales/revenue forecasting context
        
        Args:
            model_name: Name of the model
            requirements: Model requirements
            data: DataFrame to check for revenue-related columns
            
        Returns:
            True if this is a sales/revenue forecasting context, False otherwise
        """
        # Check model name for sales/revenue keywords
        if model_name:
            model_lower = model_name.lower()
            if any(keyword in model_lower for keyword in ['sales', 'revenue', 'shop', 'store', 'superstore']):
                # But exclude quantity/pieces models
                if 'numberofpieces' in model_lower or 'pieces' in model_lower:
                    return False
                return True
        
        # Check requirements for target column hint
        target_from_req = requirements.get("target_column", "").lower()
        if any(keyword in target_from_req for keyword in ['sales', 'revenue', 'totalrevenue']):
            return True
        
        # Check if data has revenue-related columns (strong signal)
        data_columns_lower = [col.lower() for col in data.columns]
        has_revenue = any(keyword in col for col in data_columns_lower 
                         for keyword in ['totalrevenue', 'total_revenue', 'revenue'])
        has_sales = any(keyword in col for col in data_columns_lower 
                       for keyword in ['sales', 'total_sales'])
        
        # If both revenue and quantity columns exist, check which is more prominent
        has_quantity = any(keyword in col for col in data_columns_lower 
                          for keyword in ['numberofpieces', 'pieces', 'quantity', 'qty'])
        
        if has_revenue or has_sales:
            # If revenue/sales columns exist, this is likely a sales context
            # unless it's explicitly a quantity model
            if model_name and ('numberofpieces' in model_name.lower() or 'pieces' in model_name.lower()):
                return False
            return True
        
        return False

    def _prepare_prophet_data(self, user_data: pd.DataFrame, requirements: Dict[str, Any],
                     forecast_horizon: int) -> pd.DataFrame:
        """
        Prepare data for Prophet models - WITH ALL REQUIRED REGRESSORS
        """
        logger.info(f"📊 Preparing Prophet data (horizon: {forecast_horizon})")
        
        data = user_data.copy()
        
        # Apply semantic mapping
        mapped_data = self._apply_semantic_mapping(data, 'Supply_Chain_Prophet_Forecaster')
        
        # Prophet requires specific column names: ds (date) and y (target)
        date_col = self._find_date_column(mapped_data)
        target_col = self._find_target_candidate(mapped_data, requirements, "Supply_Chain_Prophet_Forecaster")
        
        if not date_col or not target_col:
            logger.error("❌ Could not find date or target column for Prophet")
            return None
        
        # Rename columns to Prophet format
        prophet_data = mapped_data[[date_col, target_col]].copy()
        prophet_data = prophet_data.rename(columns={date_col: 'ds', target_col: 'y'})
        
        # ✅ ADD ALL REQUIRED REGRESSORS that Prophet model expects
        # Fix date parsing to handle European format (DD.MM.YYYY) and other formats
        initial_rows = len(prophet_data)
        original_ds = prophet_data['ds'].copy()  # Keep original for retry
        
        try:
            # Try parsing with dayfirst=True for European dates (DD.MM.YYYY)
            prophet_data['ds'] = pd.to_datetime(prophet_data['ds'], dayfirst=True, errors='coerce')
            # Check if any dates failed to parse
            failed_count = prophet_data['ds'].isna().sum()
            if failed_count > 0:
                logger.warning(f"⚠️ {failed_count} dates failed to parse with dayfirst=True, trying format='mixed'")
                # Retry with original data using format='mixed'
                prophet_data['ds'] = pd.to_datetime(original_ds, format='mixed', errors='coerce', dayfirst=True)
                failed_count = prophet_data['ds'].isna().sum()
                if failed_count > 0:
                    logger.warning(f"⚠️ {failed_count} dates still failed, trying without dayfirst")
                    # Final fallback: try without dayfirst
                    prophet_data['ds'] = pd.to_datetime(original_ds, errors='coerce')
        except Exception as e:
            logger.error(f"❌ Date parsing failed: {e}, trying fallback methods")
            # Fallback: try different parsing strategies
            try:
                prophet_data['ds'] = pd.to_datetime(original_ds, format='mixed', errors='coerce', dayfirst=True)
            except:
                prophet_data['ds'] = pd.to_datetime(original_ds, errors='coerce')
        
        # Remove rows where date parsing failed
        prophet_data = prophet_data.dropna(subset=['ds'])
        if len(prophet_data) < initial_rows:
            logger.warning(f"⚠️ Dropped {initial_rows - len(prophet_data)} rows with invalid dates")
        
        if len(prophet_data) == 0:
            logger.error("❌ All dates failed to parse!")
            return None
        
        # 1. Day of week features (creates is_saturday, is_sunday, etc.)
        prophet_data['day_of_week'] = prophet_data['ds'].dt.day_name()
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        for day in days:
            prophet_data[f'is_{day.lower()}'] = (prophet_data['day_of_week'] == day).astype(int)
        
        # 2. ✅ CRITICAL FIX: Add unique_customers regressor with semantic mapping
        # Try to find customer-like column using semantic matching
        customer_col = self._find_customer_column(user_data)
        
        if customer_col and date_col in user_data.columns:
            # Calculate unique customers per day from original data
            unique_customers = user_data.groupby(date_col)[customer_col].nunique().reset_index()
            unique_customers.columns = [date_col, 'unique_customers']
            
            # Merge with prophet data
            prophet_data = prophet_data.merge(
                unique_customers, 
                left_on='ds', 
                right_on=date_col, 
                how='left'
            )
            prophet_data['unique_customers'] = prophet_data['unique_customers'].fillna(0)
            prophet_data = prophet_data.drop(date_col, axis=1)
            logger.info(f"✅ Added unique_customers regressor from '{customer_col}' column")
        else:
            # Fallback: use actual data if available, otherwise use mean of target
            if target_col in user_data.columns and date_col in user_data.columns:
                # Use daily count of records as proxy for unique customers
                daily_counts = user_data.groupby(date_col).size().reset_index()
                daily_counts.columns = [date_col, 'unique_customers']
                # Normalize to reasonable range (1-100) if needed
                max_count = daily_counts['unique_customers'].max()
                if max_count > 100:
                    daily_counts['unique_customers'] = (daily_counts['unique_customers'] / max_count * 100).round().astype(int)
                
                prophet_data = prophet_data.merge(
                    daily_counts,
                    left_on='ds',
                    right_on=date_col,
                    how='left'
                )
                prophet_data['unique_customers'] = prophet_data['unique_customers'].fillna(1)
                prophet_data = prophet_data.drop(date_col, axis=1)
                logger.info("✅ Added unique_customers regressor using daily record count as proxy")
            else:
                # Last resort: use constant value based on data characteristics
                prophet_data['unique_customers'] = 1
                logger.warning("⚠️ Using default unique_customers=1 (no customer column found)")
        
        # 3. ✅ Add avg_revenue regressor with semantic mapping
        # Try to find revenue and quantity columns using semantic matching
        revenue_col = self._find_revenue_column(user_data)
        quantity_col = self._find_quantity_column(user_data)
        
        if revenue_col and quantity_col and date_col in user_data.columns:
            # Calculate average revenue per unit
            daily_revenue = user_data.groupby(date_col).agg({
                revenue_col: 'sum',
                quantity_col: 'sum'
            }).reset_index()
            daily_revenue['avg_revenue'] = daily_revenue[revenue_col] / daily_revenue[quantity_col]
            daily_revenue['avg_revenue'] = daily_revenue['avg_revenue'].replace([np.inf, -np.inf], 0).fillna(0)
            
            prophet_data = prophet_data.merge(
                daily_revenue[[date_col, 'avg_revenue']], 
                left_on='ds', 
                right_on=date_col, 
                how='left'
            )
            prophet_data['avg_revenue'] = prophet_data['avg_revenue'].fillna(0)
            prophet_data = prophet_data.drop(date_col, axis=1)
            logger.info(f"✅ Added avg_revenue regressor from '{revenue_col}' / '{quantity_col}'")
        elif revenue_col and date_col in user_data.columns:
            # If only revenue column found, use daily average revenue
            daily_revenue = user_data.groupby(date_col)[revenue_col].mean().reset_index()
            daily_revenue.columns = [date_col, 'avg_revenue']
            
            prophet_data = prophet_data.merge(
                daily_revenue,
                left_on='ds',
                right_on=date_col,
                how='left'
            )
            prophet_data['avg_revenue'] = prophet_data['avg_revenue'].fillna(0)
            prophet_data = prophet_data.drop(date_col, axis=1)
            logger.info(f"✅ Added avg_revenue regressor using daily mean of '{revenue_col}'")
        elif target_col in user_data.columns and date_col in user_data.columns:
            # Fallback: use target column as proxy for revenue (normalized)
            daily_target = user_data.groupby(date_col)[target_col].mean().reset_index()
            daily_target.columns = [date_col, 'avg_revenue']
            # Normalize to 0-100 range if values are very large
            max_val = daily_target['avg_revenue'].max()
            if max_val > 1000:
                daily_target['avg_revenue'] = (daily_target['avg_revenue'] / max_val * 100).round(2)
            
            prophet_data = prophet_data.merge(
                daily_target,
                left_on='ds',
                right_on=date_col,
                how='left'
            )
            prophet_data['avg_revenue'] = prophet_data['avg_revenue'].fillna(0)
            prophet_data = prophet_data.drop(date_col, axis=1)
            logger.info(f"✅ Added avg_revenue regressor using normalized '{target_col}' as proxy")
        else:
            # Last resort: use zero
            prophet_data['avg_revenue'] = 0
            logger.warning("⚠️ Using default avg_revenue=0 (no revenue/quantity columns found)")
        
        # 4. Additional time features
        prophet_data['year'] = prophet_data['ds'].dt.year
        prophet_data['month'] = prophet_data['ds'].dt.month
        prophet_data['quarter'] = prophet_data['ds'].dt.quarter
        
        # Store metadata
        prophet_data.attrs['forecast_horizon'] = forecast_horizon
        prophet_data.attrs['model_frequency'] = requirements.get("frequency", "daily")
        prophet_data.attrs['preprocessing_required'] = False
        prophet_data.attrs['model_type'] = 'prophet'
        
        logger.info(f"✅ Prophet data prepared: {prophet_data.shape}")
        logger.info(f"   Features: {prophet_data.columns.tolist()}")
        logger.info(f"   Required regressors: unique_customers={('unique_customers' in prophet_data.columns)}, avg_revenue={('avg_revenue' in prophet_data.columns)}")
        logger.info(f"   Date column: {date_col} → ds")
        logger.info(f"   Target column: {target_col} → y")
        
        return prophet_data
    
    def _find_customer_column(self, data: pd.DataFrame) -> Optional[str]:
        """
        Find customer-like column using semantic matching
        Returns the best matching column name or None
        """
        customer_keywords = [
            'customer', 'client', 'buyer', 'purchaser', 'user', 
            'shop', 'store', 'location', 'entity'
        ]
        
        # First, try exact matches (case-insensitive)
        for col in data.columns:
            col_lower = col.lower()
            if col_lower in ['customer', 'client', 'buyer']:
                return col
        
        # Then try partial matches
        for col in data.columns:
            col_lower = col.lower()
            for keyword in customer_keywords:
                if keyword in col_lower:
                    # Prefer categorical/object types for customer columns
                    if data[col].dtype == 'object' or data[col].dtype.name == 'category':
                        return col
                    # Also accept if it's a reasonable ID column
                    if 'id' in col_lower and data[col].nunique() < len(data) * 0.9:
                        return col
        
        return None
    
    def _find_revenue_column(self, data: pd.DataFrame) -> Optional[str]:
        """
        Find revenue/sales-like column using semantic matching
        Returns the best matching column name or None
        """
        revenue_keywords = [
            'revenue', 'sales', 'amount', 'value', 'price', 'total',
            'income', 'earnings', 'profit', 'amt', 'sum'
        ]
        
        # First, try exact matches (case-insensitive)
        for col in data.columns:
            col_lower = col.lower()
            if any(kw in col_lower for kw in ['revenue', 'sales', 'totalrevenue', 'totalsales']):
                if pd.api.types.is_numeric_dtype(data[col]):
                    return col
        
        # Then try partial matches with numeric validation
        for col in data.columns:
            col_lower = col.lower()
            if pd.api.types.is_numeric_dtype(data[col]):
                for keyword in revenue_keywords:
                    if keyword in col_lower:
                        # Skip ID columns
                        if not (col_lower.endswith('_id') or col_lower == 'id'):
                            return col
        
        return None
    
    def _find_quantity_column(self, data: pd.DataFrame) -> Optional[str]:
        """
        Find quantity/count-like column using semantic matching
        Returns the best matching column name or None
        """
        quantity_keywords = [
            'quantity', 'qty', 'count', 'cnt', 'pieces', 'items',
            'number', 'num', 'volume', 'units', 'order'
        ]
        
        # First, try exact matches (case-insensitive)
        for col in data.columns:
            col_lower = col.lower()
            if any(kw in col_lower for kw in ['quantity', 'qty', 'count', 'cnt', 'pieces', 'numberofpieces']):
                if pd.api.types.is_numeric_dtype(data[col]):
                    return col
        
        # Then try partial matches with numeric validation
        for col in data.columns:
            col_lower = col.lower()
            if pd.api.types.is_numeric_dtype(data[col]):
                for keyword in quantity_keywords:
                    if keyword in col_lower:
                        # Skip ID columns and date columns
                        if not (col_lower.endswith('_id') or col_lower == 'id' or 'date' in col_lower):
                            return col
        
        return None
    
    # Keep the existing feature generation methods from previous version
    def _generate_basic_time_features(self, data: pd.DataFrame, date_col: str) -> pd.DataFrame:
        """Generate basic time-based features"""
        data['year'] = data[date_col].dt.year
        data['month'] = data[date_col].dt.month
        data['day'] = data[date_col].dt.day
        data['day_of_week'] = data[date_col].dt.dayofweek
        data['quarter'] = data[date_col].dt.quarter
        data['week_of_year'] = data[date_col].dt.isocalendar().week.astype(int)
        
        # Cyclical features
        data['day_sin'] = np.sin(2 * np.pi * data['day_of_week'] / 7)
        data['day_cos'] = np.cos(2 * np.pi * data['day_of_week'] / 7)
        data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
        data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
        
        # Seasonal indicators
        data['is_weekend'] = data['day_of_week'].isin([5, 6]).astype(int)
        data['is_month_start'] = data[date_col].dt.is_month_start.astype(int)
        data['is_month_end'] = data[date_col].dt.is_month_end.astype(int)
        data['is_q4'] = (data['quarter'] == 4).astype(int)
        data['is_year_end'] = (data['month'] == 12).astype(int)
        data['is_year_start'] = (data['month'] == 1).astype(int)
        
        return data
    
    def _generate_time_series_features(self, data: pd.DataFrame, target_col: str, 
                                     model_name: str) -> pd.DataFrame:
        """Generate REAL time-series features from historical data"""
        specs = self.feature_specs.get(model_name, {})
        
        # Generate lag features
        for lag in specs.get("lags", []):
            lag_col = f'{target_col}_lag_{lag}'
            data[lag_col] = data[target_col].shift(lag)
        
        # Generate rolling features
        for window in specs.get("rolling_windows", []):
            for roll_type in specs.get("rolling_types", []):
                if roll_type == "mean":
                    col_name = f'roll_mean_{window}'
                    data[col_name] = data[target_col].rolling(window=window, min_periods=1).mean().shift(1)
                elif roll_type == "std":
                    col_name = f'roll_std_{window}'
                    data[col_name] = data[target_col].rolling(window=window, min_periods=1).std().shift(1)
                elif roll_type == "median":
                    col_name = f'roll_median_{window}'
                    data[col_name] = data[target_col].rolling(window=window, min_periods=1).median().shift(1)
        
        return data
    
    def _generate_entity_features(self, data: pd.DataFrame, target_col: Optional[str]) -> pd.DataFrame:
        """Generate entity-level features"""
        if target_col and 'shop_id' in data.columns:
            shop_stats = data.groupby('shop_id')[target_col].agg(['mean', 'std', 'max', 'min']).reset_index()
            shop_stats.columns = ['shop_id', 'shop_avg', 'shop_std', 'shop_max', 'shop_min']
            data = data.merge(shop_stats, on='shop_id', how='left')
        return data
    
    def _finalize_features(self, data: pd.DataFrame, model_name: str) -> pd.DataFrame:
        """Final cleanup"""
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        data[numeric_cols] = data[numeric_cols].fillna(0)
        data = data.replace([np.inf, -np.inf], 0)
        return data
    
    def get_semantic_mapping_info(self) -> Dict[str, Any]:
        """Get information about semantic mapping for documentation"""
        return {
            "column_semantics": self.column_semantics,
            "model_requirements": {
                model: {
                    "type": req["type"],
                    "column_mapping": req.get("column_mapping", {}),
                    "target_column": req.get("target_column", "N/A")
                }
                for model, req in self.model_requirements.items()
            },
            "important_notes": [
                "Prophet uses 'y' for target variable - mapped from 'sales', 'revenue', etc.",
                "'year' column is always treated as date component, NOT target variable",
                "Semantic mapping prevents ambiguous column assignments"
            ]
        }