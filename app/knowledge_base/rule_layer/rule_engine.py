# app/knowledge_base/rule_layer/rule_engine.py
"""
FIXED RuleEngine - No circular dependencies
Uses ModelRepository for data access
"""

import os
import yaml
import logging
import json
from typing import Dict, List, Any, Optional
import re
# In rule_engine.py
from app.services.shared_utils import (
    sanitize_dataset_info,
    extract_model_name_from_action,
    validate_dataset_basic
)

logger = logging.getLogger(__name__)


class RuleEngine:
    """
    Core Rule Engine - NO CIRCULAR DEPENDENCIES
    Uses repository pattern for data access
    """
    
    def __init__(self, model_repository=None, rules_file: str = None):
        """
        Initialize with optional repository injection
        
        Args:
            model_repository: Optional ModelRepository instance
            rules_file: Optional path to selection rules YAML file
        """
        self.model_repository = model_repository
        self.validation_rules = []
        self.selection_rules = {}
        self.rules_loaded = False
        
        # ✅ FIX: Provide default rules file path
        if rules_file is None:
            rules_file = "app/knowledge_base/rule_layer/model_selection_rules.yaml"
        
        # Load YAML rules with the provided file path
        self._load_validation_rules()
        self.selection_rules = self._load_selection_rules(rules_file)
        
        # Check if rules loaded successfully
        self.rules_loaded = len(self.validation_rules) > 0 and len(self.selection_rules) > 0
        
        if self.rules_loaded:
            logger.info(f"✅ RuleEngine initialized with {len(self.validation_rules)} validation + {len(self.selection_rules)} selection rules")
        else:
            logger.warning("⚠️ RuleEngine initialized but no YAML rules loaded")

    def _get_repository(self):
        """Lazy-load repository if needed"""
        if self.model_repository is None:
            from app.repositories.model_repository import get_model_repository
            self.model_repository = get_model_repository()
        return self.model_repository
    
    def _load_validation_rules(self):
        """Load data validation rules from YAML"""
        try:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            
            possible_paths = [
                os.path.join(current_dir, 'data_validation_rules.yaml'),
                'app/knowledge_base/rule_layer/data_validation_rules.yaml',
            ]
            
            for rules_path in possible_paths:
                if os.path.exists(rules_path):
                    # Use UTF-8 encoding to handle emojis and special characters
                    with open(rules_path, 'r', encoding='utf-8') as f:
                        rules_data = yaml.safe_load(f)
                    self.validation_rules = rules_data.get('rules', [])
                    logger.info(f"✅ Loaded {len(self.validation_rules)} validation rules from: {rules_path}")
                    return
            
            logger.warning("❌ No validation rules YAML file found")
            self.validation_rules = []
            
        except Exception as e:
            logger.error(f"❌ Failed to load validation rules: {e}")
            self.validation_rules = []
  
    def _load_selection_rules(self, rules_file: str) -> Dict[str, Dict]:
        """Load model selection rules from YAML file - FIXED FOR LIST FORMAT"""
        try:
            # Use UTF-8 encoding to handle emojis and special characters
            with open(rules_file, 'r', encoding='utf-8') as f:
                rules_data = yaml.safe_load(f)
            
            # ✅ FIX: Handle list format (your current YAML structure)
            if isinstance(rules_data.get('rules'), list):
                rules_dict = {}
                for rule_obj in rules_data['rules']:
                    rule_name = rule_obj['name']
                    rules_dict[rule_name] = {
                        'description': rule_obj.get('description', ''),
                        'condition': rule_obj.get('condition', ''),
                        'action': rule_obj.get('action', ''),
                        'rule_type': 'model_selection',
                        'priority': rule_obj.get('priority', 1),
                        'message': rule_obj.get('message', '')
                    }
                return rules_dict
            else:
                # Fallback to old dict format
                return rules_data.get('rules', {})
            
        except Exception as e:
            logger.error(f"❌ Failed to load selection rules from {rules_file}: {e}")
            return {}



    def validate_dataset(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate dataset against validation rules - METADATA ONLY
        
        Args:
            dataset_info: Dictionary containing dataset METADATA (no DataFrame)
            
        Returns:
            Dictionary with validation results
        """
        errors = []
        warnings = []
        applied_rules = []
        
        # Sanitize to remove DataFrame objects
        sanitized_info = sanitize_dataset_info(dataset_info)
        
        # Basic validation if no rules loaded
        if not self.validation_rules:
            logger.debug("No validation rules loaded, using basic validation")
            return validate_dataset_basic(sanitized_info)
        
        # Process each validation rule
        for rule in self.validation_rules:
            try:
                rule_name = rule.get('name', 'unknown')
                condition = rule.get('condition', '')
                action = rule.get('action', '').upper()
                message = rule.get('message', 'Rule triggered')
                
                # Evaluate condition
                if self._evaluate_condition(condition, sanitized_info):
                    applied_rules.append(rule_name)
                    
                    if action == 'REJECT':
                        errors.append(message)
                        logger.warning(f"❌ Rule '{rule_name}' REJECTED: {message}")
                    elif action == 'WARN':
                        warnings.append(message)
                        logger.debug(f"Rule '{rule_name}' WARNING: {message}")
                    
            except Exception as e:
                logger.error(f"Error evaluating validation rule '{rule.get('name', 'unknown')}': {e}")
        
        validation_result = {
            'valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings,
            'applied_rules': applied_rules
        }
        
        if validation_result['valid']:
            logger.info(f"✅ Dataset validation passed ({len(applied_rules)} rules applied)")
        else:
            logger.warning(f"❌ Dataset validation failed with {len(errors)} errors")
            # Log each error with rule name for debugging
            for i, error_msg in enumerate(errors, 1):
                logger.warning(f"   Error {i}: {error_msg}")
            # Log dataset info for debugging
            logger.debug(f"   Dataset columns: {sanitized_info.get('columns', [])}")
            logger.debug(f"   Dataset row_count: {sanitized_info.get('row_count', 0)}")
            logger.debug(f"   Dataset frequency: {sanitized_info.get('frequency', 'unknown')}")
        
        return validation_result
    
    
    def _debug_rule_evaluation(self, dataset_info: Dict[str, Any]):
        """Debug why rules aren't matching"""
        logger.info("🔍 DEBUG: Rule Evaluation Analysis")
        logger.info(f"   Dataset: {dataset_info.get('name', 'unknown')}")
        logger.info(f"   Frequency: {dataset_info.get('frequency', 'unknown')}")
        logger.info(f"   Columns: {dataset_info.get('columns', [])}")
        logger.info(f"   Row count: {dataset_info.get('row_count', 0)}")
        logger.info(f"   Granularity: {dataset_info.get('granularity', 'unknown')}")
        
        for rule in self.selection_rules:
            rule_name = rule.get('name', 'unknown')
            condition = rule.get('condition', '')
            try:
                result = self._evaluate_condition(condition, dataset_info)
                logger.info(f"   Rule '{rule_name}': {result} - '{condition}'")
            except Exception as e:
                logger.info(f"   Rule '{rule_name}': ERROR - {e}")

    # Update select_model to call debug when no rules match
    def select_model(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        """Select appropriate model based on dataset characteristics - FIXED VERSION"""
        try:
            sanitized_info = self._sanitize_dataset_info(dataset_info)
            
            # TEMPORARY DEBUG: Log dataset_info before applying rules
            logger.info(f"🎯 MODEL SELECTION - dataset_info keys: {list(dataset_info.keys())}")
            logger.info(f"🎯 MODEL SELECTION - dataset_info: {dataset_info}")
            logger.info(f"🎯 MODEL SELECTION - sanitized_info keys: {list(sanitized_info.keys())}")
            logger.info(f"🎯 MODEL SELECTION - sanitized_info: {sanitized_info}")
            
            # DEBUG: Log dataset_info structure before applying rules
            logger.info("=" * 80)
            logger.info("DATASET_INFO_DEBUG: Model selection starting")
            logger.info("=" * 80)
            try:
                # Try to format as JSON for readability
                dataset_info_json = json.dumps(sanitized_info, indent=2, default=str)
                logger.info(f"DATASET_INFO_DEBUG: Full dataset_info structure (JSON):")
                logger.info(f"DATASET_INFO_DEBUG: {dataset_info_json}")
            except Exception as e:
                # Fallback to string representation if JSON serialization fails
                logger.info(f"DATASET_INFO_DEBUG: Full dataset_info structure (string):")
                logger.info(f"DATASET_INFO_DEBUG: {sanitized_info}")
                logger.debug(f"JSON serialization failed: {e}")
            logger.info("")
            logger.info("DATASET_INFO_DEBUG: Key fields available:")
            logger.info(f"  - name: {sanitized_info.get('name', 'NOT PRESENT')}")
            logger.info(f"  - requested_frequency: {sanitized_info.get('requested_frequency', 'NOT PRESENT')} (user-requested from ForecastRequest)")
            logger.info(f"  - effective_frequency: {sanitized_info.get('effective_frequency', 'NOT PRESENT')} (prioritized frequency for rules)")
            logger.info(f"  - frequency: {sanitized_info.get('frequency', 'NOT PRESENT')} (data frequency)")
            logger.info(f"  - frequency_detection_method: {sanitized_info.get('frequency_detection_method', 'NOT PRESENT')} (how frequency was detected: dataframe_analysis, column_names, or none)")
            logger.info(f"  - data_inferred_frequency: {sanitized_info.get('data_inferred_frequency', 'NOT PRESENT')} (detected from columns, if used)")
            logger.info(f"  - row_count: {sanitized_info.get('row_count', 'NOT PRESENT')} (type: {type(sanitized_info.get('row_count')).__name__})")
            logger.info(f"  - columns: {sanitized_info.get('columns', 'NOT PRESENT')} (type: {type(sanitized_info.get('columns')).__name__}, count: {len(sanitized_info.get('columns', [])) if isinstance(sanitized_info.get('columns'), list) else 'N/A'})")
            logger.info(f"  - granularity: {sanitized_info.get('granularity', 'NOT PRESENT')} (data granularity)")
            logger.info(f"  - granularity_detection_method: {sanitized_info.get('granularity_detection_method', 'NOT PRESENT')} (how granularity was detected: dataframe_analysis, column_names, or default_aggregate)")
            logger.info(f"  - missing_percentage: {sanitized_info.get('missing_percentage', 'NOT PRESENT')}")
            logger.info(f"  - model_preference: {sanitized_info.get('model_preference', 'NOT PRESENT')} (user-requested from ForecastRequest)")
            logger.info(f"  - horizon_periods: {sanitized_info.get('horizon_periods', 'NOT PRESENT')} (user-requested from ForecastRequest)")
            logger.info(f"  - All keys in dataset_info: {list(sanitized_info.keys())}")
            logger.info("")
            logger.info(f"DATASET_INFO_DEBUG: Number of selection rules to evaluate: {len(self.selection_rules)}")
            logger.info("=" * 80)
            
            # Apply selection rules
            for rule_name, rule in self.selection_rules.items():
                try:
                    condition = rule.get('condition', '')
                    action = rule.get('action', '')
                    message = rule.get('message', f'Rule {rule_name} matched')
                    priority = rule.get('priority', 0)
                    description = rule.get('description', '')
                    
                    # DEBUG: Log rule evaluation attempt
                    logger.info(f"RULE_EVAL_DEBUG: Evaluating rule '{rule_name}' (priority={priority})")
                    logger.info(f"RULE_EVAL_DEBUG: Description: {description}")
                    
                    # TEMPORARY DEBUG: Special logging for monthly_lightgbm_forecasting rule
                    if rule_name == 'monthly_lightgbm_forecasting':
                        logger.info(f"SHOP_DETECTION_DEBUG: Checking columns {sanitized_info.get('columns', [])}")
                        logger.info(f"SHOP_DETECTION_DEBUG: 'shop' in 'shop_id' = {'shop' in 'shop_id'}")
                        shop_detection_result = any('shop' in str(col).lower() for col in sanitized_info.get('columns', []))
                        logger.info(f"SHOP_DETECTION_DEBUG: shop detection result = {shop_detection_result}")
                        logger.info(f"SHOP_DETECTION_DEBUG: shop_id detection result = {any('shop_id' in str(col).lower() for col in sanitized_info.get('columns', []))}")
                        logger.info(f"SHOP_DETECTION_DEBUG: store detection result = {any('store' in str(col).lower() for col in sanitized_info.get('columns', []))}")
                        logger.info(f"SHOP_DETECTION_DEBUG: Combined shop/store/shop_id detection = {any('shop' in str(col).lower() or 'store' in str(col).lower() or 'shop_id' in str(col).lower() for col in sanitized_info.get('columns', []))}")
                        logger.info(f"SHOP_DETECTION_DEBUG: Granularity = {sanitized_info.get('granularity', 'NOT PRESENT')}")
                        logger.info(f"SHOP_DETECTION_DEBUG: Row count = {sanitized_info.get('row_count', 0)}")
                        logger.info(f"SHOP_DETECTION_DEBUG: Frequency check = {sanitized_info.get('effective_frequency', '').lower() in ['monthly', 'm', 'me', 'month', 'months']}")
                        # Log the actual condition string (first 300 chars)
                        logger.info(f"SHOP_DETECTION_DEBUG: Condition preview = {condition[:300]}...")
                    
                    # Evaluate condition
                    condition_result = self._evaluate_condition(condition, sanitized_info)
                    
                    # TEMPORARY DEBUG: Log condition result for monthly_lightgbm_forecasting
                    if rule_name == 'monthly_lightgbm_forecasting':
                        logger.info(f"SHOP_DETECTION_DEBUG: Condition evaluation result = {condition_result}")
                        if not condition_result:
                            logger.warning(f"SHOP_DETECTION_DEBUG: ⚠️ Condition evaluated to False despite all checks passing!")
                    
                    # DEBUG: Log condition evaluation result
                    if condition_result:
                        logger.info(f"RULE_EVAL_DEBUG: ✅ Rule '{rule_name}' MATCHED - condition evaluated to True")
                        logger.info(f"RULE_EVAL_DEBUG: Condition: {condition[:200]}...")  # Log first 200 chars
                    else:
                        logger.debug(f"RULE_EVAL_DEBUG: ❌ Rule '{rule_name}' did NOT match - condition evaluated to False")
                    
                    if condition_result:
                        logger.info(f"✅ Rule matched: {rule_name}")
                        logger.info(f"RULE_EVAL_DEBUG: Rule '{rule_name}' selected model: {action}")
                        
                        # Extract model name from action
                        model_name = self._extract_model_from_action(action)
                        if model_name:
                            logger.info(f"RULE_EVAL_DEBUG: Extracted model name: {model_name}")
                            # ✅ FIX: Use repository's _verify_model_exists method
                            if self.model_repository and hasattr(self.model_repository, '_verify_model_exists'):
                                if self.model_repository._verify_model_exists(model_name):
                                    return {
                                        'selected_model': model_name,
                                        'reason': message,
                                        'confidence': 0.9,
                                        'rule_used': rule_name
                                    }
                                else:
                                    logger.warning(f"⚠️ Model verification failed for: {model_name}")
                            else:
                                # Repository not available, assume model exists
                                logger.warning(f"⚠️ Repository not available, assuming model exists: {model_name}")
                                return {
                                    'selected_model': model_name,
                                    'reason': message,
                                    'confidence': 0.8,  # Lower confidence without verification
                                    'rule_used': rule_name
                                }
                        else:
                            logger.warning(f"⚠️ Could not extract model name from action: {action}")
                            
                except Exception as e:
                    logger.error(f"❌ Error evaluating rule '{rule_name}': {e}")
                    logger.error(f"RULE_EVAL_DEBUG: Rule '{rule_name}' evaluation failed with error: {str(e)}")
                    import traceback
                    logger.debug(f"RULE_EVAL_DEBUG: Traceback: {traceback.format_exc()}")
            
            # No rules matched successfully, use fallback
            logger.warning("⚠️ No selection rules matched - using fallback")
            self._debug_rule_evaluation(sanitized_info)
            return self._fallback_model_selection(sanitized_info)
            
        except Exception as e:
            logger.error(f"❌ Model selection failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            # Emergency fallback
            return {
                'selected_model': 'Supply_Chain_Prophet_Forecaster',
                'reason': f'Selection error: {str(e)}',
                'confidence': 0.1,
                'rule_used': 'error_fallback'
            }

    def _sanitize_dataset_info(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize dataset info for rule evaluation with fallback detection and frequency-aware support"""
        # IMPORTANT: Detect frequency and granularity from DataFrame BEFORE sanitization (which removes DataFrames)
        # This allows us to analyze actual data patterns, date intervals, data density, and column patterns
        
        # Detect frequency from DataFrame
        detected_frequency = None
        if 'data' in dataset_info and dataset_info['data'] is not None:
            try:
                detected_frequency = self._detect_frequency_from_dataframe(dataset_info['data'], dataset_info.get('columns', []))
                if detected_frequency:
                    logger.info(f"RULE_EVAL_DEBUG: Detected frequency '{detected_frequency}' from DataFrame analysis")
                    dataset_info['frequency'] = detected_frequency
                    dataset_info['frequency_detection_method'] = 'dataframe_analysis'
            except Exception as e:
                logger.warning(f"RULE_EVAL_DEBUG: Failed to detect frequency from DataFrame: {e}")
        
        # Detect granularity from DataFrame columns
        detected_granularity = None
        if 'data' in dataset_info and dataset_info['data'] is not None:
            try:
                detected_granularity = self._detect_granularity_from_dataframe(dataset_info['data'], dataset_info.get('columns', []))
                if detected_granularity:
                    logger.info(f"RULE_EVAL_DEBUG: Detected granularity '{detected_granularity}' from DataFrame column analysis")
                    dataset_info['granularity'] = detected_granularity
                    dataset_info['granularity_detection_method'] = 'dataframe_analysis'
            except Exception as e:
                logger.warning(f"RULE_EVAL_DEBUG: Failed to detect granularity from DataFrame: {e}")
        
        # Use shared utility for sanitization (removes DataFrames, etc.)
        sanitized = sanitize_dataset_info(dataset_info)
        
        # Ensure all required keys exist
        sanitized.setdefault('columns', [])
        sanitized.setdefault('row_count', 0)
        sanitized.setdefault('missing_percentage', 0.0)
        
        # Normalize and handle frequency-aware requests
        # Priority: requested_frequency > frequency (from DataFrame or existing) > detected from columns
        requested_frequency = sanitized.get('requested_frequency')
        current_frequency = sanitized.get('frequency', '')
        
        # Normalize frequency codes (D/W/M) to full names (daily/weekly/monthly)
        frequency_map = {
            'D': 'daily', 'd': 'daily', 'day': 'daily', 'days': 'daily', 'daily': 'daily',
            'W': 'weekly', 'w': 'weekly', 'week': 'weekly', 'weeks': 'weekly', 'weekly': 'weekly',
            'M': 'monthly', 'm': 'monthly', 'month': 'monthly', 'months': 'monthly', 'monthly': 'monthly',
            'me': 'monthly'
        }
        
        # Normalize requested_frequency if present
        if requested_frequency:
            requested_freq_lower = str(requested_frequency).lower().strip()
            normalized_requested = frequency_map.get(requested_freq_lower, requested_freq_lower)
            sanitized['requested_frequency'] = normalized_requested
            sanitized['requested_frequency_raw'] = requested_frequency  # Keep original for reference
            logger.info(f"RULE_EVAL_DEBUG: User-requested frequency: {requested_frequency} -> {normalized_requested}")
        
        # Normalize current frequency
        if current_frequency:
            freq_lower = str(current_frequency).lower().strip()
            normalized_freq = frequency_map.get(freq_lower, freq_lower)
            sanitized['frequency'] = normalized_freq
            sanitized['frequency_raw'] = current_frequency  # Keep original for reference
        
        # Determine effective frequency for rule evaluation
        # Priority: requested_frequency > frequency (from DataFrame or existing) > detected from columns
        effective_frequency = None
        if requested_frequency:
            effective_frequency = sanitized.get('requested_frequency')
            logger.info(f"RULE_EVAL_DEBUG: Using user-requested frequency: {effective_frequency}")
        elif current_frequency and current_frequency.lower() not in ['unknown', '', 'none']:
            effective_frequency = sanitized.get('frequency')
            detection_method = sanitized.get('frequency_detection_method', 'unknown')
            logger.info(f"RULE_EVAL_DEBUG: Using dataset frequency: {effective_frequency} (detected via: {detection_method})")
        else:
            # Fallback: detect from columns (only if DataFrame analysis didn't work)
            # Note: DataFrame analysis already set frequency if successful, so this should rarely run
            detected_frequency = self._detect_frequency_from_columns(sanitized.get('columns', []))
            if detected_frequency:
                effective_frequency = detected_frequency
                sanitized['frequency'] = detected_frequency
                sanitized['data_inferred_frequency'] = detected_frequency
                sanitized['frequency_detection_method'] = 'column_names'
                logger.info(f"RULE_EVAL_DEBUG: Detected frequency '{detected_frequency}' from column names")
            else:
                effective_frequency = 'unknown'
                sanitized.setdefault('frequency', 'unknown')
                sanitized.setdefault('frequency_detection_method', 'none')
        
        # Store effective frequency for rule evaluation
        sanitized['effective_frequency'] = effective_frequency
        
        # Fallback granularity detection from columns if not explicitly set
        # Note: DataFrame analysis already set granularity if successful, so this should rarely run
        if not sanitized.get('granularity') or sanitized.get('granularity', '').lower() in ['unknown', '', 'none']:
            granularity = self._detect_granularity_from_columns(sanitized.get('columns', []))
            if granularity:
                sanitized['granularity'] = granularity
                sanitized['granularity_detection_method'] = 'column_names'
                logger.info(f"RULE_EVAL_DEBUG: Detected granularity '{granularity}' from column names")
            else:
                sanitized.setdefault('granularity', 'aggregate')  # Default to aggregate if no IDs found
                sanitized.setdefault('granularity_detection_method', 'default_aggregate')
                logger.info(f"RULE_EVAL_DEBUG: No granularity indicators found, defaulting to 'aggregate'")
        
        # Store model_preference if available (from business_context)
        if 'model_preference' in sanitized:
            logger.info(f"RULE_EVAL_DEBUG: Model preference: {sanitized.get('model_preference')}")
        
        return sanitized
    
    def _detect_frequency_from_dataframe(self, dataframe, columns: List[str]) -> Optional[str]:
        """
        Detect frequency from DataFrame by analyzing:
        1. Date column patterns (daily, weekly, monthly)
        2. Data density and time intervals
        3. Column naming patterns (fallback)
        
        Args:
            dataframe: pandas DataFrame (will be removed during sanitization)
            columns: List of column names
            
        Returns:
            Detected frequency: 'daily', 'weekly', 'monthly', or None
        """
        try:
            import pandas as pd
            import numpy as np
        except ImportError:
            logger.warning("RULE_EVAL_DEBUG: pandas/numpy not available for frequency detection")
            return None
        
        if dataframe is None or len(dataframe) < 2:
            return None
        
        # Step 1: Find date columns
        date_columns = []
        for col in columns:
            if col in dataframe.columns:
                try:
                    # Try to detect date columns by dtype or name
                    if pd.api.types.is_datetime64_any_dtype(dataframe[col]):
                        date_columns.append(col)
                    elif str(col).lower() in ['date', 'time', 'timestamp', 'datetime', 'day', 'month', 'year']:
                        # Try to parse as datetime
                        try:
                            pd.to_datetime(dataframe[col].dropna().iloc[:10])
                            date_columns.append(col)
                        except:
                            pass
                except Exception:
                    continue
        
        # If no date columns found, try column naming patterns
        if not date_columns:
            for col in columns:
                col_lower = str(col).lower()
                if any(indicator in col_lower for indicator in ['date', 'time', 'timestamp', 'datetime']):
                    try:
                        pd.to_datetime(dataframe[col].dropna().iloc[:10])
                        date_columns.append(col)
                    except:
                        continue
        
        if not date_columns:
            logger.debug("RULE_EVAL_DEBUG: No date columns found in DataFrame")
            return None
        
        # Step 2: Analyze time intervals from date columns
        for date_col in date_columns:
            try:
                # Convert to datetime if not already
                if not pd.api.types.is_datetime64_any_dtype(dataframe[date_col]):
                    dates = pd.to_datetime(dataframe[date_col].dropna())
                else:
                    dates = dataframe[date_col].dropna()
                
                if len(dates) < 2:
                    continue
                
                # Sort dates
                dates_sorted = dates.sort_values()
                
                # Calculate time differences
                time_diffs = dates_sorted.diff().dropna()
                
                if len(time_diffs) == 0:
                    continue
                
                # Convert to days for analysis
                time_diffs_days = time_diffs.dt.total_seconds() / (24 * 3600)
                
                # Remove outliers (keep only reasonable intervals)
                # Filter out differences that are more than 10x the median
                median_diff = time_diffs_days.median()
                if median_diff > 0:
                    time_diffs_filtered = time_diffs_days[time_diffs_days <= median_diff * 10]
                    if len(time_diffs_filtered) > 0:
                        time_diffs_days = time_diffs_filtered
                
                # Calculate statistics
                median_interval = time_diffs_days.median()
                mean_interval = time_diffs_days.mean()
                
                # Determine frequency based on median interval
                # Daily: 0.5 - 1.5 days
                # Weekly: 6 - 8 days
                # Monthly: 25 - 35 days
                if 0.5 <= median_interval <= 1.5:
                    logger.info(f"RULE_EVAL_DEBUG: Detected daily frequency (median interval: {median_interval:.2f} days)")
                    return 'daily'
                elif 6 <= median_interval <= 8:
                    logger.info(f"RULE_EVAL_DEBUG: Detected weekly frequency (median interval: {median_interval:.2f} days)")
                    return 'weekly'
                elif 25 <= median_interval <= 35:
                    logger.info(f"RULE_EVAL_DEBUG: Detected monthly frequency (median interval: {median_interval:.2f} days)")
                    return 'monthly'
                elif 0.8 <= median_interval <= 2.0:
                    # Close to daily
                    logger.info(f"RULE_EVAL_DEBUG: Detected daily frequency (median interval: {median_interval:.2f} days, close to daily)")
                    return 'daily'
                elif 4 <= median_interval <= 10:
                    # Close to weekly
                    logger.info(f"RULE_EVAL_DEBUG: Detected weekly frequency (median interval: {median_interval:.2f} days, close to weekly)")
                    return 'weekly'
                elif 20 <= median_interval <= 40:
                    # Close to monthly
                    logger.info(f"RULE_EVAL_DEBUG: Detected monthly frequency (median interval: {median_interval:.2f} days, close to monthly)")
                    return 'monthly'
                else:
                    logger.debug(f"RULE_EVAL_DEBUG: Unclear frequency (median interval: {median_interval:.2f} days)")
                    # Try to infer from data density
                    # If we have many rows relative to date range, likely daily
                    date_range_days = (dates_sorted.max() - dates_sorted.min()).days
                    if date_range_days > 0:
                        data_density = len(dates) / date_range_days
                        if data_density > 0.8:  # More than 80% of days have data
                            logger.info(f"RULE_EVAL_DEBUG: Detected daily frequency (data density: {data_density:.2f})")
                            return 'daily'
                        elif data_density > 0.1:  # More than 10% of days have data
                            logger.info(f"RULE_EVAL_DEBUG: Detected weekly frequency (data density: {data_density:.2f})")
                            return 'weekly'
                        else:
                            logger.info(f"RULE_EVAL_DEBUG: Detected monthly frequency (data density: {data_density:.2f})")
                            return 'monthly'
                
            except Exception as e:
                logger.debug(f"RULE_EVAL_DEBUG: Error analyzing date column {date_col}: {e}")
                continue
        
        # Step 3: Fallback to column naming patterns if DataFrame analysis failed
        return self._detect_frequency_from_columns(columns)
    
    def _detect_frequency_from_columns(self, columns: List[str]) -> Optional[str]:
        """Detect frequency from column names (fallback detection)"""
        if not columns:
            return None
        
        columns_lower = [str(col).lower() for col in columns]
        columns_str = ' '.join(columns_lower)
        
        # Check for date/time columns that might indicate frequency
        date_indicators = ['date', 'time', 'day', 'week', 'month', 'year', 'period']
        has_date = any(indicator in columns_str for indicator in date_indicators)
        
        # Try to infer from column names (very basic heuristic)
        if any('day' in col or 'daily' in col for col in columns_lower):
            return 'daily'
        elif any('week' in col or 'weekly' in col for col in columns_lower):
            return 'weekly'
        elif any('month' in col or 'monthly' in col for col in columns_lower):
            return 'monthly'
        
        # Default to daily if we have date columns but can't determine frequency
        if has_date:
            return 'daily'
        
        return None
    
    def _detect_granularity_from_dataframe(self, dataframe, columns: List[str]) -> Optional[str]:
        """
        Detect granularity from DataFrame by analyzing column patterns:
        1. shop_id, store_id → 'shop_level'
        2. customer_id, location_id → 'transaction_level'
        3. No IDs → 'aggregate'
        
        Args:
            dataframe: pandas DataFrame (will be removed during sanitization)
            columns: List of column names
            
        Returns:
            Detected granularity: 'shop_level', 'transaction_level', 'location_level', 'aggregate', or None
        """
        if dataframe is None or len(columns) == 0:
            return None
        
        try:
            import pandas as pd
        except ImportError:
            logger.warning("RULE_EVAL_DEBUG: pandas not available for granularity detection")
            return None
        
        # Normalize column names for matching
        columns_lower = [str(col).lower().strip() for col in columns]
        actual_columns = list(dataframe.columns) if hasattr(dataframe, 'columns') else columns
        actual_columns_lower = [str(col).lower().strip() for col in actual_columns]
        
        # Step 1: Check for shop/store level indicators
        # Primary indicators: shop_id, store_id (exact matches or contains)
        shop_id_patterns = ['shop_id', 'shopid', 'store_id', 'storeid', 'shop', 'store']
        shop_found = False
        for col in actual_columns_lower:
            # Exact match for ID columns
            if col in ['shop_id', 'shopid', 'store_id', 'storeid']:
                shop_found = True
                logger.debug(f"RULE_EVAL_DEBUG: Found shop/store ID column: {col}")
                break
            # Partial match for shop/store keywords
            elif any(pattern in col for pattern in shop_id_patterns):
                # Check if it's actually an ID column (contains 'id' or is named 'shop'/'store')
                if 'id' in col or col in ['shop', 'store', 'shop_name', 'store_name']:
                    shop_found = True
                    logger.debug(f"RULE_EVAL_DEBUG: Found shop/store indicator column: {col}")
                    break
        
        if shop_found:
            logger.info("RULE_EVAL_DEBUG: Detected shop_level granularity (shop_id/store_id found)")
            return 'shop_level'
        
        # Step 2: Check for transaction level indicators
        # Primary indicators: customer_id, location_id together suggest transaction-level
        customer_id_patterns = ['customer_id', 'customerid', 'client_id', 'clientid', 'customer', 'client']
        location_id_patterns = ['location_id', 'locationid', 'region_id', 'regionid', 'location', 'region']
        transaction_patterns = ['transaction', 'trans', 'txn', 'order', 'invoice', 'receipt']
        
        customer_found = False
        location_found = False
        transaction_found = False
        
        for col in actual_columns_lower:
            # Check for customer indicators
            if col in ['customer_id', 'customerid', 'client_id', 'clientid']:
                customer_found = True
                logger.debug(f"RULE_EVAL_DEBUG: Found customer ID column: {col}")
            elif any(pattern in col for pattern in customer_id_patterns) and 'id' in col:
                customer_found = True
                logger.debug(f"RULE_EVAL_DEBUG: Found customer indicator column: {col}")
            
            # Check for location indicators
            if col in ['location_id', 'locationid', 'region_id', 'regionid']:
                location_found = True
                logger.debug(f"RULE_EVAL_DEBUG: Found location ID column: {col}")
            elif any(pattern in col for pattern in location_id_patterns) and 'id' in col:
                location_found = True
                logger.debug(f"RULE_EVAL_DEBUG: Found location indicator column: {col}")
            
            # Check for transaction indicators
            if any(pattern in col for pattern in transaction_patterns):
                transaction_found = True
                logger.debug(f"RULE_EVAL_DEBUG: Found transaction indicator column: {col}")
        
        # Transaction level: customer_id + location_id, or transaction/order patterns
        if (customer_found and location_found) or transaction_found:
            logger.info("RULE_EVAL_DEBUG: Detected transaction_level granularity (customer_id+location_id or transaction patterns found)")
            return 'transaction_level'
        
        # Step 3: Check for location/warehouse level (without customer/transaction)
        location_only_patterns = ['location', 'warehouse', 'region', 'city', 'area', 'zone']
        location_only_found = False
        for col in actual_columns_lower:
            if any(pattern in col for pattern in location_only_patterns) and 'id' in col:
                location_only_found = True
                logger.debug(f"RULE_EVAL_DEBUG: Found location-only indicator column: {col}")
                break
        
        if location_only_found and not customer_found and not transaction_found:
            logger.info("RULE_EVAL_DEBUG: Detected location_level granularity (location/warehouse ID found without customer/transaction)")
            return 'location_level'
        
        # Step 4: No specific IDs found → aggregate
        # Check if there are any ID columns at all
        has_any_id = any('id' in col for col in actual_columns_lower)
        if not has_any_id:
            logger.info("RULE_EVAL_DEBUG: No ID columns found, defaulting to aggregate granularity")
            return 'aggregate'
        
        # If we have some IDs but can't classify, default to aggregate
        logger.info("RULE_EVAL_DEBUG: ID columns found but pattern unclear, defaulting to aggregate granularity")
        return 'aggregate'
    
    def _detect_granularity_from_columns(self, columns: List[str]) -> Optional[str]:
        """Detect granularity from column names (fallback detection when DataFrame not available)"""
        if not columns:
            return None
        
        columns_lower = [str(col).lower() for col in columns]
        columns_str = ' '.join(columns_lower)
        
        # Shop/store level detection - check for shop_id, store_id
        shop_id_patterns = ['shop_id', 'shopid', 'store_id', 'storeid']
        if any(pattern in columns_str for pattern in shop_id_patterns):
            return 'shop_level'
        # Also check for shop/store keywords
        shop_indicators = ['shop', 'store', 'retail', 'outlet', 'branch']
        if any(indicator in columns_str for indicator in shop_indicators):
            return 'shop_level'
        
        # Transaction level detection - check for customer_id + location_id
        customer_id_patterns = ['customer_id', 'customerid', 'client_id', 'clientid']
        location_id_patterns = ['location_id', 'locationid', 'region_id', 'regionid']
        has_customer_id = any(pattern in columns_str for pattern in customer_id_patterns)
        has_location_id = any(pattern in columns_str for pattern in location_id_patterns)
        
        if has_customer_id and has_location_id:
            return 'transaction_level'
        
        # Transaction indicators
        transaction_indicators = ['transaction', 'trans', 'txn', 'order', 'invoice', 'receipt', 'customer']
        if any(indicator in columns_str for indicator in transaction_indicators):
            return 'transaction_level'
        
        # Location/warehouse level detection - without customer/transaction
        location_indicators = ['location', 'warehouse', 'region', 'city', 'area', 'zone']
        if any(indicator in columns_str for indicator in location_indicators):
            return 'location_level'
        
        # No IDs found → aggregate
        has_any_id = any('id' in col for col in columns_lower)
        if not has_any_id:
            return 'aggregate'
        
        # Default to aggregate if unclear
        return 'aggregate'

    def _extract_model_from_action(self, action: str) -> Optional[str]:
        """Extract model name from rule action"""
        try:
            # Handle different action formats
            if "model_name = " in action:
                # Format: "model_name = 'Model_Name'"
                match = re.search(r"model_name\s*=\s*['\"]([^'\"]+)['\"]", action)
                if match:
                    return match.group(1)
            elif "SELECT" in action.upper():
                # Format: "SELECT model_id FROM ML_Models WHERE model_name = 'Model_Name'"
                match = re.search(r"model_name\s*=\s*['\"]([^'\"]+)['\"]", action, re.IGNORECASE)
                if match:
                    return match.group(1)
            
            # If no pattern matched, try to extract any quoted string
            match = re.search(r"['\"]([^'\"]+)['\"]", action)
            return match.group(1) if match else None
            
        except Exception as e:
            logger.error(f"❌ Failed to extract model from action '{action}': {e}")
            return None

    def _debug_rule_evaluation(self, dataset_info: Dict[str, Any]):
        """Debug why rules aren't matching"""
        logger.info("🔍 DEBUG: Rule Evaluation Analysis")
        logger.info(f"   Dataset: {dataset_info.get('filename', 'unknown')}")
        logger.info(f"   Frequency: {dataset_info.get('frequency')}")
        logger.info(f"   Columns: {dataset_info.get('columns')}")
        logger.info(f"   Row count: {dataset_info.get('row_count')}")
        logger.info(f"   Granularity: {dataset_info.get('granularity')}")
        
        for rule_name, rule in self.selection_rules.items():
            condition = rule.get('condition', '')
            result = self._evaluate_condition(condition, dataset_info)
            logger.info(f"   Rule '{rule_name}': {result} - '{condition}'")    
    
    def _fallback_model_selection(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        """Enhanced fallback model selection with PROPER MODEL RESOLUTION"""
        columns = dataset_info.get('columns', [])
        frequency = dataset_info.get('frequency', '')
        row_count = dataset_info.get('row_count', 0)
        
        # Get available models from repository
        available_models = []
        if self.model_repository:
            available_models = self.model_repository.get_all_active_models()
        
        if not available_models:
            return {
                'selected_model': None,
                'confidence': 0.0,
                'reason': 'No models available in repository',
                'rule_name': 'no_models',
                'model_type': None,
                'source': 'fallback_logic'
            }
        
        # Enhanced heuristic-based selection with actual model names
        if frequency == 'monthly' and any(col in columns for col in ['shop_id', 'store_id']) and row_count >= 12:
            model_name = 'Monthly_Shop_Sales_Forecaster'
            # ✅ FIX: Use repository verification
            if self.model_repository and self.model_repository._verify_model_exists(model_name):
                return {
                    'selected_model': model_name,
                    'confidence': 0.8,
                    'reason': 'Fallback: Monthly shop data detected',
                    'rule_name': 'fallback_monthly_shop',
                    'model_type': 'lightgbm_regression',
                    'source': 'fallback_logic'
                }
        
        elif frequency == 'daily' and any(col in columns for col in ['shop_id', 'store_id']) and row_count >= 30:
            model_name = 'Daily_Shop_Sales_Forecaster'
            if self.model_repository and self.model_repository._verify_model_exists(model_name):
                return {
                    'selected_model': model_name,
                    'confidence': 0.8,
                    'reason': 'Fallback: Daily shop data detected',
                    'rule_name': 'fallback_daily_shop',
                    'model_type': 'lightgbm_regression',
                    'source': 'fallback_logic'
                }
        
        elif frequency == 'daily' and row_count >= 50:
            model_name = 'Supply_Chain_Prophet_Forecaster'
            if self.model_repository and self.model_repository._verify_model_exists(model_name):
                return {
                    'selected_model': model_name,
                    'confidence': 0.7,
                    'reason': 'Fallback: Daily time series data detected',
                    'rule_name': 'fallback_daily_ts',
                    'model_type': 'prophet_time_series',
                    'source': 'fallback_logic'
                }
        
        # Last resort: return first available model that exists
        for model in available_models:
            model_name = model['model_name']
            if self.model_repository and self.model_repository._verify_model_exists(model_name):
                return {
                    'selected_model': model_name,
                    'confidence': 0.5,
                    'reason': 'Fallback: Using first available model',
                    'rule_name': 'fallback_first_available',
                    'model_type': model.get('model_type', 'unknown'),
                    'source': 'fallback_logic'
                }
        
        # Ultimate fallback
        return {
            'selected_model': None,
            'confidence': 0.0,
            'reason': 'No valid models found in fallback',
            'rule_name': 'fallback_failed',
            'model_type': None,
            'source': 'fallback_logic'
        }
    # use shared_utils.py
    # def _sanitize_dataset_info(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
    #     """Remove any non-serializable objects from dataset info"""
    #     sanitized = dataset_info.copy()
        
    #     keys_to_remove = []
    #     for key, value in sanitized.items():
    #         if hasattr(value, '__class__') and 'DataFrame' in str(value.__class__):
    #             keys_to_remove.append(key)
    #         elif hasattr(value, 'dtypes'):
    #             keys_to_remove.append(key)
        
    #     for key in keys_to_remove:
    #         if key in sanitized:
    #             logger.debug(f"Removing non-serializable key: {key}")
    #             del sanitized[key]
        
    #     return sanitized
    
    # use shared_utils.py
    # def _basic_validation(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
    #     """Basic validation when no rules are loaded"""
    #     errors = []
    #     warnings = []
        
    #     row_count = dataset_info.get('row_count', 0)
    #     missing_percentage = dataset_info.get('missing_percentage', 0)
    #     columns = dataset_info.get('columns', [])
        
    #     if row_count < 12:
    #         errors.append("Insufficient data points (minimum 12 required)")
    #     elif row_count < 50:
    #         warnings.append("Limited data points may affect model performance")
        
    #     if missing_percentage > 0.3:
    #         errors.append("Too many missing values (>30%)")
    #     elif missing_percentage > 0.1:
    #         warnings.append("Moderate missing values may affect accuracy")
        
    #     if not any(col in columns for col in ['sales', 'demand', 'quantity']):
    #         warnings.append("No obvious target variable found")
        
    #     if 'date' not in columns:
    #         warnings.append("No date column found")
        
    #     return {
    #         'valid': len(errors) == 0,
    #         'errors': errors,
    #         'warnings': warnings,
    #         'applied_rules': ['basic_validation']
    #     }
    
    def _evaluate_condition(self, condition: str, dataset_info: Dict[str, Any]) -> bool:
        """
        Safely evaluate a rule condition
        FIXED: Properly handles dataset.get() patterns and provides safe evaluation context
        """
        if not condition:
            return False
        
        try:
            # Clean up multi-line conditions - remove comments first
            lines = condition.split('\n')
            cleaned_lines = []
            for line in lines:
                # Remove comments (everything after #)
                if '#' in line:
                    line = line[:line.index('#')]
                cleaned_lines.append(line.strip())
            # Join with spaces, then clean up extra whitespace
            condition = ' '.join(cleaned_lines)
            # Remove extra spaces around operators
            import re
            condition = re.sub(r'\s+', ' ', condition).strip()
            
            # Replace dataset.get('key') with dataset_info.get('key')
            # This handles the YAML syntax properly
            safe_condition = condition.replace("dataset.get(", "dataset_info.get(")
            
            # Create safe evaluation context
            safe_builtins = {
                'any': any, 
                'all': all, 
                'len': len,
                'str': str, 
                'int': int, 
                'float': float,
                'bool': bool, 
                'list': list, 
                'dict': dict,
                'min': min, 
                'max': max,
                'sum': sum,
                'True': True,
                'False': False,
                'None': None
            }
            
            # Safe namespace with only dataset_info
            safe_namespace = {
                "__builtins__": safe_builtins,
                "dataset_info": dataset_info
            }
            
            # TEMPORARY DEBUG: Log the cleaned condition for monthly_lightgbm_forecasting
            if 'monthly' in safe_condition.lower() and 'lightgbm' in safe_condition.lower():
                logger.info(f"SHOP_DETECTION_DEBUG: Cleaned condition (first 500 chars) = {safe_condition[:500]}...")
            
            # Evaluate the condition
            result = eval(safe_condition, safe_namespace)
            
            # TEMPORARY DEBUG: Log result for monthly_lightgbm_forecasting
            if 'monthly' in safe_condition.lower() and 'lightgbm' in safe_condition.lower():
                logger.info(f"SHOP_DETECTION_DEBUG: Eval result = {result} (type: {type(result)})")
            
            return bool(result)
            
        except Exception as e:
            logger.error(f"SHOP_DETECTION_DEBUG: Condition evaluation failed: Error: {str(e)}")
            logger.error(f"SHOP_DETECTION_DEBUG: Condition (first 500 chars): {condition[:500]}...")
            import traceback
            logger.debug(f"SHOP_DETECTION_DEBUG: Traceback: {traceback.format_exc()}")
            return False

    
    
    # use shared_utils.py
    # def _extract_model_name(self, action: str) -> Optional[str]:
    #     """Extract model name from action string"""
    #     import re
        
    #     if not action:
    #         return None
        
    #     patterns = [
    #         r"model_name\s*=\s*['\"]([A-Za-z0-9_]+)['\"]",
    #         r"['\"]([A-Z][A-Za-z0-9_]+Forecaster)['\"]",
    #         r"\b([A-Z][A-Za-z0-9_]+Forecaster)\b",
    #     ]
        
    #     for pattern in patterns:
    #         match = re.search(pattern, action, re.IGNORECASE)
    #         if match:
    #             return match.group(1)
        
    #     return None
    

    def get_rule_statistics(self) -> Dict[str, Any]:
        """Get statistics about loaded rules"""
        return {
            'validation_rules_count': len(self.validation_rules),
            'selection_rules_count': len(self.selection_rules),
            'rules_loaded': self.rules_loaded
        }
    
    # Add this method to your RuleEngine class in rule_engine.py

    def _resolve_model_name(self, rule_model_name: str) -> Optional[str]:
        """
        Resolve rule model names to actual database model names
        UPDATED: Includes new CatBoost and Sklearn models
        """
        
        # Legacy aliases only (YAML should use exact names going forward)
        model_name_mapping = {
            # Legacy Prophet aliases (for backward compatibility)
            'Prophet': 'Supply_Chain_Prophet_Forecaster',
            'prophet_forecaster': 'Supply_Chain_Prophet_Forecaster',
            
            # Legacy LSTM aliases - ARCHIVED: LSTM executor moved to archive/executors/deprecated/
            # Model "LSTM Daily TotalRevenue Forecaster" marked inactive in database (2025-11-16)
            # 'LSTM': 'LSTM Daily TotalRevenue Forecaster',
            # 'LSTM_Daily_Forecaster': 'LSTM Daily TotalRevenue Forecaster',
            
            # Legacy XGBoost alias (if old rules exist)
            'XGBoost': 'XGBoost Multi-Location NumberOfPieces Forecaster',
            
            # NEW: CatBoost aliases
            'CatBoost': 'Monthly_Shop_Sales_Forecaster_CatBoost',
            'catboost': 'Monthly_Shop_Sales_Forecaster_CatBoost',
            
            # NEW: Sklearn aliases
            'Sklearn': 'HistGradientBoostingRegressor',
            'sklearn': 'HistGradientBoostingRegressor',
            'HistGradientBoosting': 'HistGradientBoostingRegressor',
            'Superstore_Weekly': 'HistGradientBoostingRegressor',
            'Superstore_Weekly_Sales_Forecaster': 'HistGradientBoostingRegressor'  # Alias for rule compatibility
        }
        
        # Exact match (most common case after YAML update)
        if rule_model_name in model_name_mapping:
            resolved = model_name_mapping[rule_model_name]
            logger.info(f"🔀 Legacy name resolved: '{rule_model_name}' → '{resolved}'")
            return resolved
        
        # Assume exact database name (NEW BEHAVIOR)
        logger.debug(f"✅ Using exact model name: '{rule_model_name}'")
        return rule_model_name
    
    