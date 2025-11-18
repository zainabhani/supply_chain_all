# app/services/knowledge_base_services/core/model_selection_enhancer.py
"""
Enhanced Model Selection with Advanced Factors:
- Data size and time series characteristics
- Seasonal patterns and trend strength
- Computational requirements vs accuracy tradeoffs
- User-specified preferences or constraints
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from scipy import stats
from scipy.stats import kendalltau
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class ModelSelectionEnhancer:
    """
    Enhanced model selection considering:
    1. Data size and time series characteristics
    2. Seasonal patterns and trend strength
    3. Computational requirements vs accuracy tradeoffs
    4. User-specified preferences or constraints
    """
    
    def __init__(self):
        # Model characteristics (computational cost, accuracy, best use cases)
        self.model_profiles = {
            'Supply_Chain_Prophet_Forecaster': {
                'computational_cost': 'medium',  # low, medium, high
                'accuracy_score': 0.85,  # 0-1 scale
                'best_for': ['seasonal_patterns', 'trend_analysis', 'missing_data'],
                'min_data_points': 30,
                'optimal_data_points': 100,
                'max_data_points': 10000,  # Beyond this, memory issues
                'handles_seasonality': True,
                'handles_trend': True,
                'handles_missing': True,
                'training_time': 'medium',
                'inference_time': 'fast',
                'memory_usage': 'high'  # For large datasets
            },
            'LSTM Daily TotalRevenue Forecaster': {
                'computational_cost': 'high',
                'accuracy_score': 0.90,
                'best_for': ['complex_patterns', 'long_sequences', 'non_linear'],
                'min_data_points': 50,
                'optimal_data_points': 500,
                'max_data_points': 100000,
                'handles_seasonality': True,
                'handles_trend': True,
                'handles_missing': False,
                'training_time': 'high',
                'inference_time': 'medium',
                'memory_usage': 'medium'
            },
            'Monthly_Shop_Sales_Forecaster': {
                'computational_cost': 'low',
                'accuracy_score': 0.80,
                'best_for': ['feature_rich', 'categorical_features', 'shop_level'],
                'min_data_points': 12,
                'optimal_data_points': 100,
                'max_data_points': 1000000,
                'handles_seasonality': False,
                'handles_trend': True,
                'handles_missing': True,
                'training_time': 'fast',
                'inference_time': 'very_fast',
                'memory_usage': 'low'
            },
            'Daily_Shop_Sales_Forecaster': {
                'computational_cost': 'low',
                'accuracy_score': 0.82,
                'best_for': ['feature_rich', 'categorical_features', 'shop_level'],
                'min_data_points': 30,
                'optimal_data_points': 200,
                'max_data_points': 1000000,
                'handles_seasonality': False,
                'handles_trend': True,
                'handles_missing': True,
                'training_time': 'fast',
                'inference_time': 'very_fast',
                'memory_usage': 'low'
            },
            'XGBoost Multi-Location NumberOfPieces Forecaster': {
                'computational_cost': 'medium',
                'accuracy_score': 0.88,
                'best_for': ['multi_location', 'feature_rich', 'non_linear'],
                'min_data_points': 12,
                'optimal_data_points': 200,
                'max_data_points': 1000000,
                'handles_seasonality': False,
                'handles_trend': True,
                'handles_missing': True,
                'training_time': 'medium',
                'inference_time': 'fast',
                'memory_usage': 'medium'
            }
        }
        
        # Computational cost weights
        self.cost_weights = {
            'low': 1.0,
            'medium': 0.7,
            'high': 0.4
        }
        
        # Accuracy weights
        self.accuracy_weights = {
            'low': 0.3,
            'medium': 0.6,
            'high': 1.0
        }
    
    def analyze_time_series_characteristics(
        self, 
        data: Optional[pd.DataFrame], 
        dataset_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Analyze time series characteristics:
        - Trend strength
        - Seasonal patterns
        - Volatility
        - Data size characteristics
        """
        characteristics = {
            'trend_strength': 'unknown',
            'trend_direction': 'unknown',
            'seasonal_strength': 'unknown',
            'volatility': 'unknown',
            'coefficient_of_variation': 0.0,
            'data_size_category': 'unknown',
            'optimal_model_type': []
        }
        
        if data is None or len(data) == 0:
            logger.warning("⚠️ No data provided for time series analysis")
            return characteristics
        
        # Identify target column
        target_col = self._identify_target_column(data, dataset_info)
        if target_col is None:
            logger.warning("⚠️ Could not identify target column for analysis")
            return characteristics
        
        # Extract time series values
        try:
            values = pd.to_numeric(data[target_col], errors='coerce').dropna()
            if len(values) < 10:
                logger.warning("⚠️ Insufficient data points for analysis")
                return characteristics
            
            # 1. Trend Analysis
            trend_analysis = self._analyze_trend(values)
            characteristics.update(trend_analysis)
            
            # 2. Seasonal Pattern Analysis
            seasonal_analysis = self._analyze_seasonality(data, target_col, dataset_info)
            characteristics.update(seasonal_analysis)
            
            # 3. Volatility Analysis
            volatility_analysis = self._analyze_volatility(values)
            characteristics.update(volatility_analysis)
            
            # 4. Data Size Category
            row_count = dataset_info.get('row_count', len(data))
            characteristics['data_size_category'] = self._categorize_data_size(row_count)
            
            # 5. Optimal Model Type Recommendations
            characteristics['optimal_model_type'] = self._recommend_model_types(characteristics)
            
            logger.info(f"✅ Time series analysis complete: trend={characteristics['trend_strength']}, "
                       f"seasonal={characteristics['seasonal_strength']}, "
                       f"volatility={characteristics['volatility']}")
            
        except Exception as e:
            logger.error(f"❌ Error analyzing time series characteristics: {e}")
        
        return characteristics
    
    def _analyze_trend(self, values: pd.Series) -> Dict[str, Any]:
        """Analyze trend strength and direction"""
        try:
            # Kendall's tau for trend strength (non-parametric, robust)
            n = len(values)
            x = np.arange(n)
            tau, p_value = kendalltau(x, values)
            
            # Linear regression for trend direction
            slope, intercept = np.polyfit(x, values, 1)
            trend_change_pct = (slope * n / np.mean(values)) * 100 if np.mean(values) > 0 else 0
            
            # Classify trend strength
            if abs(tau) > 0.7:
                trend_strength = 'strong'
            elif abs(tau) > 0.4:
                trend_strength = 'moderate'
            elif abs(tau) > 0.2:
                trend_strength = 'weak'
            else:
                trend_strength = 'none'
            
            # Classify trend direction
            if trend_change_pct > 5:
                trend_direction = 'increasing'
            elif trend_change_pct < -5:
                trend_direction = 'decreasing'
            else:
                trend_direction = 'stable'
            
            return {
                'trend_strength': trend_strength,
                'trend_direction': trend_direction,
                'trend_tau': float(tau),
                'trend_p_value': float(p_value),
                'trend_change_pct': float(trend_change_pct),
                'trend_slope': float(slope)
            }
        except Exception as e:
            logger.error(f"Error analyzing trend: {e}")
            return {'trend_strength': 'unknown', 'trend_direction': 'unknown'}
    
    def _analyze_seasonality(
        self, 
        data: pd.DataFrame, 
        target_col: str, 
        dataset_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze seasonal patterns"""
        try:
            # Identify date column
            date_col = self._identify_date_column(data, dataset_info)
            if date_col is None:
                return {'seasonal_strength': 'unknown', 'has_seasonality': False}
            
            # Extract date features
            dates = pd.to_datetime(data[date_col], errors='coerce')
            values = pd.to_numeric(data[target_col], errors='coerce')
            
            # Combine and drop NaN
            df = pd.DataFrame({'date': dates, 'value': values}).dropna()
            if len(df) < 24:  # Need at least 24 points for seasonality
                return {'seasonal_strength': 'unknown', 'has_seasonality': False}
            
            # Extract time features
            df['month'] = df['date'].dt.month
            df['day_of_week'] = df['date'].dt.dayofweek
            df['quarter'] = df['date'].dt.quarter
            
            # Calculate seasonal variation
            # Monthly seasonality
            if len(df) >= 24:
                monthly_avg = df.groupby('month')['value'].mean()
                monthly_std = df.groupby('month')['value'].std()
                monthly_cv = (monthly_std / monthly_avg * 100).mean() if monthly_avg.mean() > 0 else 0
            else:
                monthly_cv = 0
            
            # Weekly seasonality (for daily data)
            if dataset_info.get('frequency') == 'daily' and len(df) >= 14:
                weekly_avg = df.groupby('day_of_week')['value'].mean()
                weekly_std = df.groupby('day_of_week')['value'].std()
                weekly_cv = (weekly_std / weekly_avg * 100).mean() if weekly_avg.mean() > 0 else 0
            else:
                weekly_cv = 0
            
            # Overall seasonal strength
            max_cv = max(monthly_cv, weekly_cv)
            if max_cv > 20:
                seasonal_strength = 'strong'
                has_seasonality = True
            elif max_cv > 10:
                seasonal_strength = 'moderate'
                has_seasonality = True
            elif max_cv > 5:
                seasonal_strength = 'weak'
                has_seasonality = True
            else:
                seasonal_strength = 'none'
                has_seasonality = False
            
            return {
                'seasonal_strength': seasonal_strength,
                'has_seasonality': has_seasonality,
                'monthly_cv': float(monthly_cv),
                'weekly_cv': float(weekly_cv)
            }
        except Exception as e:
            logger.error(f"Error analyzing seasonality: {e}")
            return {'seasonal_strength': 'unknown', 'has_seasonality': False}
    
    def _analyze_volatility(self, values: pd.Series) -> Dict[str, Any]:
        """Analyze volatility and coefficient of variation"""
        try:
            mean_val = values.mean()
            std_val = values.std()
            cv = (std_val / mean_val * 100) if mean_val > 0 else 0
            
            if cv < 10:
                volatility = 'low'
            elif cv < 25:
                volatility = 'moderate'
            elif cv < 50:
                volatility = 'high'
            else:
                volatility = 'very_high'
            
            return {
                'volatility': volatility,
                'coefficient_of_variation': float(cv),
                'std': float(std_val),
                'mean': float(mean_val)
            }
        except Exception as e:
            logger.error(f"Error analyzing volatility: {e}")
            return {'volatility': 'unknown', 'coefficient_of_variation': 0.0}
    
    def _categorize_data_size(self, row_count: int) -> str:
        """Categorize data size"""
        if row_count < 30:
            return 'small'
        elif row_count < 100:
            return 'medium'
        elif row_count < 1000:
            return 'large'
        elif row_count < 10000:
            return 'very_large'
        else:
            return 'huge'
    
    def _recommend_model_types(self, characteristics: Dict[str, Any]) -> List[str]:
        """Recommend model types based on characteristics"""
        recommendations = []
        
        # Strong seasonality → Prophet
        if characteristics.get('seasonal_strength') in ['strong', 'moderate']:
            recommendations.append('prophet')
        
        # Strong trend → Prophet or LSTM
        if characteristics.get('trend_strength') in ['strong', 'moderate']:
            recommendations.append('prophet')
            recommendations.append('lstm')
        
        # High volatility → LSTM or XGBoost
        if characteristics.get('volatility') in ['high', 'very_high']:
            recommendations.append('lstm')
            recommendations.append('xgboost')
        
        # Large data size → LightGBM or XGBoost
        if characteristics.get('data_size_category') in ['very_large', 'huge']:
            recommendations.append('lightgbm')
            recommendations.append('xgboost')
        
        return list(set(recommendations))  # Remove duplicates
    
    def _identify_target_column(self, data: pd.DataFrame, dataset_info: Dict[str, Any]) -> Optional[str]:
        """Identify target column"""
        # Try common target column names
        target_candidates = ['y', 'sales', 'demand', 'revenue', 'value', 'quantity', 
                           'item_cnt_day', 'TotalRevenue', 'NumberOfPieces']
        
        for col in data.columns:
            if col.lower() in [c.lower() for c in target_candidates]:
                return col
        
        # Fallback: first numeric column
        for col in data.columns:
            if pd.api.types.is_numeric_dtype(data[col]):
                return col
        
        return None
    
    def _identify_date_column(self, data: pd.DataFrame, dataset_info: Dict[str, Any]) -> Optional[str]:
        """Identify date column"""
        date_candidates = ['ds', 'date', 'timestamp', 'datetime', 'Date', 'Time']
        
        for col in data.columns:
            if col in date_candidates or 'date' in col.lower() or 'time' in col.lower():
                return col
        
        return None
    
    def score_models_with_enhanced_factors(
        self,
        available_models: List[Dict[str, Any]],
        dataset_info: Dict[str, Any],
        time_series_characteristics: Dict[str, Any],
        user_preferences: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Score models considering:
        1. Data size and time series characteristics
        2. Seasonal patterns and trend strength
        3. Computational requirements vs accuracy tradeoffs
        4. User-specified preferences or constraints
        """
        if user_preferences is None:
            user_preferences = {}
        
        scored_models = []
        
        for model in available_models:
            model_name = model.get('model_name', 'Unknown')
            
            if model_name not in self.model_profiles:
                logger.warning(f"⚠️ Model profile not found for: {model_name}")
                continue
            
            profile = self.model_profiles[model_name]
            score = 0.0
            reasons = []
            penalties = []
            
            # 1. Data Size Compatibility (0-25 points)
            data_size_score = self._score_data_size_compatibility(
                model_name, profile, dataset_info, time_series_characteristics
            )
            score += data_size_score['score']
            reasons.extend(data_size_score['reasons'])
            if data_size_score.get('penalties'):
                penalties.extend(data_size_score['penalties'])
            
            # 2. Time Series Characteristics Match (0-30 points)
            ts_score = self._score_time_series_match(
                model_name, profile, time_series_characteristics
            )
            score += ts_score['score']
            reasons.extend(ts_score['reasons'])
            
            # 3. Computational vs Accuracy Tradeoff (0-25 points)
            comp_score = self._score_computational_tradeoff(
                model_name, profile, dataset_info, user_preferences
            )
            score += comp_score['score']
            reasons.extend(comp_score['reasons'])
            
            # 4. User Preferences (0-20 points)
            user_score = self._score_user_preferences(
                model_name, profile, user_preferences
            )
            score += user_score['score']
            reasons.extend(user_score['reasons'])
            
            # Apply penalties
            for penalty in penalties:
                score *= penalty
            
            # Normalize score to 0-100
            score = min(100, max(0, score))
            
            scored_models.append({
                'model_name': model_name,
                'model_type': model.get('model_type', 'unknown'),
                'total_score': score,
                'confidence': min(score / 100, 0.95),
                'reasons': reasons,
                'penalties': penalties,
                'data_size_score': data_size_score['score'],
                'ts_characteristics_score': ts_score['score'],
                'computational_score': comp_score['score'],
                'user_preference_score': user_score['score'],
                'status': 'highly_recommended' if score >= 70 else 'recommended' if score >= 50 else 'compatible' if score >= 30 else 'not_recommended'
            })
        
        # Sort by total score
        scored_models.sort(key=lambda x: x['total_score'], reverse=True)
        
        logger.info(f"✅ Scored {len(scored_models)} models with enhanced factors")
        return scored_models
    
    def _score_data_size_compatibility(
        self,
        model_name: str,
        profile: Dict[str, Any],
        dataset_info: Dict[str, Any],
        characteristics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Score based on data size compatibility"""
        score = 0
        reasons = []
        penalties = []
        
        row_count = dataset_info.get('row_count', 0)
        data_size_category = characteristics.get('data_size_category', 'unknown')
        
        min_points = profile.get('min_data_points', 0)
        optimal_points = profile.get('optimal_data_points', 0)
        max_points = profile.get('max_data_points', float('inf'))
        
        # Check minimum requirement
        if row_count < min_points:
            reasons.append(f"⚠️ Insufficient data: {row_count} < {min_points} required")
            penalties.append(0.5)  # 50% penalty
        elif row_count >= optimal_points:
            score += 20
            reasons.append(f"✅ Optimal data size: {row_count} >= {optimal_points}")
        elif row_count >= min_points:
            # Linear interpolation between min and optimal
            ratio = (row_count - min_points) / max(optimal_points - min_points, 1)
            score += 10 + (10 * ratio)
            reasons.append(f"✅ Adequate data size: {row_count} points")
        
        # Check maximum limit (especially for Prophet)
        if row_count > max_points:
            score -= 15
            penalties.append(0.7)  # 30% penalty
            reasons.append(f"⚠️ Data exceeds optimal limit: {row_count} > {max_points}")
        
        # Data size category bonus
        if data_size_category == 'medium' or data_size_category == 'large':
            score += 5
            reasons.append(f"✅ Good data size category: {data_size_category}")
        
        return {'score': max(0, score), 'reasons': reasons, 'penalties': penalties}
    
    def _score_time_series_match(
        self,
        model_name: str,
        profile: Dict[str, Any],
        characteristics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Score based on time series characteristics match"""
        score = 0
        reasons = []
        
        # Seasonality match
        has_seasonality = characteristics.get('has_seasonality', False)
        seasonal_strength = characteristics.get('seasonal_strength', 'none')
        handles_seasonality = profile.get('handles_seasonality', False)
        
        if has_seasonality and handles_seasonality:
            if seasonal_strength == 'strong':
                score += 15
                reasons.append("✅ Strong seasonality - model handles seasonality well")
            elif seasonal_strength == 'moderate':
                score += 10
                reasons.append("✅ Moderate seasonality - model suitable")
            else:
                score += 5
                reasons.append("✅ Weak seasonality detected")
        elif has_seasonality and not handles_seasonality:
            score -= 10
            reasons.append("⚠️ Seasonality detected but model doesn't handle it well")
        
        # Trend match
        trend_strength = characteristics.get('trend_strength', 'none')
        handles_trend = profile.get('handles_trend', False)
        
        if trend_strength in ['strong', 'moderate'] and handles_trend:
            if trend_strength == 'strong':
                score += 10
                reasons.append("✅ Strong trend - model handles trends well")
            else:
                score += 7
                reasons.append("✅ Moderate trend - model suitable")
        elif trend_strength in ['strong', 'moderate'] and not handles_trend:
            score -= 5
            reasons.append("⚠️ Trend detected but model may not capture it well")
        
        # Volatility match
        volatility = characteristics.get('volatility', 'unknown')
        if volatility in ['high', 'very_high']:
            # LSTM and XGBoost handle volatility better
            if 'lstm' in model_name.lower() or 'xgboost' in model_name.lower():
                score += 5
                reasons.append("✅ High volatility - model handles non-linear patterns")
        
        return {'score': max(0, score), 'reasons': reasons}
    
    def _score_computational_tradeoff(
        self,
        model_name: str,
        profile: Dict[str, Any],
        dataset_info: Dict[str, Any],
        user_preferences: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Score based on computational cost vs accuracy tradeoff"""
        score = 0
        reasons = []
        
        computational_cost = profile.get('computational_cost', 'medium')
        accuracy_score = profile.get('accuracy_score', 0.5)
        row_count = dataset_info.get('row_count', 0)
        
        # User preference for speed vs accuracy
        prefer_speed = user_preferences.get('prefer_speed', False)
        prefer_accuracy = user_preferences.get('prefer_accuracy', False)
        
        # Base accuracy score (0-15 points)
        score += accuracy_score * 15
        reasons.append(f"✅ Base accuracy score: {accuracy_score:.2f}")
        
        # Computational cost adjustment (0-10 points)
        cost_weight = self.cost_weights.get(computational_cost, 0.7)
        
        if prefer_speed:
            # Favor low computational cost
            if computational_cost == 'low':
                score += 10
                reasons.append("✅ Low computational cost - fast inference")
            elif computational_cost == 'high':
                score -= 5
                reasons.append("⚠️ High computational cost - slower inference")
        elif prefer_accuracy:
            # Favor higher accuracy models
            if accuracy_score > 0.85:
                score += 10
                reasons.append("✅ High accuracy model")
            elif accuracy_score < 0.75:
                score -= 5
                reasons.append("⚠️ Lower accuracy model")
        else:
            # Balanced approach
            score += cost_weight * 10
            reasons.append(f"✅ Balanced computational cost: {computational_cost}")
        
        # Memory considerations for large datasets
        memory_usage = profile.get('memory_usage', 'medium')
        if row_count > 10000 and memory_usage == 'high':
            score -= 10
            reasons.append("⚠️ High memory usage for large dataset")
        elif row_count > 10000 and memory_usage == 'low':
            score += 5
            reasons.append("✅ Low memory usage - suitable for large data")
        
        return {'score': max(0, score), 'reasons': reasons}
    
    def _score_user_preferences(
        self,
        model_name: str,
        profile: Dict[str, Any],
        user_preferences: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Score based on user-specified preferences or constraints"""
        score = 0
        reasons = []
        
        # Preferred model type
        preferred_model_type = user_preferences.get('preferred_model_type', None)
        if preferred_model_type:
            model_type = profile.get('model_type', 'unknown')
            if preferred_model_type.lower() in model_name.lower() or \
               preferred_model_type.lower() in str(model_type).lower():
                score += 15
                reasons.append(f"✅ Matches preferred model type: {preferred_model_type}")
        
        # Excluded models
        excluded_models = user_preferences.get('excluded_models', [])
        if model_name in excluded_models:
            score = 0  # Completely exclude
            reasons.append(f"❌ Model excluded by user preference")
            return {'score': 0, 'reasons': reasons}
        
        # Required features
        required_features = user_preferences.get('required_features', [])
        best_for = profile.get('best_for', [])
        if required_features:
            matches = sum(1 for req in required_features if req in best_for)
            if matches > 0:
                score += (matches / len(required_features)) * 10
                reasons.append(f"✅ Matches {matches}/{len(required_features)} required features")
        
        # Time constraints
        max_training_time = user_preferences.get('max_training_time', None)
        if max_training_time:
            training_time = profile.get('training_time', 'medium')
            time_map = {'very_fast': 0.1, 'fast': 0.5, 'medium': 1.0, 'high': 2.0}
            estimated_time = time_map.get(training_time, 1.0)
            if estimated_time <= max_training_time:
                score += 5
                reasons.append("✅ Meets training time constraint")
            else:
                score -= 5
                reasons.append("⚠️ Exceeds training time constraint")
        
        return {'score': max(0, score), 'reasons': reasons}
    
    def get_enhanced_recommendations(
        self,
        available_models: List[Dict[str, Any]],
        dataset_info: Dict[str, Any],
        data: Optional[pd.DataFrame] = None,
        user_preferences: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Get comprehensive model recommendations with all enhanced factors
        """
        # Analyze time series characteristics
        time_series_characteristics = self.analyze_time_series_characteristics(data, dataset_info)
        
        # Score models
        scored_models = self.score_models_with_enhanced_factors(
            available_models,
            dataset_info,
            time_series_characteristics,
            user_preferences
        )
        
        # Get top recommendation
        top_model = scored_models[0] if scored_models else None
        
        return {
            'time_series_characteristics': time_series_characteristics,
            'scored_models': scored_models,
            'top_recommendation': top_model,
            'recommendation_summary': {
                'total_models_evaluated': len(scored_models),
                'highly_recommended': len([m for m in scored_models if m['status'] == 'highly_recommended']),
                'recommended': len([m for m in scored_models if m['status'] == 'recommended']),
                'compatible': len([m for m in scored_models if m['status'] == 'compatible']),
                'not_recommended': len([m for m in scored_models if m['status'] == 'not_recommended'])
            }
        }

