# Model Selection Logic Improvements - Summary

## Overview

The model selection system has been significantly enhanced to consider multiple sophisticated factors beyond simple rule matching.

## Key Improvements

### 1. **Data Size and Time Series Characteristics Analysis**

**New Capabilities:**
- **Trend Analysis:** Uses Kendall's tau (non-parametric) to detect trend strength and direction
  - Classifies as: `strong`, `moderate`, `weak`, or `none`
  - Detects increasing, decreasing, or stable trends
  
- **Seasonal Pattern Detection:** Analyzes monthly and weekly seasonality
  - Calculates coefficient of variation for seasonal strength
  - Classifies as: `strong`, `moderate`, `weak`, or `none`
  
- **Volatility Analysis:** Measures data variability
  - Classifies as: `low`, `moderate`, `high`, or `very_high`
  
- **Data Size Categorization:**
  - `small`: < 30 rows
  - `medium`: 30-100 rows
  - `large`: 100-1000 rows
  - `very_large`: 1000-10000 rows
  - `huge`: > 10000 rows

**Impact:** Models are now selected based on actual data patterns, not just metadata.

---

### 2. **Seasonal Patterns and Trend Strength Matching**

**Scoring System:**
- **Seasonality Match (0-15 points):**
  - Strong seasonality + model handles it = 15 points
  - Moderate seasonality + model handles it = 10 points
  - Weak seasonality + model handles it = 5 points
  - Seasonality detected but model doesn't handle = -10 points penalty

- **Trend Match (0-10 points):**
  - Strong trend + model handles it = 10 points
  - Moderate trend + model handles it = 7 points
  - Trend detected but model doesn't handle = -5 points penalty

- **Volatility Match (0-5 points):**
  - High volatility + XGBoost = 5 points bonus
  - NOTE: LSTM removed (archived 2025-11-16) - see archive/docs/old_documentation/

**Impact:** Prophet is now correctly prioritized for seasonal data, while XGBoost is preferred for high volatility.

---

### 3. **Computational Requirements vs Accuracy Tradeoffs**

**Model Profiles:**
Each model now has a comprehensive profile:
```python
{
    'computational_cost': 'low' | 'medium' | 'high',
    'accuracy_score': 0.0-1.0,
    'min_data_points': int,
    'optimal_data_points': int,
    'max_data_points': int,
    'handles_seasonality': bool,
    'handles_trend': bool,
    'handles_missing': bool,
    'training_time': 'very_fast' | 'fast' | 'medium' | 'high',
    'inference_time': 'very_fast' | 'fast' | 'medium' | 'high',
    'memory_usage': 'low' | 'medium' | 'high'
}
```

**Scoring (0-25 points):**
- **Base Accuracy Score (0-15 points):** Model's accuracy_score * 15
- **Computational Cost (0-10 points):** Adjusted based on user preferences
  - If `prefer_speed`: favors low cost models
  - If `prefer_accuracy`: favors high accuracy models
  - Otherwise: balanced approach
- **Memory Considerations:** Large datasets penalize high memory models

**Impact:** Users can now balance speed vs accuracy, and the system automatically avoids memory-intensive models for large datasets.

---

### 4. **User-Specified Preferences or Constraints**

**Supported Preferences:**
```python
user_preferences = {
    # Speed vs Accuracy
    'prefer_speed': bool,  # Favor fast models
    'prefer_accuracy': bool,  # Favor accurate models
    
    # Model Type
    'preferred_model_type': str,  # e.g., 'prophet', 'xgboost', 'lightgbm', 'catboost', 'sklearn'
    'excluded_models': List[str],  # Models to exclude
    
    # Features
    'required_features': List[str],  # e.g., ['seasonal_patterns', 'trend_analysis']
    
    # Constraints
    'max_training_time': float  # Maximum training time in hours
}
```

**Scoring (0-20 points):**
- **Preferred Model Type (0-15 points):** Matches user's preferred model type
- **Excluded Models:** Completely excludes models in exclusion list
- **Required Features (0-10 points):** Matches user's required features
- **Time Constraints (0-5 points):** Checks if model meets max training time constraint

**Impact:** Users have full control over model selection, allowing them to specify constraints and preferences.

---

## Complete Scoring System

Models are now scored on **4 dimensions (total: 100 points):**

1. **Data Size Compatibility (0-25 points)**
   - Checks minimum/optimal/maximum data requirements
   - Considers data size category

2. **Time Series Characteristics Match (0-30 points)**
   - Seasonality match (0-15)
   - Trend match (0-10)
   - Volatility match (0-5)

3. **Computational vs Accuracy Tradeoff (0-25 points)**
   - Base accuracy (0-15)
   - Computational cost (0-10)
   - Memory considerations

4. **User Preferences (0-20 points)**
   - Preferred model type (0-15)
   - Required features (0-10)
   - Time constraints (0-5)

**Final Status Classification:**
- `highly_recommended`: score >= 70
- `recommended`: score >= 50
- `compatible`: score >= 30
- `not_recommended`: score < 30

---

## Integration Points

### 1. RuleEngineService
The `get_intelligent_model_recommendations()` method now automatically uses the enhancer:
```python
recommendations = rule_engine_service.get_intelligent_model_recommendations(
    dataset_info=dataset_info,
    validation_result=validation_result,
    available_models=available_models,
    data=dataframe,  # Optional: for time series analysis
    user_preferences=user_preferences  # Optional: user constraints
)
```

### 2. SupplyChainService
The `_create_fallback_recommendations()` method now uses enhanced selection:
- Automatically analyzes time series characteristics
- Scores models using all factors
- Falls back to basic logic if enhancer unavailable

---

## Example Use Cases

### Use Case 1: Seasonal Sales Data
**Input:**
- Dataset with strong monthly seasonality
- 500 rows of daily sales data
- User prefers accuracy over speed

**Result:**
- Prophet scores highest (85 points)
  - Strong seasonality match: +15
  - Optimal data size: +20
  - High accuracy: +15
  - User preference for accuracy: +10

### Use Case 2: Large Granular Dataset
**Input:**
- 50,000 rows of transaction-level data
- High volatility
- User prefers speed

**Result:**
- LightGBM scores highest (78 points)
  - Large data size: +20
  - Low computational cost: +10
  - User preference for speed: +15
  - Prophet penalized for memory usage: -10

### Use Case 3: User Constraints
**Input:**
- Dataset with moderate trend
- User excludes Prophet
- User requires fast training (< 1 hour)

**Result:**
- NOTE: LSTM model archived (2025-11-16) - see archive/docs/old_documentation/
- Prophet excluded by user
- LightGBM or XGBoost selected based on other factors

---

## Benefits

1. **More Accurate Selection:** Considers actual time series patterns, not just metadata
2. **User Control:** Allows users to specify preferences and constraints
3. **Computational Awareness:** Balances accuracy with computational cost
4. **Data-Aware:** Adapts to actual data characteristics, not just rules
5. **Transparent:** Provides detailed reasons for each recommendation
6. **Backward Compatible:** Falls back to basic logic if enhancer unavailable

---

## Files Created/Modified

### New Files:
1. `app/services/knowledge_base_services/core/model_selection_enhancer.py`
   - Complete enhanced selection system
   - Time series analysis
   - Model scoring

2. `MODEL_SELECTION_ENHANCEMENT_GUIDE.md`
   - Comprehensive documentation
   - Usage examples
   - API reference

3. `MODEL_SELECTION_IMPROVEMENTS_SUMMARY.md` (this file)
   - Summary of improvements
   - Use cases
   - Benefits

### Modified Files:
1. `app/services/knowledge_base_services/core/rule_engine_service.py`
   - Enhanced `get_intelligent_model_recommendations()` method
   - Added `_get_basic_recommendations()` fallback

2. `app/services/knowledge_base_services/core/supply_chain_service.py`
   - Enhanced `_create_fallback_recommendations()` method
   - Integrated enhanced selection

---

## Future Enhancements

1. **AutoML Integration:** Automatically test multiple models and select best
2. **Ensemble Recommendations:** Suggest model ensembles for better accuracy
3. **Cost-Aware Selection:** Consider cloud compute costs
4. **Real-Time Adaptation:** Adjust recommendations based on forecast accuracy feedback
5. **Domain-Specific Rules:** Industry-specific model selection rules

---

## Testing

To test the enhanced selection:

```python
from app.services.knowledge_base_services.core.model_selection_enhancer import ModelSelectionEnhancer

enhancer = ModelSelectionEnhancer()

# Analyze your data
characteristics = enhancer.analyze_time_series_characteristics(
    data=your_dataframe,
    dataset_info=your_dataset_info
)

print(f"Trend: {characteristics['trend_strength']}")
print(f"Seasonality: {characteristics['seasonal_strength']}")
print(f"Volatility: {characteristics['volatility']}")

# Get recommendations
recommendations = enhancer.get_enhanced_recommendations(
    available_models=available_models,
    dataset_info=your_dataset_info,
    data=your_dataframe,
    user_preferences={
        'prefer_accuracy': True,
        'excluded_models': []
    }
)

# View top recommendation
print(f"Top Model: {recommendations['top_recommendation']['model_name']}")
print(f"Score: {recommendations['top_recommendation']['total_score']}")
print(f"Reasons: {recommendations['top_recommendation']['reasons']}")
```

---

## Conclusion

The enhanced model selection system provides a comprehensive, data-driven approach to model selection that considers:
- Actual time series patterns (trend, seasonality, volatility)
- Data size characteristics
- Computational tradeoffs
- User preferences and constraints

This results in more accurate model recommendations that are tailored to both the data characteristics and user requirements.

