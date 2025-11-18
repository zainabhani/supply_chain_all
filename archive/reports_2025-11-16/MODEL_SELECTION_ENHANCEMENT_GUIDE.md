# Model Selection Enhancement Guide

## Overview

The model selection system has been enhanced to consider:

1. **Data Size and Time Series Characteristics**
2. **Seasonal Patterns and Trend Strength**
3. **Computational Requirements vs Accuracy Tradeoffs**
4. **User-Specified Preferences or Constraints**

## New Components

### 1. ModelSelectionEnhancer (`model_selection_enhancer.py`)

A comprehensive service that analyzes datasets and scores models based on multiple factors.

#### Key Methods:

- `analyze_time_series_characteristics()` - Analyzes trend, seasonality, volatility
- `score_models_with_enhanced_factors()` - Scores models using all factors
- `get_enhanced_recommendations()` - Returns comprehensive recommendations

#### Time Series Analysis:

**Trend Analysis:**
- Uses Kendall's tau (non-parametric) for trend strength
- Linear regression for trend direction
- Classifies as: `strong`, `moderate`, `weak`, or `none`

**Seasonal Pattern Analysis:**
- Detects monthly and weekly seasonality
- Calculates coefficient of variation for seasonal strength
- Classifies as: `strong`, `moderate`, `weak`, or `none`

**Volatility Analysis:**
- Calculates coefficient of variation
- Classifies as: `low`, `moderate`, `high`, or `very_high`

**Data Size Categorization:**
- `small`: < 30 rows
- `medium`: 30-100 rows
- `large`: 100-1000 rows
- `very_large`: 1000-10000 rows
- `huge`: > 10000 rows

### 2. Model Profiles

Each model has a profile with:

```python
{
    'computational_cost': 'low' | 'medium' | 'high',
    'accuracy_score': 0.0-1.0,
    'best_for': ['feature1', 'feature2', ...],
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

### 3. Scoring System

Models are scored on 4 dimensions (total: 100 points):

#### 1. Data Size Compatibility (0-25 points)
- Checks if data meets minimum requirements
- Evaluates if data is in optimal range
- Penalizes if data exceeds maximum limits
- Considers data size category

#### 2. Time Series Characteristics Match (0-30 points)
- **Seasonality Match (0-15 points):**
  - Strong seasonality + model handles it = 15 points
  - Moderate seasonality + model handles it = 10 points
  - Weak seasonality + model handles it = 5 points
  - Seasonality detected but model doesn't handle = -10 points

- **Trend Match (0-10 points):**
  - Strong trend + model handles it = 10 points
  - Moderate trend + model handles it = 7 points
  - Trend detected but model doesn't handle = -5 points

- **Volatility Match (0-5 points):**
  - High volatility + XGBoost = 5 points bonus
  - NOTE: LSTM removed (archived 2025-11-16) - see archive/docs/old_documentation/

#### 3. Computational vs Accuracy Tradeoff (0-25 points)
- **Base Accuracy Score (0-15 points):**
  - Model's accuracy_score * 15

- **Computational Cost (0-10 points):**
  - Adjusted based on user preferences
  - If `prefer_speed`: favors low cost models
  - If `prefer_accuracy`: favors high accuracy models
  - Otherwise: balanced approach

- **Memory Considerations:**
  - Large datasets (>10K rows) penalize high memory models
  - Large datasets favor low memory models

#### 4. User Preferences (0-20 points)
- **Preferred Model Type (0-15 points):**
  - Matches user's preferred model type

- **Excluded Models:**
  - Completely excludes models in exclusion list

- **Required Features (0-10 points):**
  - Matches user's required features

- **Time Constraints (0-5 points):**
  - Checks if model meets max training time constraint

## Usage

### Basic Usage

```python
from app.services.knowledge_base_services.core.model_selection_enhancer import ModelSelectionEnhancer

enhancer = ModelSelectionEnhancer()

# Analyze time series characteristics
characteristics = enhancer.analyze_time_series_characteristics(
    data=dataframe,
    dataset_info=dataset_info
)

# Get enhanced recommendations
recommendations = enhancer.get_enhanced_recommendations(
    available_models=available_models,
    dataset_info=dataset_info,
    data=dataframe,
    user_preferences={
        'prefer_speed': True,
        'preferred_model_type': 'prophet',
        'excluded_models': ['LSTM Daily TotalRevenue Forecaster']
    }
)
```

### Integration with Rule Engine Service

The `RuleEngineService.get_intelligent_model_recommendations()` method now automatically uses the enhancer if available:

```python
recommendations = rule_engine_service.get_intelligent_model_recommendations(
    dataset_info=dataset_info,
    validation_result=validation_result,
    available_models=available_models,
    data=dataframe,  # Optional: for time series analysis
    user_preferences={
        'prefer_speed': False,
        'prefer_accuracy': True,
        'max_training_time': 1.0  # hours
    }
)
```

### User Preferences Format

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

## Example Output

```python
{
    'time_series_characteristics': {
        'trend_strength': 'moderate',
        'trend_direction': 'increasing',
        'seasonal_strength': 'strong',
        'has_seasonality': True,
        'volatility': 'moderate',
        'data_size_category': 'large'
    },
    'scored_models': [
        {
            'model_name': 'Supply_Chain_Prophet_Forecaster',
            'total_score': 85,
            'confidence': 0.85,
            'status': 'highly_recommended',
            'reasons': [
                '✅ Strong seasonality - model handles seasonality well',
                '✅ Moderate trend - model suitable',
                '✅ Optimal data size: 500 >= 100',
                '✅ Base accuracy score: 0.85'
            ],
            'data_size_score': 20,
            'ts_characteristics_score': 25,
            'computational_score': 20,
            'user_preference_score': 20
        },
        # ... more models
    ],
    'top_recommendation': { ... },
    'recommendation_summary': {
        'total_models_evaluated': 5,
        'highly_recommended': 2,
        'recommended': 2,
        'compatible': 1,
        'not_recommended': 0
    }
}
```

## Benefits

1. **More Accurate Selection:** Considers actual time series patterns, not just metadata
2. **User Control:** Allows users to specify preferences and constraints
3. **Computational Awareness:** Balances accuracy with computational cost
4. **Data-Aware:** Adapts to actual data characteristics, not just rules
5. **Transparent:** Provides detailed reasons for each recommendation

## Migration

The enhanced system is backward compatible. If the enhancer is not available, it falls back to basic scoring. Existing code will continue to work, but will benefit from enhanced recommendations when the enhancer is available.

## Future Enhancements

1. **AutoML Integration:** Automatically test multiple models and select best
2. **Ensemble Recommendations:** Suggest model ensembles for better accuracy
3. **Cost-Aware Selection:** Consider cloud compute costs
4. **Real-Time Adaptation:** Adjust recommendations based on forecast accuracy feedback
5. **Domain-Specific Rules:** Industry-specific model selection rules

