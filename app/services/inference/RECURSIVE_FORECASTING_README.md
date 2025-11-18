# Recursive Multi-Step Time Series Forecasting

This module provides a comprehensive, production-ready implementation of recursive multi-step time series forecasting with proper temporal feature handling and forecast validation.

## Features

✅ **Uses Only Most Recent Data Point**: Starting point is always the most recent historical period  
✅ **Recursive Prediction Generation**: Generates predictions for all future time points recursively  
✅ **Proper Temporal Feature Handling**: Updates date-based, lag, rolling, and derived features for each future step  
✅ **Comprehensive Forecast Validation**: Validates forecast realism with multiple checks  

## Quick Start

```python
from app.services.inference.recursive_forecasting import create_recursive_forecaster

# Create forecaster
forecaster = create_recursive_forecaster(
    model=trained_model,
    frequency='monthly',
    target_col='sales',
    date_col='date',
    expected_features=model.feature_names_in_
)

# Generate forecast with validation
predictions, validation_result = forecaster.forecast(
    data=historical_data,
    horizon=12,
    validate_realism=True
)

# Check validation results
if validation_result.is_valid:
    print(f"✅ Forecast validated (score: {validation_result.validation_score:.2f})")
else:
    print("⚠️ Validation issues detected:")
    for warning in validation_result.warnings:
        print(f"   - {warning}")
```

## Architecture

### Core Components

1. **RecursiveForecaster Class**: Main forecasting engine
   - Handles recursive prediction loop
   - Manages feature updates for each step
   - Performs forecast validation

2. **ForecastValidationResult**: Validation output
   - Validation score (0.0 to 1.0)
   - Warnings and errors
   - Detailed statistics and checks

### Recursive Forecasting Process

```
┌─────────────────────────────────────────────────────────┐
│ 1. Prepare Starting Point                                │
│    └─> Use ONLY the most recent data point              │
└─────────────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────┐
│ 2. Generate Future Dates                                │
│    └─> Create dates for each forecast period             │
└─────────────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────┐
│ 3. Initialize Historical Context                         │
│    └─> Extract historical values for lag features       │
└─────────────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────┐
│ 4. Recursive Forecasting Loop                            │
│    For each future period:                               │
│    ├─> Prepare prediction row                           │
│    ├─> Generate prediction                              │
│    ├─> Validate individual prediction                   │
│    └─> Update features for next period                  │
│         ├─> Update temporal features                    │
│         ├─> Update lag features                         │
│         ├─> Update rolling statistics                   │
│         └─> Update derived features                     │
└─────────────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────────┐
│ 5. Validate Forecast Realism                             │
│    ├─> Prediction statistics                            │
│    ├─> Clustering detection                             │
│    ├─> Historical comparison                            │
│    ├─> Trend continuity                                 │
│    ├─> Volatility consistency                           │
│    └─> Anomaly detection                                │
└─────────────────────────────────────────────────────────┘
```

## Key Methods

### `forecast(data, horizon, validate_realism=True)`

Main method to generate recursive forecasts.

**Parameters:**
- `data`: Historical data DataFrame (must include date and target columns)
- `horizon`: Number of future periods to forecast
- `validate_realism`: Whether to perform forecast realism validation

**Returns:**
- `Tuple[List[float], ForecastValidationResult]`: Predictions and validation results

### `_recursive_forecast_loop(...)`

Core recursive forecasting loop. For each future period:
1. Prepares prediction row with updated features
2. Generates prediction using model
3. Validates individual prediction
4. Updates features for next period

### `_update_features_for_next_period(...)`

Updates all features for the next forecasting period:
- **Temporal features**: year, month, day, cyclical encoding, seasonal indicators
- **Lag features**: Using prediction history
- **Rolling statistics**: mean, std, median from prediction history
- **Derived features**: trend, momentum, YoY growth, expanding statistics

## Forecast Validation

The module performs comprehensive validation checks:

### 1. **Prediction Statistics Validation**
- Mean, median, std, min, max, range
- Logs detailed statistics for analysis

### 2. **Clustering Detection**
- Detects if predictions cluster around similar values
- Warns if < 10% unique values (rounded to 2 decimals)
- Indicates potential model issues

### 3. **Historical Comparison**
- Compares prediction mean/std with historical data
- Flags significant differences (>50% change)
- Checks range consistency

### 4. **Trend Continuity**
- Analyzes trend changes between first and second half of forecast
- Warns about extreme trend changes (>100%)

### 5. **Volatility Consistency**
- Compares coefficient of variation (CV) with historical data
- Flags inconsistent volatility patterns

### 6. **Anomaly Detection**
- Identifies outliers using z-scores (>3 standard deviations)
- Warns if >20% of predictions are anomalies

### 7. **Negative Values Check**
- Ensures predictions are non-negative (for business metrics)
- Errors if negative values detected

### 8. **Zero Variance Check**
- Detects if all predictions are identical
- Warns about potential model issues

### Validation Score

Validation score ranges from 0.0 to 1.0:
- **1.0**: Perfect validation (no warnings or errors)
- **0.5-0.9**: Passed with warnings
- **< 0.5**: Failed validation

## Temporal Feature Updates

The module properly handles temporal features for each future step:

### Basic Temporal Features
- `year`, `month`, `day`, `quarter`, `week_of_year`
- `day_of_week`, `is_weekend`

### Cyclical Encoding
- `day_sin`, `day_cos` (weekly seasonality)
- `month_sin`, `month_cos` (annual seasonality)

### Seasonal Indicators
- `is_month_start`, `is_month_end`
- `is_q4`, `is_year_start`, `is_year_end`

### Lag Features
Automatically updates based on prediction history:
- For monthly: lags 1, 2, 3, 6, 12
- For weekly: lags 1, 2, 4, 8, 13, 52
- For daily: lags 1, 2, 3, 7, 14, 21, 30

### Rolling Statistics
Calculated from prediction history:
- Rolling mean, std, median
- Windows: 3, 6, 7, 12 (monthly) or 4, 8, 13, 26 (weekly)

### Derived Features
- Trend (e.g., `monthly_trend_3m`)
- Momentum (difference from previous period)
- YoY growth (year-over-year comparison)
- Expanding statistics (expanding mean, std)

## Usage Examples

### Example 1: Basic Usage

```python
from app.services.inference.recursive_forecasting import create_recursive_forecaster

forecaster = create_recursive_forecaster(
    model=trained_model,
    frequency='monthly',
    target_col='sales',
    date_col='date'
)

predictions, validation = forecaster.forecast(data, horizon=12)
```

### Example 2: With Custom Features

```python
forecaster = create_recursive_forecaster(
    model=trained_model,
    frequency='monthly',
    target_col='sales',
    date_col='date',
    expected_features=['feature1', 'feature2', 'lag_1', 'roll_mean_3'],
    categorical_features=['category', 'region']
)

predictions, validation = forecaster.forecast(data, horizon=12, validate_realism=True)
```

### Example 3: Integration with Executors

```python
# Inside LightGBM executor or similar
from app.services.inference.recursive_forecasting import create_recursive_forecaster

# Create forecaster using executor's model and metadata
forecaster = create_recursive_forecaster(
    model=self.model,
    frequency=self.metadata.frequency,
    target_col=self.metadata.target_column,
    date_col=date_col,
    expected_features=expected_features,
    categorical_features=found_categorical
)

# Generate forecast
predictions, validation_result = forecaster.forecast(
    data=preprocessed_data,
    horizon=horizon,
    validate_realism=True
)

# Add validation metadata to executor result
result.metadata['forecast_validation'] = {
    'is_valid': validation_result.is_valid,
    'validation_score': validation_result.validation_score,
    'warnings': validation_result.warnings,
    'errors': validation_result.errors
}
```

### Example 4: Custom Validation Rules

```python
from app.services.inference.recursive_forecasting import RecursiveForecaster

class CustomRecursiveForecaster(RecursiveForecaster):
    def _validate_forecast_realism(self, predictions, historical_values, horizon):
        # Call parent validation
        validation_result = super()._validate_forecast_realism(
            predictions, historical_values, horizon
        )
        
        # Add custom business rules
        # ... custom validation logic ...
        
        return validation_result
```

## Best Practices

1. **Always Use Most Recent Data**: The module automatically uses the last row as starting point. Ensure your data is sorted by date.

2. **Provide Expected Features**: If your model has a specific feature schema, provide `expected_features` to ensure proper feature alignment.

3. **Enable Validation**: Always use `validate_realism=True` in production to catch forecast issues early.

4. **Check Validation Results**: Review warnings and errors to understand forecast quality.

5. **Handle Validation Failures**: If validation fails, investigate warnings before using forecasts.

6. **Match Frequency**: Ensure `frequency` parameter matches your data's actual frequency.

## Integration with Existing Executors

To integrate with existing executors (LightGBM, XGBoost, etc.):

1. Import the module:
   ```python
   from app.services.inference.recursive_forecasting import create_recursive_forecaster
   ```

2. Replace or enhance existing `_recursive_forecast` method:
   ```python
   forecaster = create_recursive_forecaster(
       model=self.model,
       frequency=self.metadata.frequency,
       target_col=self.metadata.target_column,
       date_col=date_col,
       expected_features=expected_features,
       categorical_features=found_categorical
   )
   
   predictions, validation = forecaster.forecast(data, horizon)
   ```

3. Add validation metadata to results:
   ```python
   result.metadata['forecast_validation'] = validation_result.details
   ```

## Validation Warnings and Errors

### Common Warnings

- **Clustering Detected**: Predictions are too similar. Check if model is learning properly.
- **Mean Difference**: Prediction mean differs significantly from historical mean. May indicate bias.
- **Volatility Mismatch**: Prediction volatility inconsistent with historical volatility.
- **Extreme Trend**: Large trend changes may be unrealistic.

### Common Errors

- **Negative Predictions**: Business metrics should be non-negative. Check target variable.
- **No Predictions**: Forecast generation failed. Check model and data.

## Performance Considerations

- **Efficient Feature Updates**: Features are updated incrementally, not recalculated from scratch.
- **Minimal Memory Usage**: Only stores necessary prediction history for lag/rolling features.
- **Fast Validation**: Validation checks are optimized and run in O(n) time.

## Limitations

1. **Assumes Stationarity**: Large distribution shifts may cause issues.
2. **Lag Window**: Limited by historical data available for lag features.
3. **Model Dependency**: Requires model to handle feature updates correctly.

## Troubleshooting

### Issue: Predictions clustering around single value
**Solution**: Check model quality, feature importance, and data preprocessing.

### Issue: Extreme predictions
**Solution**: Enable individual prediction validation, check feature scaling.

### Issue: Validation failures
**Solution**: Review warnings, check data quality, investigate model performance.

## Future Enhancements

- Support for exogenous variables
- Confidence interval generation
- Ensemble forecasting
- Adaptive horizon selection
- Online learning updates

## License

See project LICENSE file.

## Contact

For questions or issues, please contact the development team.

