# LSTM Model Loading Compatibility Fix

## Issue Summary

The LSTM model (`lstm_totalrevenue_v1.h5`) failed to load with the following error:

```
Error when deserializing class 'InputLayer' using config={'batch_shape': [None, 1, 38], 'dtype': 'float32', ...}.
Exception encountered: Unrecognized keyword arguments: ['batch_shape']
```

## Root Cause

**Keras Version Incompatibility:**
- The model was saved with **Keras 2.x** (or older TensorFlow/Keras version)
- The current environment uses **Keras 3.x** or newer `tf-keras`
- In Keras 3.x, the `batch_shape` parameter was **deprecated and removed** from `InputLayer`
- During deserialization, Keras 3.x cannot recognize the old `batch_shape` config, causing the error

## What Changed

### Before (Old Keras 2.x)
```python
InputLayer(batch_shape=[None, 1, 38], dtype='float32', ...)
```

### After (Keras 3.x)
```python
InputLayer(input_shape=[1, 38], dtype='float32', ...)  # batch_shape removed
```

## Solution Implemented

The fix implements **two fallback methods** for loading old Keras models:

### Method 1: Patch InputLayer.from_config
- Temporarily patches `InputLayer.from_config` to filter out `batch_shape` before deserialization
- Loads the model normally
- Restores the original method after loading

### Method 2: HDF5 Config Extraction
- Extracts model configuration directly from the HDF5 file
- Recursively removes all `batch_shape` entries from layer configs
- Rebuilds the model from the cleaned configuration
- Loads weights from the original file

## Code Location

**File:** `app/services/inference/executors/lstm_executor.py`  
**Method:** `LSTMExecutor.load_model()`

## Testing

The fix should now allow old Keras 2.x models to load in Keras 3.x environments. The model will automatically:
1. Try standard loading first
2. If `batch_shape` error occurs, attempt Method 1
3. If Method 1 fails, attempt Method 2
4. If both fail, raise the original error

## Prevention

For new models:
- Save models with Keras 3.x/TensorFlow 2.15+ to ensure compatibility
- Avoid using `batch_shape` in new models (use `input_shape` instead)
- Test model loading in the target deployment environment before deploying

## References

- [Keras Migration Guide](https://keras.io/guides/migrating_to_keras_3/)
- [TensorFlow/Keras Compatibility](https://www.tensorflow.org/guide/keras/save_and_serialize)

