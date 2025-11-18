# Deprecated Executors

This directory contains executor implementations that are no longer used or have been replaced.

## Archived Executors

### lstm_executor_2025-11-16.py

**Original Location:** `app/services/inference/executors/lstm_executor.py`

**Reason for Archival:**
- LSTM support was disabled due to:
  - Keras/TensorFlow version compatibility issues
  - Model loading errors with newer dependency versions
  - Limited use case compared to other model types
  - Maintenance burden for sequence models

**Status:** 
- Executor decorator is commented out (`# LSTM DISABLED: @register_executor(ModelType.LSTM)`)
- Not imported in `app/services/inference/__init__.py`
- ModelType.LSTM is commented out in `base_model_executor.py`
- All references are disabled in `model_inference_service.py`

**Restoration Notes:**
If needed in the future, this executor can be restored by:
1. Uncommenting the decorator and imports
2. Re-enabling ModelType.LSTM in base_model_executor.py
3. Fixing Keras/TensorFlow compatibility issues
4. Testing with compatible model files

## Guidelines

- **Date Format:** Use YYYY-MM-DD in filename when archiving
- **Documentation:** Add entry here explaining why executor was deprecated
- **Cleanup:** Review periodically and remove if no longer needed for reference

