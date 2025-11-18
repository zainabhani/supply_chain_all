# Archived Root Test Files

## Date: 2025-11-16

## Summary

This directory contains standalone test files that were previously in the root directory. These have been archived to keep only organized tests in the `tests/` directory structure.

## Archived Files (23 files)

### Categorical & Conversion Tests
- `test_categorical_conversion.py` - Categorical feature conversion tests
- `test_conversion_logs.py` - Conversion logging tests

### Feature Engineering Tests
- `test_feature_tracking.py` - Feature tracking tests
- `test_feature_tracking_simple.py` - Simplified feature tracking tests
- `test_lightgbm_features.py` - LightGBM feature engineering tests

### Forecast Request Tests
- `test_forecast_request.py` - Forecast request tests
- `test_forecast_request_backend.py` - Backend forecast request tests
- `test_forecast_code_generation.py` - Forecast code generation tests
- `test_forecast_context.py` - Forecast context tests
- `test_forecast_intent_connection.py` - Forecast intent connection tests
- `test_forecast_query_routing.py` - Forecast query routing tests

### Intent & Query Tests
- `test_detect_query_intent_refactor.py` - Query intent detection refactor tests
- `test_extract_forecast_parameters.py` - Forecast parameter extraction tests
- `test_extract_horizon_frequency.py` - Horizon/frequency extraction tests
- `test_intent_result.py` - Intent result tests
- `test_routing_logic_structured.py` - Structured routing logic tests

### Model Selection Tests
- `test_model_selection_debug.py` - Model selection debugging tests
- `test_rule_engine_debug.py` - Rule engine debugging tests

### Detection & Location Tests
- `test_location_column_detection.py` - Location column detection tests
- `test_shop_detection_fix.py` - Shop detection fix tests

### Integration & Endpoint Tests
- `test_integration.py` - General integration tests
- `test_new_endpoints.py` - New endpoint tests
- `test_imports.py` - Import validation tests

## File Moved to Tests Directory

### Integration Tests
- `test_data_explorer_endpoints.py` → `tests/integration/test_data_explorer_endpoints.py`
  - **Status:** Legitimate integration test, moved to proper location
  - **Reason:** Tests data explorer API endpoints (belongs in integration tests)

## Current Test Structure (Organized)

```
tests/
├── unit/                    # Unit tests
├── integration/             # Integration tests
│   ├── end_to_end_testing.py
│   └── test_data_explorer_endpoints.py  # ✅ Moved here
└── e2e/                     # End-to-end tests
    └── test_pipeline_health.py
```

## Why These Files Were Archived

These test files were standalone debugging/development tests in the root directory:
- ✅ **Not organized** in proper test directory structure
- ✅ **Temporary debugging** scripts during development
- ✅ **Ad-hoc testing** files created for specific issues
- ✅ **Not part of** formal test suite
- ✅ **Root directory** should be clean (only project files, not tests)

## When to Restore

If any of these tests are needed:

1. **For Integration Tests:**
   - Move to `tests/integration/`
   - Ensure proper test structure and naming
   - Add to test runner configuration

2. **For Unit Tests:**
   - Move to `tests/unit/`
   - Organize by module/component
   - Ensure proper imports

3. **For Reference:**
   - Files remain in archive for historical reference
   - Can be used as examples for writing new tests

## Best Practices for Tests

### Test Organization
- **Unit tests:** `tests/unit/` - Test individual functions/classes
- **Integration tests:** `tests/integration/` - Test component interactions
- **E2E tests:** `tests/e2e/` - Test complete workflows

### Naming Conventions
- Use descriptive names: `test_<component>_<feature>.py`
- Follow pytest conventions: functions start with `test_`
- Group related tests in the same file

### Test Structure
```python
# tests/integration/test_data_explorer_endpoints.py
import pytest
from app.api.routers.data_explorer_router import ...

def test_get_overview():
    """Test data explorer overview endpoint"""
    ...

def test_get_statistics():
    """Test data explorer statistics endpoint"""
    ...
```

## Verification

All archived files were verified to:
- ✅ Not be part of formal test suite
- ✅ Be standalone debugging/development scripts
- ✅ Not be imported by production code
- ✅ Be ad-hoc tests created during development

## Related Archives

- **Service Tests:** `archive/services/knowledge_base_services/testing_2025-11-16/`
- **Training Scripts:** `archive/training/old_scripts/`
- **Documentation:** `archive/docs/old_documentation/`

