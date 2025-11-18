# Old Test Datasets Archive

This directory stores old, unused, or deprecated test datasets that are no longer actively used in the current test suite.

## Purpose

The archive contains:
- Old versions of test datasets (e.g., `supply_chain_deliveries_v1.csv`, `supply_chain_deliveries_v2.csv`)
- CSV files that were used in previous test implementations but are now replaced
- Sample data that's no longer relevant to current testing strategies
- Test fixtures that have been superseded by in-memory test data generation

## Current Testing Strategy

**Note:** The current codebase primarily uses **in-memory test data generation** rather than static CSV files. Test scripts create DataFrames programmatically using pandas/numpy, which provides:
- More flexibility for different test scenarios
- No file I/O overhead
- Easier parameterization
- Better integration with pytest fixtures

However, some older tests or legacy code may still reference CSV files, which should be archived here if they're no longer used.

## Examples of Files to Archive

### Old Version Datasets:
```
supply_chain_deliveries_v1.csv
supply_chain_deliveries_v2.csv
test_dataset_old.csv
sample_data_v1.csv
```

### Deprecated Test Fixtures:
```
monthly_sales_test_data.csv
daily_revenue_old.csv
location_pieces_legacy.csv
```

### Unused Sample Data:
```
demo_data.csv
example_dataset.csv
sample_forecast_data.csv
```

## Guidelines

1. **Naming Convention**: When archiving, include version number or date:
   - `supply_chain_deliveries_v1_2025-11-16.csv`
   - `test_dataset_old_2025-11-16.csv`

2. **Documentation**: Update test files to note if they previously used an archived dataset:
   ```python
   # OLD: Used test_dataset.csv (now archived to archive/test_data/old_datasets/)
   # NEW: Creates test data in-memory using pd.DataFrame()
   ```

3. **Verification**: Before archiving:
   - Verify the file isn't referenced in any active test files
   - Check if it's imported/used in `conftest.py` or test fixtures
   - Ensure no documentation references it as a current test dataset

4. **Cleanup**: Periodically review and remove truly obsolete datasets

## Related Files

- **Test Data Generation**: Most tests now use in-memory data generation:
  - `app/services/knowledge_base_services/testing/forecast_diagnostic_test.py` - Creates test datasets programmatically
  - `app/services/knowledge_base_services/testing/test_selection_integration.py` - In-memory test data
  - `tests/integration/end_to_end_testing.py` - Uses pytest fixtures for test data

- **Temporary Test Files**: Files like `test_dataset.csv` created by `app/api/test_api.py` are typically temporary and may be gitignored.

## Restoration

If an archived dataset is needed again:
1. Copy it back to an appropriate location (e.g., `tests/fixtures/`)
2. Update any test files that will use it
3. Ensure it's not gitignored
4. Document its usage

