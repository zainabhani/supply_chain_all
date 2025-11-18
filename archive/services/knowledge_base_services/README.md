# Archived Debugging and Testing Files

## Date: 2025-11-16

## Summary

This directory contains debugging and testing folders that were archived to keep only production code in `app/services/`.

## Archived Folders

### 1. debugging_2025-11-16/

**Original Location:** `app/services/knowledge_base_services/debugging/`

**Purpose:** Temporary debugging scripts for diagnosing import issues and fixing problems during development.

**Files:**
- `diagnose_imports.py` - Diagnostic script to check why imports are failing for RuleEngine
- `fix_agent.py` - Script to fix agent-related issues
- `fix_all_issues.py` - Script to fix all known issues
- `model_registry_check.py` - Script to check model registry

**Status:** Development/debugging scripts, not production code

**Reason for Archive:**
- Temporary debugging scripts
- Not imported by production code
- Used during development to diagnose issues
- No longer needed in production codebase

---

### 2. testing_2025-11-16/

**Original Location:** `app/services/knowledge_base_services/testing/`

**Purpose:** Testing and diagnostic scripts for validating system functionality.

**Files:**
- `check_database.py` - Database connectivity check
- `debug_selection.py` - Model selection debugging
- `final_dianostic.py` - Final diagnostic script (typo in name preserved)
- `forecast_diagnostic_test.py` - Forecast diagnostic tests
- `integration_test.py` - Integration tests
- `run_tests.py` - Test runner script
- `test_automation.py` - Automation testing
- `test_everything.py` - Complete system diagnostic script
- `test_metadata_preparation.py` - Metadata preparation tests
- `test_selection_integration.py` - Selection integration tests
- `test_simple_models.py` - Simple model tests
- `test_with_actual_models.py` - Tests with actual models

**Status:** Testing/diagnostic scripts, not production code

**Reason for Archive:**
- Testing scripts should be in `tests/` directory, not `services/`
- Diagnostic scripts are temporary development tools
- Not imported by production code
- Keep `services/` directory clean with only production code

---

## Active Services Structure (After Archive)

```
app/services/knowledge_base_services/
├── __init__.py
├── core/                           # ✅ Production services
│   ├── knowledge_base_service.py
│   ├── supply_chain_service.py
│   ├── rule_engine_service.py
│   ├── model_upload_service.py
│   └── ... (other production services)
└── utils/                          # ✅ Utility functions
    └── update_imports.py
```

## Verification

All archived files were verified to:
- ✅ Not be imported by production code
- ✅ Be standalone scripts (can be run directly)
- ✅ Be temporary development/debugging tools
- ✅ Not be part of the production service layer

## Where to Put Tests

For future testing code, use:
- **Unit tests:** `tests/unit/`
- **Integration tests:** `tests/integration/`
- **E2E tests:** `tests/e2e/`

See existing test structure in `tests/` directory.

## Restoration

If any of these scripts are needed:

1. **For debugging:** Copy specific scripts to `scripts/debugging/` or run directly from archive
2. **For testing:** Move relevant test files to `tests/` directory structure
3. **For reference:** Files remain in archive for historical reference

## Related Archives

- **Service Files:** `archive/services/core/`
- **Executors:** `archive/executors/deprecated/`
- **Models:** `archive/models/incompatible/`
- **Documentation:** `archive/docs/old_documentation/`

