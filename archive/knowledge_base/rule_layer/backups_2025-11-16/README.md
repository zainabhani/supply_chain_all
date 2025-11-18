# Archived Rule Backups

## Date: 2025-11-16

## Summary

This directory contains old backup YAML files from the rule layer that were created during rule updates. These have been archived to keep only current rule YAML files in `app/knowledge_base/rule_layer/`.

## Archived Backups (2 files)

### 1. rules_backup_20251029_212525.yaml
**Created:** October 29, 2025 at 21:25:25  
**Original Location:** `app/knowledge_base/rule_layer/backups/`  
**Status:** Historical backup - no longer needed for current operations  
**Purpose:** Backup of model selection rules before updates

### 2. rules_backup_20251029_213334.yaml
**Created:** October 29, 2025 at 21:33:34  
**Original Location:** `app/knowledge_base/rule_layer/backups/`  
**Status:** Historical backup - no longer needed for current operations  
**Purpose:** Backup of model selection rules after updates

## Current Rule Files (Kept in rule_layer/)

### Active Rule Files
- **model_selection_rules.yaml** - Current model selection rules (version 3.0)
- **data_validation_rules.yaml** - Current data validation rules
- **rule_engine.py** - Current rule engine implementation
- **rule_engine_v1.py** - Legacy rule engine (if needed for reference)

## Why Archived

These backups were archived because:
- ✅ **Historical backups** - Created during rule updates (October 2025)
- ✅ **No longer needed** - Current rules file is the source of truth
- ✅ **Keep rule_layer/** clean with only current rule files
- ✅ **Automatic backups** - New backups are created automatically by `rule_generator_service.py` when needed
- ✅ **Historical reference** - Available in archive for reference if needed

## Backup Functionality

The `rule_generator_service.py` automatically:
- Creates a backup directory if it doesn't exist
- Generates new backups when rules are updated
- Lists available backups for restoration

**Note:** The backup functionality will continue to work - it will create a new `backups/` directory in `app/knowledge_base/rule_layer/` when new backups are needed.

## Current Rule File Status

- **model_selection_rules.yaml** (version 3.0)
  - Includes CatBoost and Sklearn support
  - LSTM rules archived (commented out)
  - Enhanced frequency detection
  - Updated model selection logic

## Restoration

If any of these backups are needed:

1. **For Reference:**
   - Files remain in archive for historical reference
   - Can be used to see rule evolution or restore specific rule sets

2. **For Restoration:**
   - Copy backup file back to `app/knowledge_base/rule_layer/`
   - Verify compatibility with current system
   - Test thoroughly before using in production

3. **For Comparison:**
   - Use to compare rule changes over time
   - Understand rule evolution and improvements

## Related Archives

- **Service Files:** `archive/services/`
- **Executors:** `archive/executors/deprecated/`
- **Models:** `archive/models/incompatible/`
- **Tests:** `archive/tests/root_tests/`
- **Reports:** `archive/reports_2025-11-16/`
- **Scripts:** `archive/scripts/development/`
- **Streamlit Pages:** `archive/streamlit_app/pages/`

