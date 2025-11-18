# Archived Development Scripts

## Date: 2025-11-16

## Summary

This directory contains development and debugging scripts that were used during code development but are not part of essential automation workflows.

## Archived Scripts (4 files)

### 1. analyze_function_dependencies.py
**Purpose:** Function dependency analyzer - finds functions that are called but not defined in the current file  
**Type:** Development/debugging tool  
**Use Case:** Helps identify missing imports and undefined functions during development  
**Status:** One-time analysis tool, not part of automation workflow

### 2. detect_circular_imports.py
**Purpose:** Circular import detection tool - automatically finds and reports circular dependencies  
**Type:** Development/debugging tool  
**Use Case:** Used to identify and fix circular import issues during development  
**Status:** One-time analysis tool, not part of automation workflow

### 3. find_duplicate_functions.py
**Purpose:** Duplicate function finder - identifies duplicate or similar function implementations  
**Type:** Development/debugging tool  
**Use Case:** Used to find code duplication across the codebase during refactoring  
**Status:** One-time analysis tool, not part of automation workflow

### 4. check_imports.py
**Purpose:** Quick import checker - validates that all imports in a file are available  
**Type:** Development/debugging tool  
**Use Case:** Used to verify imports during development  
**Status:** One-time validation tool, not part of automation workflow

## Why Archived

These scripts were archived because:
- ✅ **Development tools** - used during code development/refactoring
- ✅ **One-time analysis** - not part of continuous automation
- ✅ **Debugging purposes** - for identifying and fixing issues
- ✅ **Not essential** - not required for daily operations or automation
- ✅ **Keep scripts/** clean with only essential automation scripts

## Essential Automation Scripts (Kept in scripts/)

The following scripts remain in `scripts/` as they are part of essential automation:

- **automate_model_integration.py** - Essential automation for model integration
- **validate_model_integration.py** - Essential validation for model integration
- **generate_model_templates.py** - Essential template generation
- **manage_rules.py** - Rule management tool
- **update_archived_models.py** - Archive management utility
- **setup_pre_commit_hook.py** - Essential pre-commit hook setup
- **setup_pre_commit_hook.sh** - Essential pre-commit hook setup (Unix/Mac)
- **README_PRE_COMMIT.md** - Pre-commit documentation

## Restoration

If any of these scripts are needed:

1. **For Development:**
   - Copy specific script back to `scripts/` for temporary use
   - Run analysis and then move back to archive

2. **For Reference:**
   - Files remain in archive for historical reference
   - Can be used as examples for writing new analysis tools

## Alternative Tools

For ongoing code quality checks, consider:
- **pylint** - Static code analysis
- **mypy** - Type checking
- **black** - Code formatting
- **ruff** - Fast Python linter
- **pre-commit hooks** - Automated checks before commits (already implemented)

## Related Archives

- **Service Files:** `archive/services/`
- **Executors:** `archive/executors/deprecated/`
- **Models:** `archive/models/incompatible/`
- **Tests:** `archive/tests/root_tests/`
- **Reports:** `archive/reports_2025-11-16/`

