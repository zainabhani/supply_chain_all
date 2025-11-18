# Pre-commit Hook for Model Integration Validation

This directory contains tools to automatically validate model integrations before commits.

## Overview

The pre-commit hook automatically checks that new ML models are properly integrated across all 11 required system files before allowing commits.

## Files

- **`validate_model_integration.py`** - Validation script that checks integration completeness
- **`.git/hooks/pre-commit`** - Git pre-commit hook (auto-installed)
- **`.pre-commit-config.yaml`** - Pre-commit framework configuration (optional)
- **`setup_pre_commit_hook.sh`** - Unix/Linux/Mac setup script
- **`setup_pre_commit_hook.py`** - Cross-platform setup script

## Installation

### Automatic Installation (Recommended)

```bash
# Unix/Linux/Mac
bash scripts/setup_pre_commit_hook.sh

# Windows or Cross-platform
python scripts/setup_pre_commit_hook.py
```

### Manual Installation

The pre-commit hook is already in `.git/hooks/pre-commit`. Just make it executable:

```bash
chmod +x .git/hooks/pre-commit
```

### Using Pre-commit Framework (Optional)

If you use the pre-commit framework:

```bash
pip install pre-commit
pre-commit install
```

## What It Validates

The hook checks for model integrations in staged files and validates:

1. ✅ **ModelType Enum** - Model type is registered in `base_model_executor.py`
2. ✅ **Executor File** - Executor file exists in `executors/`
3. ✅ **Executor Registration** - `@register_executor` decorator is present
4. ✅ **Package Imports** - Executor is imported in `__init__.py`
5. ✅ **Model Inference Service** - File extensions and type mappings added
6. ✅ **Feature Engineering** - Model requirements added
7. ✅ **Shared Utils** - Model type normalization added
8. ✅ **Rule Engine** - Model name aliases added
9. ✅ **Model Repository** - Model name in valid names list
10. ✅ **LLM Services** - Business term mappings added
11. ✅ **RAG Knowledge** - Model added to knowledge base
12. ✅ **Syntax Errors** - Python syntax is valid

## Usage

### Automatic (Recommended)

The hook runs automatically before each commit. If validation fails, the commit is blocked.

```bash
git add app/services/inference/executors/my_new_executor.py
git commit -m "Add new model executor"
# Hook automatically runs and validates integration
```

### Manual Validation

You can also run validation manually:

```bash
# Check staged changes
python scripts/validate_model_integration.py --check-staged --strict

# Check specific model
python scripts/validate_model_integration.py \
    --model-type mymodel \
    --model-name MyModel_Forecaster \
    --executor-class MyModelExecutor \
    --strict
```

## Bypassing the Hook

**⚠️ Not recommended!** The hook ensures code quality and system consistency.

To skip validation temporarily:

```bash
git commit --no-verify -m "your message"
```

## Output Example

When validation fails, you'll see:

```
🔍 Checking model integration...
======================================================================
MODEL INTEGRATION VALIDATION
======================================================================

📦 Model: MyModel_Forecaster (mymodel)
   Status: ❌ FAILED
   Checks: 8/11 (72.7%)

   Detailed Checks:
      ✅ ModelType Enum: ModelType enum entry found
      ✅ Executor File: Executor file exists: mymodel_executor.py
      ✅ Executor Registration: Executor registration decorator found
      ✅ Package Imports: Executor import and __all__ entry found
      ✅ Model Inference Service: Found: File extensions mapping, Model type mapping
      ✅ Feature Engineering: Model MyModel_Forecaster found in feature_engineering.py
      ❌ Shared Utils: Model type mapping not found in shared_utils.py
      ❌ Rule Engine: Model name mappings not found in rule_engine.py
      ❌ Model Repository: Model name not found in model_repository.py
      ✅ LLM Services: Business terms found in: interpretation_service, forecast_agent
      ✅ RAG Knowledge: Model found in RAG knowledge base

   ⚠️  Missing or incomplete:
      - Shared Utils: Model type mapping not found in shared_utils.py
      - Rule Engine: Model name mappings not found in rule_engine.py
      - Model Repository: Model name not found in model_repository.py

======================================================================
❌ Some model integrations are incomplete.
   Please complete all required file updates before committing.
   See MODEL_INTEGRATION_GUIDE.md for details.
======================================================================

❌ Model integration validation failed!

Some model integrations appear incomplete. Please:
  1. Review the validation report above
  2. Complete all required file updates (see MODEL_INTEGRATION_GUIDE.md)
  3. Run: python scripts/automate_model_integration.py --help

To skip this check (not recommended):
  git commit --no-verify
```

## Troubleshooting

### Hook Not Running

1. **Check if hook is executable:**
   ```bash
   ls -l .git/hooks/pre-commit
   # Should show: -rwxr-xr-x
   ```

2. **Reinstall the hook:**
   ```bash
   python scripts/setup_pre_commit_hook.py
   ```

### Validation Script Not Found

The hook looks for `scripts/validate_model_integration.py`. If it's missing:

```bash
# Verify the file exists
ls scripts/validate_model_integration.py

# If missing, check if it's in the correct location
```

### False Positives

If validation incorrectly reports missing integrations:

1. **Check file paths** - Ensure files are in the expected locations
2. **Review patterns** - The validator uses regex patterns to find integrations
3. **Run manual check:**
   ```bash
   python scripts/validate_model_integration.py --model-type yourmodel --model-name YourModel
   ```

### Hook Blocks Valid Commits

If you're certain the integration is complete but the hook blocks:

1. **Review the detailed report** - Check what specific checks failed
2. **Verify manually** - Run validation script manually to see details
3. **Check for typos** - Model types and names must match exactly
4. **Temporarily bypass** - Use `--no-verify` if absolutely necessary

## Integration with CI/CD

The validation script can also be used in CI/CD pipelines:

```yaml
# .github/workflows/validate-models.yml
- name: Validate Model Integration
  run: |
    python scripts/validate_model_integration.py --check-staged --strict
```

## Related Documentation

- **MODEL_INTEGRATION_GUIDE.md** - Complete integration guide
- **scripts/automate_model_integration.py** - Automated integration tool

