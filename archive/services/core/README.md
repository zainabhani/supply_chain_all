# Archived Service Files

## Date: 2025-11-16

## Summary

This directory contains old/duplicate service files that were archived to keep only the main service files without version suffixes.

## Archived Files

### 1. knowledge_base_service_OLD_2025-11-16.py
- **Original Location:** `app/services/knowledge_base_services/core/knowledge_base_service_OLD.py`
- **Status:** Old version with thread safety issues
- **Note:** File header says "ignore this file because it give us thread issue. use fixed_kb_service.py instead"
- **Replacement:** `knowledge_base_service.py` (main version)

### 2. knowledge_base_service_v2_2025-11-16.py
- **Original Location:** `app/services/knowledge_base_services/core/knowledge_base_service_v2.py`
- **Status:** Version 2 - superseded by main version
- **Replacement:** `knowledge_base_service.py` (main version)

### 3. supply_chain_service_advanced_2025-11-16.py
- **Original Location:** `app/services/knowledge_base_services/core/supply_chain_service_advanced.py`
- **Status:** Advanced version - functionality merged into main version
- **Replacement:** `supply_chain_service.py` (main version)

### 4. supply_chain_service_v2_2025-11-16.py
- **Original Location:** `app/services/knowledge_base_services/core/supply_chain_service_v2.py`
- **Status:** Version 2 - superseded by main version
- **Replacement:** `supply_chain_service.py` (main version)

### 5. supply_chain_service_v3_2025-11-16.py
- **Original Location:** `app/services/knowledge_base_services/core/supply_chain_service_v3.py`
- **Status:** Version 3 - superseded by main version
- **Replacement:** `supply_chain_service.py` (main version)

## Active Service Files (Kept)

### Knowledge Base Services
- **knowledge_base_service.py** - Main knowledge base service (thread-safe)
- **fixed_kb_service.py** - Alternative fixed version (if needed)
- **thread_safe_db.py** - Thread-safe database connection handler

### Supply Chain Services
- **supply_chain_service.py** - Main supply chain forecasting service (CLEAN VERSION - All duplicates removed)

### Supporting Services
- **rule_engine_service.py** - Rule engine service
- **model_upload_service.py** - Model upload service
- **model_selection_enhancer.py** - Model selection enhancement
- **forecasting_report_service.py** - Forecasting report generation
- **rule_generator_service.py** - Rule generation service
- **rule_manager.py** - Rule management service

## Verification

All archived files were verified to:
- ✅ Not be imported by any active code
- ✅ Only contain self-references (comments with file paths)
- ✅ Have been superseded by main versions without version suffixes

## Restoration

If any of these archived versions need to be restored:

1. Copy the archived file back to `app/services/knowledge_base_services/core/`
2. Update imports if needed
3. Test thoroughly to ensure no conflicts with main versions
4. Remove the version suffix from the filename if making it the main version

## Related Archives

- **Executors:** `archive/executors/deprecated/`
- **Models:** `archive/models/incompatible/`
- **Documentation:** `archive/docs/old_documentation/`

