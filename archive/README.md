# Archive Directory

This directory contains archived code, documentation, and resources that are no longer actively used but kept for reference.

## Structure

```
archive/
├── docs/                    # Archived documentation
├── executors/              # Deprecated executors
├── knowledge_base/         # Archived knowledge base code
│   └── rule_layer/        # Archived rule layer files
│       └── rule_engine_v1.py  (Archived 2025-01)
├── models/                 # Incompatible model files
├── reports_2025-11-16/     # Archived reports
├── scripts/                # Development scripts
├── services/               # Archived service files
│   ├── core/              # Archived core services
│   ├── knowledge_base_services/  # Archived KB services
│   └── llm/               # Archived LLM services
│       └── forecast_agent.py  (Archived 2025-01)
├── streamlit_app/          # Archived Streamlit pages
├── test_data/              # Old test datasets
├── tests/                  # Root-level tests
├── training/               # Old training scripts
└── ARCHIVE_LOG_2025-01.md  # Archive log
```

## Recently Archived (2025-01)

- `app/knowledge_base/rule_layer/rule_engine_v1.py` → `archive/knowledge_base/rule_layer/rule_engine_v1.py`
- `app/services/llm/forecast_agent.py` → `archive/services/llm/forecast_agent.py`

## Purpose

Files are archived when:
1. They are replaced by newer versions
2. They are no longer used in the active codebase
3. They are kept for reference or historical purposes
4. They contain deprecated functionality

## Important Notes

- **Do NOT import from archive files in active code**
- **Check ARCHIVE_LOG for recent changes**
- **Files in archive may have outdated dependencies or APIs**

## Recovery

If you need to recover an archived file:
1. Check the archive log for the original location
2. Verify why it was archived (check git history or archive log)
3. Restore to original location if needed
4. Update imports if restoring
