# Incompatible/Archived Models

This directory contains model files that have compatibility issues or have been archived.

## Archived Models

### LSTM Daily TotalRevenue Forecaster

**Database Status:**
- Model ID: 7
- Model Name: "LSTM Daily TotalRevenue Forecaster"
- Model Type: lstm
- **Status: INACTIVE** (marked inactive on 2025-11-16)

**Model File Location:**
- Original Path: `models/forecasting/lstm/lstm_totalrevenue_v1.h5`
- Schema: `models/forecasting/lstm/lstm_totalrevenue_input_schema.json`
- Metadata: `models/forecasting/lstm/lstm_totalrevenue_rag_metadata.json`

**Reason for Archival:**
- LSTM executor has been moved to `archive/executors/deprecated/`
- Keras/TensorFlow version compatibility issues
- Model loading errors with newer dependency versions
- Limited use case compared to other model types
- Maintenance burden for sequence models

**Database Update:**
- The model record in `ML_Models` table has been marked as `is_active = 0`
- Model files remain in original location for reference
- Model will not appear in active model queries

## Usage

If model files need to be moved here:
```bash
# Example: Move problematic model files
mv models/forecasting/lstm/lstm_totalrevenue_v1.h5 archive/models/incompatible/lstm_totalrevenue_v1_2025-11-16.h5
mv models/forecasting/lstm/lstm_totalrevenue_input_schema.json archive/models/incompatible/
mv models/forecasting/lstm/lstm_totalrevenue_rag_metadata.json archive/models/incompatible/
```

If model files are moved, update the database path:
```sql
UPDATE ML_Models 
SET model_path = 'archive/models/incompatible/lstm_totalrevenue_v1_2025-11-16.h5'
WHERE model_id = 7;
```

