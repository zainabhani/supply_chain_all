# Requirements.txt Changes - Archived Dependencies

## Date: 2025-11-16

## Summary

Cleaned `requirements.txt` to remove dependencies only used by archived components and unused packages.

## Removed Dependencies

### Archived Components (LSTM Executor)
- **tensorflow** - Only used by archived LSTM executor
- **keras** - Only used by archived LSTM executor  
- **h5py** - Only used by archived LSTM executor for loading .h5 model files

**Reason:** LSTM executor moved to `archive/executors/deprecated/lstm_executor_2025-11-16.py` and model marked inactive in database.

### Unused Dependencies
- **mlflow** - Not found in active codebase
- **dvc** - Not found in active codebase
- **gitpython** - Not found in active codebase
- **sqlalchemy** - Not found in active codebase
- **chromadb** - Not found in active codebase
- **tqdm** - Not found in active codebase
- **sqlite3** - Built-in Python module, shouldn't be in requirements
- **db-sqlite3** - Invalid/duplicate package name

### Optional Dependencies (Commented Out)
- **torch** - Only used optionally in `model_registry_service.py` for loading .pt files (with try/except)
- **transformers** - Not currently used in active code

## Added Dependencies

The following dependencies were missing but are required for active components:

- **lightgbm** - Required for LightGBMExecutor
- **catboost** - Required for CatBoostExecutor
- **xgboost** - Required for XGBoostExecutor
- **prophet** - Required for ProphetExecutor
- **uvicorn** - Required for FastAPI server
- **PyJWT** - Required for JWT authentication in API
- **python-dotenv** - Required for environment variable loading
- **langchain-community** - Required for RAG services
- **faiss-cpu** - Required for vector store in RAG

## Active Dependencies Kept

### Core Libraries
- numpy, pandas

### ML Frameworks
- scikit-learn (SklearnExecutor)
- lightgbm (LightGBMExecutor)
- catboost (CatBoostExecutor)
- xgboost (XGBoostExecutor)
- prophet (ProphetExecutor)
- joblib (model loading)

### API & Web
- fastapi
- uvicorn
- pydantic
- streamlit (for streamlit_app)

### Configuration & Rules
- pyyaml

### RAG & LLM
- sentence-transformers
- langchain-community
- faiss-cpu

### Authentication
- PyJWT
- python-dotenv

## Restoration

If LSTM support is restored:
1. Uncomment tensorflow, keras, h5py in requirements.txt
2. Restore LSTM executor from archive
3. Re-enable ModelType.LSTM
4. Set model is_active = 1 in database

## Verification

To verify all dependencies are used:
```bash
# Check for unused imports
grep -r "import tensorflow\|import keras\|import h5py" app/
grep -r "import mlflow\|import dvc\|import git" app/
```

