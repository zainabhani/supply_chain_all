#!/usr/bin/env python3
"""
Tests for TestModel_Forecaster Executor
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from app.services.inference.base_model_executor import (
    ModelMetadata, ModelType, executor_registry
)
from app.services.inference.executors.testmodel_executor import TestModelExecutor


def test_executor_registration():
    """Test that executor is registered"""
    supported_types = executor_registry.list_supported_types()
    assert 'testmodel' in supported_types
    print("[OK] Executor registered successfully")


def test_executor_initialization():
    """Test executor initialization"""
    metadata = ModelMetadata(
        model_name="TestModel_Forecaster",
        model_type=ModelType.TESTMODEL,
        version="1.0.0",
        target_column="revenue",
        required_features=["date", "revenue"],
        optional_features=[],
        frequency="M"  # D, W, M
    )
    
    executor = TestModelExecutor(metadata)
    assert executor.metadata.model_name == "TestModel_Forecaster"
    assert executor._is_loaded == False
    print("[OK] Executor initialized successfully")


def test_input_validation():
    """Test input validation"""
    metadata = ModelMetadata(
        model_name="TestModel_Forecaster",
        model_type=ModelType.TESTMODEL,
        version="1.0.0",
        target_column="revenue",
        required_features=["date", "revenue"],
        optional_features=[],
        frequency="M"
    )
    
    executor = TestModelExecutor(metadata)
    
    # Valid data
    data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=10),
        'revenue': np.random.randn(10)
    })
    
    assert executor.validate_input(data) == True
    print("[OK] Input validation works")


def test_preprocessing():
    """Test preprocessing"""
    metadata = ModelMetadata(
        model_name="TestModel_Forecaster",
        model_type=ModelType.TESTMODEL,
        version="1.0.0",
        target_column="revenue",
        required_features=["date", "revenue", "feature1"],
        optional_features=[],
        frequency="M"
    )
    
    executor = TestModelExecutor(metadata)
    
    # Create feature schema
    executor.feature_schema = {
        "feature_names": ["date", "revenue", "feature1"]
    }
    
    data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=5),
        'revenue': [1, 2, 3, 4, 5]
    })
    
    processed = executor.preprocess(data, horizon=3)
    
    assert 'feature1' in processed.columns
    assert len(processed.columns) >= 3
    print("[OK] Preprocessing works")


if __name__ == "__main__":
    test_executor_registration()
    test_executor_initialization()
    test_input_validation()
    test_preprocessing()
    print("\n[SUCCESS] All tests passed!")
