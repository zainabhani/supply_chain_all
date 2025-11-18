#!/usr/bin/env python3
"""
End-to-End Pipeline Health Check
Tests all critical components of the forecasting pipeline:
1. Critical module imports
2. FastAPI startup
3. Basic data flow

Exit codes:
- 0: All tests passed
- 1: Import failures
- 2: FastAPI startup failure
- 3: Data flow failure
- 4: Multiple failures
"""

import sys
import os
import traceback
from pathlib import Path
from typing import Dict, List, Tuple, Any
import time

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Test results tracking
test_results: Dict[str, Tuple[bool, str]] = {}
exit_code = 0


def log_test(name: str, passed: bool, message: str = ""):
    """Log test result"""
    status = "[PASS]" if passed else "[FAIL]"
    print(f"{status}: {name}")
    if message:
        print(f"   {message}")
    test_results[name] = (passed, message)
    return passed


def test_critical_imports() -> bool:
    """Test 1: Critical Module Imports"""
    print("\n" + "="*60)
    print("TEST 1: Critical Module Imports")
    print("="*60)
    
    all_passed = True
    
    # Core dependencies
    imports_to_test = [
        # Standard libraries
        ("pandas", "pd"),
        ("numpy", "np"),
        ("fastapi", "FastAPI"),
        ("pydantic", "BaseModel"),
        ("typing", "Dict, List, Optional"),
        
        # Core services (SupplyChainForecastingService may fail if langchain dependencies missing)
        # ("app.services.knowledge_base_services.core.supply_chain_service", "SupplyChainForecastingService"),
        ("app.services.knowledge_base_services.core.rule_engine_service", "RuleEngineService"),
        ("app.services.knowledge_base_services.core.knowledge_base_service", "SupplyChainService"),
        
        # Inference services
        ("app.services.inference.model_inference_service", "ModelInferenceService"),
        ("app.services.inference.base_model_executor", "BaseModelExecutor"),
        ("app.services.inference.executors.prophet_executor", "ProphetExecutor"),
        ("app.services.inference.executors.lstm_executor", "LSTMExecutor"),
        ("app.services.inference.executors.lightgbm_executor", "LightGBMExecutor"),
        
        # Transformation services
        ("app.services.transformation.feature_engineering", "ForecastDataPreprocessor"),
        
        # LLM services (optional - may fail if langchain dependencies missing)
        # ("app.services.llm.interpretation_service", "LLMInterpretationService"),
        # ("app.services.llm.simplified_forecast_agent", "SimplifiedForecastAgent"),
        
        # Repositories
        ("app.repositories.model_repository", "ModelRepository"),
        
        # Rule engine
        ("app.knowledge_base.rule_layer.rule_engine", "RuleEngine"),
        
        # API
        ("app.api.main", "app"),
        ("app.api.dependencies", "get_session_manager"),
        ("app.services.session_manager", "SessionManager"),
        
        # New services
        ("app.services.analytics_service", "AnalyticsService"),
        ("app.services.data_explorer_service", "DataExplorerService"),
        ("app.services.validation_service", "ValidationService"),
        
        # Enhanced model selection
        ("app.services.knowledge_base_services.core.model_selection_enhancer", "ModelSelectionEnhancer"),
    ]
    
    for module_path, item_name in imports_to_test:
        try:
            # Handle special cases for standard library aliases
            if module_path == "pandas" and item_name == "pd":
                import pandas as pd
                log_test(f"Import: {module_path} as {item_name}", True)
                continue
            elif module_path == "numpy" and item_name == "np":
                import numpy as np
                log_test(f"Import: {module_path} as {item_name}", True)
                continue
            
            if "," in item_name:
                # Multiple items to import
                items = [item.strip() for item in item_name.split(",")]
                module = __import__(module_path, fromlist=items)
                for item in items:
                    if not hasattr(module, item):
                        raise AttributeError(f"{item} not found in {module_path}")
            else:
                # Single item
                module = __import__(module_path, fromlist=[item_name])
                if not hasattr(module, item_name):
                    raise AttributeError(f"{item_name} not found in {module_path}")
            
            log_test(f"Import: {module_path}.{item_name}", True)
        except ImportError as e:
            log_test(f"Import: {module_path}.{item_name}", False, f"ImportError: {str(e)}")
            all_passed = False
        except AttributeError as e:
            log_test(f"Import: {module_path}.{item_name}", False, f"AttributeError: {str(e)}")
            all_passed = False
        except Exception as e:
            log_test(f"Import: {module_path}.{item_name}", False, f"Unexpected error: {str(e)}")
            all_passed = False
    
    return all_passed


def test_fastapi_startup() -> bool:
    """Test 2: FastAPI Startup"""
    print("\n" + "="*60)
    print("TEST 2: FastAPI Startup")
    print("="*60)
    
    all_passed = True
    
    try:
        # Test 2.1: Import FastAPI app
        from app.api.main import app
        log_test("FastAPI app import", True)
    except Exception as e:
        log_test("FastAPI app import", False, f"Error: {str(e)}")
        return False
    
    try:
        # Test 2.2: Check app instance
        from fastapi import FastAPI
        if not isinstance(app, FastAPI):
            log_test("FastAPI app instance", False, "app is not a FastAPI instance")
            all_passed = False
        else:
            log_test("FastAPI app instance", True)
    except Exception as e:
        log_test("FastAPI app instance", False, f"Error: {str(e)}")
        all_passed = False
    
    try:
        # Test 2.3: Check routes are registered
        routes = [route.path for route in app.routes]
        expected_routes = [
            "/health",
            "/api/v1/upload",
            "/api/v1/chat",
            "/api/v1/forecast",
            "/api/v1/sessions"
        ]
        
        missing_routes = []
        for route in expected_routes:
            if route not in routes:
                missing_routes.append(route)
        
        if missing_routes:
            log_test("FastAPI routes registration", False, f"Missing routes: {missing_routes}")
            all_passed = False
        else:
            log_test("FastAPI routes registration", True, f"Found {len(routes)} routes")
    except Exception as e:
        log_test("FastAPI routes registration", False, f"Error: {str(e)}")
        all_passed = False
    
    try:
        # Test 2.4: Check routers are included
        router_paths = [
            "/api/v1/analytics",
            "/api/v1/data",
            "/api/v1/validation"
        ]
        
        router_routes = [route.path for route in app.routes if any(router_path in route.path for router_path in router_paths)]
        
        if len(router_routes) == 0:
            log_test("FastAPI routers registration", False, "No router routes found")
            all_passed = False
        else:
            log_test("FastAPI routers registration", True, f"Found {len(router_routes)} router routes")
    except Exception as e:
        log_test("FastAPI routers registration", False, f"Error: {str(e)}")
        all_passed = False
    
    try:
        # Test 2.5: Check CORS middleware
        has_cors = any("CORSMiddleware" in str(middleware) for middleware in app.user_middleware)
        log_test("CORS middleware", has_cors, "CORS middleware not found" if not has_cors else "")
        if not has_cors:
            all_passed = False
    except Exception as e:
        log_test("CORS middleware", False, f"Error: {str(e)}")
        all_passed = False
    
    return all_passed


def test_basic_data_flow() -> bool:
    """Test 3: Basic Data Flow"""
    print("\n" + "="*60)
    print("TEST 3: Basic Data Flow")
    print("="*60)
    
    all_passed = True
    
    try:
        # Test 3.1: Create sample data
        import pandas as pd
        import numpy as np
        from datetime import datetime, timedelta
        
        dates = pd.date_range(start='2023-01-01', periods=30, freq='D')
        sample_data = pd.DataFrame({
            'date': dates,
            'sales': np.random.randint(100, 1000, 30),
            'shop_id': np.random.randint(1, 10, 30)
        })
        
        log_test("Sample data creation", True, f"Created {len(sample_data)} rows")
    except Exception as e:
        log_test("Sample data creation", False, f"Error: {str(e)}")
        return False
    
    try:
        # Test 3.2: Test RuleEngine initialization
        from app.knowledge_base.rule_layer.rule_engine import RuleEngine
        
        rule_engine = RuleEngine()
        log_test("RuleEngine initialization", True)
    except Exception as e:
        log_test("RuleEngine initialization", False, f"Error: {str(e)}")
        all_passed = False
    
    try:
        # Test 3.3: Test dataset validation
        dataset_info = {
            'name': 'test_dataset',
            'columns': list(sample_data.columns),
            'row_count': len(sample_data),
            'frequency': 'daily',
            'granularity': 'shop_level',
            'missing_percentage': 0.0
        }
        
        validation_result = rule_engine.validate_dataset(dataset_info)
        is_valid = validation_result.get('valid', False)
        log_test("Dataset validation", is_valid, 
                f"Validation result: {validation_result.get('errors', [])}" if not is_valid else "")
        if not is_valid:
            all_passed = False
    except Exception as e:
        log_test("Dataset validation", False, f"Error: {str(e)}")
        all_passed = False
    
    try:
        # Test 3.4: Test model selection
        selection_result = rule_engine.select_model(dataset_info)
        has_model = selection_result.get('selected_model') is not None
        log_test("Model selection", has_model,
                f"Selected: {selection_result.get('selected_model', 'None')}" if has_model else "No model selected")
        if not has_model:
            all_passed = False
    except Exception as e:
        log_test("Model selection", False, f"Error: {str(e)}")
        all_passed = False
    
    try:
        # Test 3.5: Test Feature Engineering initialization
        from app.services.transformation.feature_engineering import ForecastDataPreprocessor
        
        preprocessor = ForecastDataPreprocessor()
        log_test("Feature Engineering initialization", True)
    except Exception as e:
        log_test("Feature Engineering initialization", False, f"Error: {str(e)}")
        all_passed = False
    
    try:
        # Test 3.6: Test data preprocessing (without actual model)
        # Just test that the preprocessor can handle the data structure
        processed = preprocessor.prepare_data_for_model(
            user_data=sample_data,
            model_name="Supply_Chain_Prophet_Forecaster",
            forecast_horizon=7
        )
        
        has_data = processed is not None and len(processed) > 0
        log_test("Data preprocessing", has_data,
                f"Processed {len(processed)} rows" if has_data else "No data returned")
        if not has_data:
            all_passed = False
    except Exception as e:
        log_test("Data preprocessing", False, f"Error: {str(e)}")
        all_passed = False
    
    try:
        # Test 3.7: Test Model Repository
        from app.repositories.model_repository import get_model_repository
        
        repository = get_model_repository()
        models = repository.get_all_active_models()
        has_models = len(models) > 0
        
        log_test("Model Repository", has_models,
                f"Found {len(models)} active models" if has_models else "No models found")
        if not has_models:
            all_passed = False
    except Exception as e:
        log_test("Model Repository", False, f"Error: {str(e)}")
        all_passed = False
    
    try:
        # Test 3.8: Test Session Manager
        from app.services.session_manager import SessionManager
        
        session_manager = SessionManager()
        test_session_id = "test_health_check"
        session_manager.create_session(test_session_id, {"test": "data"})
        session = session_manager.get_session(test_session_id)
        
        has_session = session is not None
        log_test("Session Manager", has_session, "Session created and retrieved" if has_session else "Session not found")
        
        # Cleanup
        session_manager.delete_session(test_session_id)
        
        if not has_session:
            all_passed = False
    except Exception as e:
        log_test("Session Manager", False, f"Error: {str(e)}")
        all_passed = False
    
    try:
        # Test 3.9: Test Analytics Service
        from app.services.analytics_service import AnalyticsService
        
        analytics = AnalyticsService()
        stats = analytics.calculate_basic_stats(sample_data)
        has_stats = stats.get('success', False)
        
        log_test("Analytics Service", has_stats, "Basic stats calculated" if has_stats else "Stats calculation failed")
        if not has_stats:
            all_passed = False
    except Exception as e:
        log_test("Analytics Service", False, f"Error: {str(e)}")
        all_passed = False
    
    try:
        # Test 3.10: Test Data Explorer Service
        from app.services.data_explorer_service import DataExplorerService
        
        explorer = DataExplorerService()
        overview = explorer.get_overview(sample_data)
        has_overview = overview is not None and ('total_rows' in overview or 'row_count' in overview) and overview.get('success', False)
        
        log_test("Data Explorer Service", has_overview, 
                f"Overview generated: {overview.get('total_rows', 'N/A')} rows" if has_overview else "Overview failed")
        if not has_overview:
            all_passed = False
    except Exception as e:
        log_test("Data Explorer Service", False, f"Error: {str(e)}")
        all_passed = False
    
    return all_passed


def test_enhanced_model_selection() -> bool:
    """Test 4: Enhanced Model Selection (if available)"""
    print("\n" + "="*60)
    print("TEST 4: Enhanced Model Selection")
    print("="*60)
    
    all_passed = True
    
    try:
        from app.services.knowledge_base_services.core.model_selection_enhancer import ModelSelectionEnhancer
        
        enhancer = ModelSelectionEnhancer()
        log_test("ModelSelectionEnhancer import", True)
    except ImportError:
        log_test("ModelSelectionEnhancer import", False, "Module not available (optional)")
        return True  # This is optional, don't fail if not available
    except Exception as e:
        log_test("ModelSelectionEnhancer import", False, f"Error: {str(e)}")
        return False
    
    try:
        # Test time series analysis
        import pandas as pd
        import numpy as np
        from datetime import datetime
        
        test_data = pd.DataFrame({
            'date': pd.date_range(start='2023-01-01', periods=100, freq='D'),
            'sales': np.random.randint(100, 1000, 100) + np.sin(np.arange(100) * 2 * np.pi / 7) * 50
        })
        
        dataset_info = {
            'row_count': len(test_data),
            'frequency': 'daily',
            'columns': list(test_data.columns)
        }
        
        characteristics = enhancer.analyze_time_series_characteristics(test_data, dataset_info)
        has_characteristics = characteristics is not None and 'trend_strength' in characteristics
        
        log_test("Time series analysis", has_characteristics,
                f"Trend: {characteristics.get('trend_strength', 'unknown')}" if has_characteristics else "Analysis failed")
        if not has_characteristics:
            all_passed = False
    except Exception as e:
        log_test("Time series analysis", False, f"Error: {str(e)}")
        all_passed = False
    
    return all_passed


def print_summary():
    """Print test summary"""
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    total_tests = len(test_results)
    passed_tests = sum(1 for passed, _ in test_results.values() if passed)
    failed_tests = total_tests - passed_tests
    
    print(f"\nTotal Tests: {total_tests}")
    print(f"[PASS] Passed: {passed_tests}")
    print(f"[FAIL] Failed: {failed_tests}")
    
    if failed_tests > 0:
        print("\nFailed Tests:")
        for test_name, (passed, message) in test_results.items():
            if not passed:
                print(f"  [FAIL] {test_name}")
                if message:
                    print(f"     {message}")
    
    # Calculate exit code
    global exit_code
    
    # Group failures by category
    import_failures = sum(1 for name, (passed, _) in test_results.items() 
                          if not passed and "Import:" in name)
    fastapi_failures = sum(1 for name, (passed, _) in test_results.items() 
                          if not passed and "FastAPI" in name)
    dataflow_failures = sum(1 for name, (passed, _) in test_results.items() 
                           if not passed and ("data" in name.lower() or "preprocessing" in name.lower() or 
                                             "validation" in name.lower() or "selection" in name.lower() or
                                             "Session" in name or "Analytics" in name or "Explorer" in name))
    
    if import_failures > 0 and fastapi_failures > 0 and dataflow_failures > 0:
        exit_code = 4  # Multiple failures
    elif import_failures > 0:
        exit_code = 1  # Import failures
    elif fastapi_failures > 0:
        exit_code = 2  # FastAPI startup failure
    elif dataflow_failures > 0:
        exit_code = 3  # Data flow failure
    else:
        exit_code = 0  # All passed
    
    print(f"\nExit Code: {exit_code}")
    print("="*60)


def main():
    """Run all health checks"""
    print("="*60)
    print("PIPELINE HEALTH CHECK")
    print("="*60)
    print(f"Project Root: {project_root}")
    print(f"Python Version: {sys.version}")
    print(f"Start Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    start_time = time.time()
    
    # Run all tests
    test1_passed = test_critical_imports()
    test2_passed = test_fastapi_startup()
    test3_passed = test_basic_data_flow()
    test4_passed = test_enhanced_model_selection()
    
    elapsed_time = time.time() - start_time
    
    # Print summary
    print_summary()
    
    print(f"\nTotal Time: {elapsed_time:.2f} seconds")
    print(f"End Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Exit with appropriate code
    sys.exit(exit_code)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[WARN] Health check interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n\n[ERROR] Fatal error during health check: {e}")
        traceback.print_exc()
        sys.exit(255)

