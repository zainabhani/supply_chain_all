"""
Forecast Flow Tracer - Diagnostic Script
Traces the complete forecasting flow to identify root causes of failures
"""

import sys
import os
import traceback
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Set up detailed logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def trace_forecast_flow():
    """
    Trace the complete forecasting flow and identify failure points
    """
    print("="*80)
    print("FORECAST FLOW TRACER - DIAGNOSTIC SCRIPT")
    print("="*80)
    
    # Step 1: Check entry point
    print("\n[STEP 1] Entry Point: simplified_forecast_agent._run_forecast()")
    print("  Location: app/services/llm/simplified_forecast_agent.py:1154")
    print("  Function: _run_forecast(horizon, frequency, model_preference, business_context)")
    print("  [OK] Entry point identified")
    
    # Step 2: Check service call
    print("\n[STEP 2] Service Call: supply_chain_service.process_forecasting_request()")
    print("  Location: app/services/knowledge_base_services/core/supply_chain_service.py:142")
    print("  Function: process_forecasting_request(dataset_info, forecast_horizon, business_context)")
    print("  Key checks:")
    print("    - Line 215: user_data = sanitized_dataset.get('data')")
    print("    - Line 220: processed_data = self.data_preprocessor.prepare_data_for_model(...)")
    print("    - Line 232: if processed_data is None: return error")
    print("    - Line 237: forecast_result = self.inference_service.generate_forecast(...)")
    print("    - Line 243: if forecast_result is None: return 'Forecast generation failed'")
    print("  [WARNING] FAILURE POINT: Line 244 returns error if forecast_result is None")
    
    # Step 3: Check inference service
    print("\n[STEP 3] Inference Service: model_inference_service.generate_forecast()")
    print("  Location: app/services/inference/model_inference_service.py:179")
    print("  Function: generate_forecast(model_name, data, horizon)")
    print("  Key checks:")
    print("    - Line 196: executor = self._loaded_executors.get(model_name)")
    print("    - Line 198: if not executor: return None")
    print("    - Line 228: result = executor.execute(data, horizon)")
    print("    - Line 240-244: try/except returns None on exception")
    print("  [WARNING] FAILURE POINT: Line 244 returns None if exception occurs")
    
    # Step 4: Check executor
    print("\n[STEP 4] Executor: base_model_executor.execute()")
    print("  Location: app/services/inference/base_model_executor.py:108")
    print("  Function: execute(data, horizon)")
    print("  Key checks:")
    print("    - Line 123: if not self._is_loaded: raise RuntimeError")
    print("    - Line 125: validation_result = self.validate_input(data)")
    print("    - Line 165: raise ValueError if validation fails")
    print("    - Line 179: preprocessed = self.preprocess(data, horizon)")
    print("    - Line 197: raw_predictions = self.predict(preprocessed, horizon)")
    print("    - Line 201: postprocess_result = self.postprocess(raw_predictions, horizon)")
    print("    - Line 256-261: except Exception: logs error and re-raises")
    print("  [WARNING] FAILURE POINT: Exceptions raised here propagate to generate_forecast")
    
    # Step 5: Check LightGBM executor specifics
    print("\n[STEP 5] LightGBM Executor Specifics")
    print("  Location: app/services/inference/executors/lightgbm_executor.py")
    print("  Key methods to check:")
    print("    - validate_input(): Line ~200")
    print("    - preprocess(): Line ~250")
    print("    - predict(): Line ~307")
    print("    - postprocess(): Line ~764")
    print("  [WARNING] Check for:")
    print("    - Syntax errors (recently fixed at lines 384, 803)")
    print("    - Missing feature errors")
    print("    - Data type mismatches")
    print("    - Recursive forecast issues")
    
    # Step 6: Common failure points
    print("\n[STEP 6] Common Failure Points Analysis")
    print("  Based on error: 'Forecast generation failed'")
    print("  \n  Possible causes:")
    print("  1. Model not loaded:")
    print("     - Check: executor._is_loaded == False")
    print("     - Location: base_model_executor.py:123")
    print("     - Error: RuntimeError('Model not loaded')")
    print("")
    print("  2. Validation failure:")
    print("     - Check: validate_input() returns False or (False, details)")
    print("     - Location: base_model_executor.py:165-169")
    print("     - Error: ValueError('Input validation failed')")
    print("     - [FIX] RECENT FIX: target_col detection in map_features_to_training_schema")
    print("")
    print("  3. Preprocessing failure:")
    print("     - Check: preprocess() raises exception")
    print("     - Location: lightgbm_executor.py:preprocess()")
    print("     - Error: Various (ValueError, KeyError, etc.)")
    print("     - [FIX] RECENT FIX: _validate_dataset_requirements() added")
    print("")
    print("  4. Prediction failure:")
    print("     - Check: predict() raises exception")
    print("     - Location: lightgbm_executor.py:predict()")
    print("     - Error: Various (ValueError, AttributeError, etc.)")
    print("     - [FIX] RECENT FIX: _prepare_forecasting_start() date aggregation")
    print("")
    print("  5. Postprocessing failure:")
    print("     - Check: postprocess() raises exception")
    print("     - Location: lightgbm_executor.py:postprocess()")
    print("     - Error: Various")
    
    # Step 7: Diagnostic recommendations
    print("\n[STEP 7] Diagnostic Recommendations")
    print("  To identify the exact failure point:")
    print("")
    print("  1. Check logs for:")
    print("     - '[ERROR] Forecast generation failed' (model_inference_service.py:241)")
    print("     - '[ERROR] Execution failed' (base_model_executor.py:257)")
    print("     - '[ERROR] Model not loaded' (model_inference_service.py:199)")
    print("     - '[ERROR] Input validation failed' (base_model_executor.py:167/169)")
    print("")
    print("  2. Add breakpoints at:")
    print("     - supply_chain_service.py:237 (before generate_forecast)")
    print("     - model_inference_service.py:228 (before executor.execute)")
    print("     - base_model_executor.py:179 (before preprocess)")
    print("     - base_model_executor.py:197 (before predict)")
    print("     - base_model_executor.py:201 (before postprocess)")
    print("")
    print("  3. Check data flow:")
    print("     - Is processed_data None? (supply_chain_service.py:232)")
    print("     - Is data shape correct? (model_inference_service.py:183)")
    print("     - Are features present? (base_model_executor.py:116-119)")
    print("     - Is model loaded? (base_model_executor.py:122)")
    print("")
    print("  4. Verify recent fixes:")
    print("     - target_col detection (lightgbm_executor.py:_detect_target_column)")
    print("     - Dataset validation (lightgbm_executor.py:_validate_dataset_requirements)")
    print("     - Date aggregation (lightgbm_executor.py:_prepare_forecasting_start)")
    print("     - Indentation fixes (lightgbm_executor.py:384, 803)")
    
    # Step 8: Create test checklist
    print("\n[STEP 8] Test Checklist")
    print("  Run these checks in order:")
    print("")
    print("  [ ] 1. Model loading:")
    print("        - Check: inference_service._loaded_executors")
    print("        - Verify: executor._is_loaded == True")
    print("")
    print("  [ ] 2. Data validation:")
    print("        - Check: data is not None")
    print("        - Check: data.shape is valid")
    print("        - Check: required columns present")
    print("")
    print("  [ ] 3. Preprocessing:")
    print("        - Check: preprocess() returns DataFrame")
    print("        - Check: preprocessed data has expected columns")
    print("        - Check: date column preserved")
    print("")
    print("  [ ] 4. Prediction:")
    print("        - Check: predict() returns list/array")
    print("        - Check: predictions length == horizon")
    print("        - Check: no NaN/Inf values")
    print("")
    print("  [ ] 5. Postprocessing:")
    print("        - Check: postprocess() returns ForecastResult or dict")
    print("        - Check: predictions in result")
    print("        - Check: confidence intervals if applicable")
    
    print("\n" + "="*80)
    print("TRACE COMPLETE")
    print("="*80)
    print("\nNext steps:")
    print("1. Check application logs for the exact error message")
    print("2. Add detailed logging at each step")
    print("3. Run with a test dataset to isolate the issue")
    print("4. Check if the error occurs for all models or specific ones")

if __name__ == "__main__":
    trace_forecast_flow()

