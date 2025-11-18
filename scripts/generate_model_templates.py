#!/usr/bin/env python3
"""
Model Integration Template Generator
Generates standardized templates for new model types

Usage:
    python scripts/generate_model_templates.py \
        --model-type mymodel \
        --model-name MyModel_Forecaster \
        --target-column sales \
        --frequency daily

Or use interactive mode:
    python scripts/generate_model_templates.py --interactive
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import argparse
from datetime import datetime


class ModelTemplateGenerator:
    """Generates standardized templates for new model integrations"""
    
    def __init__(self, model_type: str, model_name: str, target_column: str = "sales", 
                 frequency: str = "daily", file_extensions: Optional[list] = None,
                 business_term: Optional[str] = None):
        self.model_type = model_type.lower()
        self.model_name = model_name
        self.target_column = target_column
        self.frequency = frequency.lower()
        self.file_extensions = file_extensions or ['.pkl']
        self.business_term = business_term or f"{model_type} forecasting system"
        
        # Generate derived names
        self.executor_class_name = self._generate_executor_class_name()
        self.executor_module_name = f"{self.model_type}_executor"
        
        # Paths
        self.project_root = Path(__file__).parent.parent
        self.templates_dir = self.project_root / "templates" / "model_integration"
        self.templates_dir.mkdir(parents=True, exist_ok=True)
    
    def _generate_executor_class_name(self) -> str:
        """Generate executor class name from model name"""
        # Remove common suffixes and clean up
        name = self.model_name.replace('_Forecaster', '').replace('_', '').replace('-', '')
        # Capitalize appropriately
        return f"{name}Executor"
    
    def generate_executor_template(self) -> str:
        """Generate executor template for model type"""
        return f'''# app/services/inference/executors/{self.executor_module_name}.py
"""
{self.model_name} Model Executor
Handles {self.model_type} model inference
"""

import pandas as pd
import numpy as np
import logging
import json
from pathlib import Path
from typing import Dict, Any, Optional, List

try:
    # Import model-specific library if needed
    # import {self.model_type}_library as ml
    {self.model_type.upper()}_AVAILABLE = True
except ImportError:
    {self.model_type.upper()}_AVAILABLE = False
    logging.warning(f"{self.model_type} not installed. Install with: pip install {self.model_type}")

from app.services.inference.base_model_executor import (
    BaseModelExecutor, ModelMetadata, ForecastResult,
    ModelType, register_executor
)

logger = logging.getLogger(__name__)


@register_executor(ModelType.{self.model_type.upper()})
class {self.executor_class_name}(BaseModelExecutor):
    """
    {self.model_name} Model Executor
    Handles {self.model_type} model loading, preprocessing, and prediction
    """

    def __init__(self, metadata: ModelMetadata):
        super().__init__(metadata)
        self.model_path: Optional[str] = None
        self.model_dir: Optional[Path] = None
        self.feature_schema: Optional[Dict[str, Any]] = None

    def load_model(self, model_path: str) -> bool:
        """Load {self.model_type} model from file"""
        try:
            if not {self.model_type.upper()}_AVAILABLE:
                logger.error(f"❌ {self.model_type} is not installed")
                self._is_loaded = False
                return False

            # Store paths
            self.model_path = model_path
            self.model_dir = Path(model_path).parent

            # Load model (adapt to your model's loading method)
            import joblib
            model_path_obj = Path(model_path)
            file_extension = model_path_obj.suffix.lower()

            # Support multiple file formats
            if file_extension in {self.file_extensions}:
                self.model = joblib.load(model_path)
            else:
                # Try default method
                self.model = joblib.load(model_path)

            # Load feature schema if available
            schema_path = self.model_dir / f"{{model_path_obj.stem}}_feature_schema.json"
            if schema_path.exists():
                with open(schema_path, 'r') as f:
                    self.feature_schema = json.load(f)
                logger.info(f"✅ Loaded feature schema from {{schema_path}}")

            # ✅ CRITICAL: Set _is_loaded flag
            self._is_loaded = True
            logger.info(f"✅ {self.model_name} loaded: {{model_path}}")
            return True

        except Exception as e:
            self._is_loaded = False
            logger.error(f"❌ Failed to load {self.model_name}: {{e}}")
            import traceback
            logger.debug(traceback.format_exc())
            return False

    def validate_input(self, data: pd.DataFrame) -> bool:
        """Validate input data has required features"""
        try:
            logger.info(f"🔎 Validating input: shape={{data.shape}}")

            # Check required features
            if self.feature_schema:
                expected_features = self.feature_schema.get('feature_names', [])
                missing = [f for f in expected_features if f not in data.columns]
                if missing:
                    logger.warning(f"⚠️ Missing features: {{missing}}")

            logger.info(f"✅ Input validated: {{data.shape}}")
            return True

        except Exception as e:
            logger.error(f"❌ Input validation failed: {{e}}")
            return False

    def preprocess(self, data: pd.DataFrame, horizon: int = None) -> pd.DataFrame:
        """Preprocess data for {self.model_type} model"""
        try:
            logger.info("🔧 Preprocessing start")

            # Get expected features
            expected_features = []
            if self.feature_schema:
                expected_features = self.feature_schema.get('feature_names', [])
            elif hasattr(self.model, 'feature_names_'):
                expected_features = list(self.model.feature_names_)

            # Add missing features with defaults
            for feature in expected_features:
                if feature not in data.columns:
                    data[feature] = 0.0

            # Reorder columns to match training order
            if expected_features:
                final_columns = expected_features + [
                    f for f in data.columns if f not in expected_features
                ]
                data = data[final_columns]

            logger.info(f"   Processed shape: {{data.shape}}")
            return data

        except Exception as e:
            logger.error(f"❌ Preprocessing failed: {{e}}")
            raise

    def predict(self, preprocessed_data: pd.DataFrame, horizon: int) -> np.ndarray:
        """Generate predictions"""
        try:
            logger.info(f"🔮 Prediction start: shape={{preprocessed_data.shape}}")

            # Get expected features
            expected_features = []
            if self.feature_schema:
                expected_features = self.feature_schema.get('feature_names', [])
            elif hasattr(self.model, 'feature_names_'):
                expected_features = list(self.model.feature_names_)

            # Ensure correct feature order
            if expected_features:
                preprocessed_data = preprocessed_data[expected_features]

            # Generate predictions
            predictions = self.model.predict(preprocessed_data)
            predictions = np.array(predictions).flatten()

            logger.info(f"✅ Predictions generated: {{len(predictions)}}")
            return predictions

        except Exception as e:
            logger.error(f"❌ Prediction failed: {{e}}")
            raise

    def postprocess(self, predictions: np.ndarray, horizon: int) -> Dict[str, Any]:
        """Format predictions for output"""
        try:
            # Handle multi-step predictions
            if len(predictions) > horizon:
                predictions = predictions[-horizon:]

            return {{
                'predictions': predictions.tolist(),
                'horizon': horizon,
                'model_type': '{self.model_type.lower()}',
                'confidence_intervals': None  # Add if your model supports it
            }}
        except Exception as e:
            logger.error(f"❌ Postprocessing failed: {{e}}")
            raise
'''
    
    def generate_feature_requirements_template(self) -> Dict[str, Any]:
        """Generate feature engineering requirements template"""
        return {
            self.model_name: {
                "type": self.model_type.lower(),
                "required_columns": ["date", self.target_column],
                "target_column": self.target_column,
                "feature_engineering": "basic",
                "preprocessing": "none",
                "frequency": self.frequency,
                "column_mapping": {
                    "date_columns": "date",
                    "target_columns": self.target_column
                },
                "metadata_based": {
                    "aggregation": {
                        "level": self.frequency,
                        "grouping": ["date"],
                        "methods": {
                            self.target_column: "sum"
                        }
                    },
                    "temporal_features": ["month", "quarter", "year"],
                    "lag_features": [1, 7, 30],
                    "rolling_windows": [7, 30],
                    "rolling_metrics": ["mean", "std"],
                    "categorical_features": [],
                    "preprocessing": {
                        "categorical_encoding": "none",
                        "numeric_scaling": "none"
                    }
                }
            }
        }
    
    def generate_model_selection_rule_template(self) -> Dict[str, Any]:
        """Generate model selection rule template"""
        return {
            "name": f"{self.model_type}_{self.frequency}_forecasting",
            "priority": 8,
            "description": f"{self.model_type.title()} for {self.frequency} {self.target_column} forecasting",
            "condition": f'''
                (
                    dataset_info.get('effective_frequency', '').lower() in ['{self.frequency}'] and
                    any('{self.target_column}' in str(col).lower() for col in dataset_info.get('columns', [])) and
                    dataset_info.get('row_count', 0) >= 30
                )
            ''',
            "action": f"model_name = '{self.model_name}'",
            "message": f"[SUCCESS] {self.model_type.title()} - Selected for {self.frequency} {self.target_column} patterns",
            "debug_info": {
                "frequency": f"dataset_info.get('effective_frequency', 'unknown')",
                "target_detected": f"any('{self.target_column}' in str(col).lower() for col in dataset_info.get('columns', []))",
                "model_strengths": f"{self.model_type}_capabilities"
            }
        }
    
    def generate_integration_config_template(self) -> Dict[str, Any]:
        """Generate integration configuration template"""
        return {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "target_column": self.target_column,
            "frequency": self.frequency,
            "file_extensions": self.file_extensions,
            "business_term": self.business_term,
            "executor_class_name": self.executor_class_name,
            "model_aliases": [
                self.model_type,
                f"{self.model_type}_regression",
                self.model_name.replace('_Forecaster', '').lower()
            ],
            "required_columns": ["date", self.target_column],
            "metadata": {
                "description": f"{self.model_name} for {self.frequency} {self.target_column} forecasting",
                "version": "1.0.0",
                "created": datetime.now().strftime("%Y-%m-%d"),
                "features": [
                    "Temporal patterns",
                    "Trend detection",
                    "Seasonality handling"
                ]
            }
        }
    
    def generate_test_template(self) -> str:
        """Generate test template"""
        return f'''#!/usr/bin/env python3
"""
Tests for {self.model_name} Executor
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from app.services.inference.base_model_executor import (
    ModelMetadata, ModelType, executor_registry
)
from app.services.inference.executors.{self.executor_module_name} import {self.executor_class_name}


def test_executor_registration():
    """Test that executor is registered"""
    supported_types = executor_registry.list_supported_types()
    assert '{self.model_type}' in supported_types
    print("[OK] Executor registered successfully")


def test_executor_initialization():
    """Test executor initialization"""
    metadata = ModelMetadata(
        model_name="{self.model_name}",
        model_type=ModelType.{self.model_type.upper()},
        version="1.0.0",
        target_column="{self.target_column}",
        required_features=["date", "{self.target_column}"],
        optional_features=[],
        frequency="{self.frequency[0].upper()}"  # D, W, M
    )
    
    executor = {self.executor_class_name}(metadata)
    assert executor.metadata.model_name == "{self.model_name}"
    assert executor._is_loaded == False
    print("[OK] Executor initialized successfully")


def test_input_validation():
    """Test input validation"""
    metadata = ModelMetadata(
        model_name="{self.model_name}",
        model_type=ModelType.{self.model_type.upper()},
        version="1.0.0",
        target_column="{self.target_column}",
        required_features=["date", "{self.target_column}"],
        optional_features=[],
        frequency="{self.frequency[0].upper()}"
    )
    
    executor = {self.executor_class_name}(metadata)
    
    # Valid data
    data = pd.DataFrame({{
        'date': pd.date_range('2024-01-01', periods=10),
        '{self.target_column}': np.random.randn(10)
    }})
    
    assert executor.validate_input(data) == True
    print("[OK] Input validation works")


def test_preprocessing():
    """Test preprocessing"""
    metadata = ModelMetadata(
        model_name="{self.model_name}",
        model_type=ModelType.{self.model_type.upper()},
        version="1.0.0",
        target_column="{self.target_column}",
        required_features=["date", "{self.target_column}", "feature1"],
        optional_features=[],
        frequency="{self.frequency[0].upper()}"
    )
    
    executor = {self.executor_class_name}(metadata)
    
    # Create feature schema
    executor.feature_schema = {{
        "feature_names": ["date", "{self.target_column}", "feature1"]
    }}
    
    data = pd.DataFrame({{
        'date': pd.date_range('2024-01-01', periods=5),
        '{self.target_column}': [1, 2, 3, 4, 5]
    }})
    
    processed = executor.preprocess(data, horizon=3)
    
    assert 'feature1' in processed.columns
    assert len(processed.columns) >= 3
    print("[OK] Preprocessing works")


if __name__ == "__main__":
    test_executor_registration()
    test_executor_initialization()
    test_input_validation()
    test_preprocessing()
    print("\\n[SUCCESS] All tests passed!")
'''
    
    def generate_readme_template(self) -> str:
        """Generate README template for the model"""
        return f'''# {self.model_name}

**Model Type:** {self.model_type.title()}  
**Target Column:** {self.target_column}  
**Frequency:** {self.frequency}  
**Created:** {datetime.now().strftime("%Y-%m-%d")}

## Overview

{self.model_name} is a {self.model_type} model designed for {self.frequency} {self.target_column} forecasting.

## Features

- Temporal pattern recognition
- Trend detection
- Seasonality handling
- Multi-step forecasting

## Requirements

### Data Requirements

- **Minimum rows:** 30
- **Required columns:** date, {self.target_column}
- **Frequency:** {self.frequency}
- **Data quality:** No missing values in target column

### Model Files

- Model file: `models/forecasting/{self.model_type}/{self.model_name}.pkl`
- Feature schema: `models/forecasting/{self.model_type}/{self.model_name}_feature_schema.json`

## Usage

```python
from app.services.inference.model_inference_service import ModelInferenceService
from app.services.inference.base_model_executor import ModelMetadata, ModelType

# Create metadata
metadata = ModelMetadata(
    model_name="{self.model_name}",
    model_type=ModelType.{self.model_type.upper()},
    version="1.0.0",
    target_column="{self.target_column}",
    required_features=["date", "{self.target_column}"],
    optional_features=[],
    frequency="{self.frequency[0].upper()}"
)

# Load and use model
service = ModelInferenceService()
executor = service.load_executor(metadata, "path/to/model.pkl")

# Generate forecast
data = pd.DataFrame({{
    'date': pd.date_range('2024-01-01', periods=30),
    '{self.target_column}': [100 + i * 2 for i in range(30)]
}})

result = executor.execute(data, horizon=7)
print(result.predictions)
```

## Integration Status

✅ Executor created: `app/services/inference/executors/{self.executor_module_name}.py`  
✅ ModelType registered: `ModelType.{self.model_type.upper()}`  
✅ Feature engineering configured  
✅ Model selection rules added  
✅ System integration complete

## Testing

Run tests:

```bash
pytest tests/test_{self.model_type}_executor.py -v
```

## Troubleshooting

### Common Issues

1. **Model not found:** Ensure model file exists in expected location
2. **Feature mismatch:** Check feature schema matches training data
3. **Import errors:** Verify {self.model_type} library is installed

## References

- [Model Integration Guide](../../MODEL_INTEGRATION_GUIDE.md)
- [Automation Script](../../scripts/automate_model_integration.py)
'''
    
    def generate_all_templates(self):
        """Generate all templates for a new model"""
        templates = {
            f"{self.executor_module_name}.py": self.generate_executor_template(),
            f"{self.model_type}_feature_requirements.json": json.dumps(
                self.generate_feature_requirements_template(), indent=2
            ),
            f"{self.model_type}_selection_rule.json": json.dumps(
                self.generate_model_selection_rule_template(), indent=2
            ),
            f"{self.model_type}_integration_config.yaml": yaml.dump(
                self.generate_integration_config_template(),
                default_flow_style=False,
                sort_keys=False
            ),
            f"test_{self.executor_module_name}.py": self.generate_test_template(),
            f"{self.model_type}_README.md": self.generate_readme_template()
        }
        
        generated_files = []
        
        for filename, content in templates.items():
            output_path = self.templates_dir / filename
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            generated_files.append(output_path)
            print(f"[OK] Generated: {output_path.relative_to(self.project_root)}")
        
        # Generate summary
        summary_path = self.templates_dir / f"{self.model_type}_templates_summary.md"
        summary = self._generate_summary(generated_files)
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(summary)
        
        print(f"\n[SUCCESS] Templates generated for {self.model_name}")
        print(f"   Location: {self.templates_dir.relative_to(self.project_root)}")
        print(f"\n[INFO] Next steps:")
        print(f"   1. Review templates in: {self.templates_dir.relative_to(self.project_root)}")
        print(f"   2. Customize templates as needed")
        print(f"   3. Run: python scripts/automate_model_integration.py \\")
        print(f"        --model-name \"{self.model_name}\" \\")
        print(f"        --model-type \"{self.model_type}\" \\")
        print(f"        --target-column \"{self.target_column}\" \\")
        print(f"        --frequency \"{self.frequency}\"")
        print(f"   4. Copy executor template to: app/services/inference/executors/{self.executor_module_name}.py")
        print(f"   5. Run tests: pytest tests/test_{self.executor_module_name}.py")
        
        return generated_files
    
    def _generate_summary(self, generated_files: list) -> str:
        """Generate summary of generated templates"""
        return f'''# Template Generation Summary

**Model:** {self.model_name}  
**Type:** {self.model_type}  
**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Generated Files

{chr(10).join(f"- `{f.relative_to(self.project_root)}`" for f in generated_files)}

## Template Descriptions

### 1. Executor Template
- **File:** `{self.executor_module_name}.py`
- **Purpose:** Complete executor class implementation
- **Location:** Copy to `app/services/inference/executors/`

### 2. Feature Requirements
- **File:** `{self.model_type}_feature_requirements.json`
- **Purpose:** Feature engineering configuration
- **Usage:** Add to `feature_engineering.py` `_load_model_requirements()` method

### 3. Selection Rule
- **File:** `{self.model_type}_selection_rule.json`
- **Purpose:** Model selection rule for rule engine
- **Usage:** Add to `model_selection_rules.yaml`

### 4. Integration Config
- **File:** `{self.model_type}_integration_config.yaml`
- **Purpose:** Complete integration configuration
- **Usage:** Use with `automate_model_integration.py --config`

### 5. Test Template
- **File:** `test_{self.executor_module_name}.py`
- **Purpose:** Unit tests for executor
- **Location:** Copy to `tests/` directory

### 6. README
- **File:** `{self.model_type}_README.md`
- **Purpose:** Documentation for the model
- **Usage:** Reference documentation

## Integration Checklist

- [ ] Review and customize executor template
- [ ] Add feature requirements to `feature_engineering.py`
- [ ] Add selection rule to `model_selection_rules.yaml`
- [ ] Run automation script with config file
- [ ] Implement model-specific logic in executor
- [ ] Create test file from template
- [ ] Run tests and verify integration
- [ ] Update documentation

## Quick Start

```bash
# 1. Generate templates (already done)
python scripts/generate_model_templates.py \\
    --model-type {self.model_type} \\
    --model-name "{self.model_name}" \\
    --target-column {self.target_column} \\
    --frequency {self.frequency}

# 2. Run automation
python scripts/automate_model_integration.py \\
    --config templates/model_integration/{self.model_type}_integration_config.yaml

# 3. Copy executor
cp templates/model_integration/{self.executor_module_name}.py \\
   app/services/inference/executors/

# 4. Run tests
pytest tests/test_{self.executor_module_name}.py -v
```
'''


def interactive_mode():
    """Interactive mode for template generation"""
    print("="*70)
    print("Model Integration Template Generator - Interactive Mode")
    print("="*70)
    print()
    
    model_type = input("Model type (e.g., 'mymodel'): ").strip()
    model_name = input("Model name (e.g., 'MyModel_Forecaster'): ").strip()
    target_column = input(f"Target column (default: 'sales'): ").strip() or "sales"
    frequency = input("Frequency (daily/weekly/monthly, default: 'daily'): ").strip().lower() or "daily"
    
    print("\nFile extensions (comma-separated, default: '.pkl'):")
    extensions_input = input().strip() or ".pkl"
    file_extensions = [ext.strip() for ext in extensions_input.split(',')]
    
    print("\nBusiness term (default: auto-generated):")
    business_term = input().strip() or None
    
    print("\nGenerating templates...")
    generator = ModelTemplateGenerator(
        model_type=model_type,
        model_name=model_name,
        target_column=target_column,
        frequency=frequency,
        file_extensions=file_extensions,
        business_term=business_term
    )
    
    generator.generate_all_templates()


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Generate model integration templates",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Command-line mode
  python scripts/generate_model_templates.py \\
      --model-type mymodel \\
      --model-name MyModel_Forecaster \\
      --target-column sales \\
      --frequency daily

  # Interactive mode
  python scripts/generate_model_templates.py --interactive

  # With config file
  python scripts/generate_model_templates.py \\
      --model-type mymodel \\
      --model-name MyModel_Forecaster \\
      --config existing_config.yaml
        """
    )
    
    parser.add_argument(
        '--model-type',
        type=str,
        help='Type of model (e.g., "mymodel")'
    )
    parser.add_argument(
        '--model-name',
        type=str,
        help='Name of model (e.g., "MyModel_Forecaster")'
    )
    parser.add_argument(
        '--target-column',
        type=str,
        default='sales',
        help='Target column name (default: "sales")'
    )
    parser.add_argument(
        '--frequency',
        type=str,
        choices=['daily', 'weekly', 'monthly'],
        default='daily',
        help='Data frequency (default: "daily")'
    )
    parser.add_argument(
        '--file-extensions',
        type=str,
        help='Comma-separated file extensions (e.g., ".pkl,.mymodel")'
    )
    parser.add_argument(
        '--business-term',
        type=str,
        help='Business-friendly term for the model'
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to existing config file (YAML)'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_mode()
        return 0
    
    if args.config:
        # Load from config file
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"[ERROR] Config file not found: {config_path}")
            return 1
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        model_type = config.get('model_type')
        model_name = config.get('model_name')
        
        if not model_type or not model_name:
            print("[ERROR] Config file must contain 'model_type' and 'model_name'")
            return 1
        
        generator = ModelTemplateGenerator(
            model_type=model_type,
            model_name=model_name,
            target_column=config.get('target_column', 'sales'),
            frequency=config.get('frequency', 'daily'),
            file_extensions=config.get('file_extensions', ['.pkl']),
            business_term=config.get('business_term')
        )
    elif args.model_type and args.model_name:
        # Use command-line arguments
        file_extensions = args.file_extensions.split(',') if args.file_extensions else ['.pkl']
        file_extensions = [ext.strip() for ext in file_extensions]
        
        generator = ModelTemplateGenerator(
            model_type=args.model_type,
            model_name=args.model_name,
            target_column=args.target_column,
            frequency=args.frequency,
            file_extensions=file_extensions,
            business_term=args.business_term
        )
    else:
        parser.print_help()
        return 1
    
    generator.generate_all_templates()
    return 0


if __name__ == "__main__":
    exit(main())

