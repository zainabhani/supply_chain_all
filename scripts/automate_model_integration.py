#!/usr/bin/env python3
"""
Model Integration Automation Script
Automatically updates all necessary system files when new ML models are added.

Usage:
    python scripts/automate_model_integration.py \
        --model-name "MyModel_Forecaster" \
        --model-type "mymodel" \
        --target-column "sales" \
        --frequency "daily" \
        --file-extensions ".pkl,.mymodel"

Or use a config file:
    python scripts/automate_model_integration.py --config config.yaml
"""

import os
import re
import yaml
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
import argparse
import shutil
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelIntegrationAutomator:
    """Automates integration of new ML models into the system"""
    
    def __init__(
        self,
        model_name: str,
        model_type: str,
        target_column: str,
        frequency: str,
        file_extensions: List[str] = None,
        executor_class_name: str = None,
        business_term: str = None,
        model_aliases: List[str] = None,
        required_columns: List[str] = None
    ):
        self.model_name = model_name
        self.model_type = model_type.lower()
        self.target_column = target_column
        self.frequency = frequency.lower()
        self.file_extensions = file_extensions or ['.pkl']
        self.executor_class_name = executor_class_name or self._generate_executor_class_name()
        self.business_term = business_term or f"{model_type} forecasting system"
        self.model_aliases = model_aliases or [model_type]
        self.required_columns = required_columns or ["date", target_column]
        
        self.project_root = Path(__file__).parent.parent
        self.backup_dir = self.project_root / ".automation_backups" / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.files_updated = []
        self.errors = []
        
    def _generate_executor_class_name(self) -> str:
        """Generate executor class name from model name"""
        # Remove common suffixes and clean up
        name = self.model_name.replace('_Forecaster', '').replace('_', '').replace('-', '')
        # Capitalize appropriately
        return f"{name}Executor"
    
    def _backup_file(self, file_path: Path):
        """Create backup of file before modification"""
        if file_path.exists():
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            backup_path = self.backup_dir / file_path.relative_to(self.project_root)
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file_path, backup_path)
            logger.debug(f"📋 Backed up: {file_path} → {backup_path}")
    
    def automate_integration(self) -> bool:
        """Main automation workflow - updates all 11 required files"""
        logger.info(f"🚀 Starting automation for model: {self.model_name}")
        logger.info(f"   Type: {self.model_type}, Target: {self.target_column}, Frequency: {self.frequency}")
        
        try:
            # Phase 1: Core Executor Files (3 files)
            logger.info("\n📦 Phase 1: Core Executor Files")
            self.update_base_model_executor()
            self.create_model_executor()
            self.update_package_imports()
            
            # Phase 2: Service Integration (2 files)
            logger.info("\n🔧 Phase 2: Service Integration")
            self.update_model_inference_service()
            self.update_feature_engineering()
            
            # Phase 3: System-Wide Integration (3 files)
            logger.info("\n🌐 Phase 3: System-Wide Integration")
            self.update_shared_utilities()
            self.update_rule_engine()
            self.update_model_repository()
            
            # Phase 4: LLM Integration (3 files)
            logger.info("\n💬 Phase 4: LLM Integration")
            self.update_interpretation_service()
            self.update_forecast_agent()
            self.update_rag_knowledge()
            
            if self.errors:
                logger.warning(f"⚠️  Completed with {len(self.errors)} errors:")
                for error in self.errors:
                    logger.warning(f"   - {error}")
                return False
            
            logger.info(f"\n✅ Successfully integrated model: {self.model_name}")
            self.generate_summary_report()
            return True
            
        except Exception as e:
            logger.error(f"❌ Automation failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    # ========================================================================
    # Phase 1: Core Executor Files
    # ========================================================================
    
    def update_base_model_executor(self):
        """Update base_model_executor.py with new ModelType enum value"""
        file_path = self.project_root / "app/services/inference/base_model_executor.py"
        
        try:
            self._backup_file(file_path)
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Check if already exists
            if f'{self.model_type.upper()} = "{self.model_type.lower()}"' in content:
                logger.info(f"   ⏭️  ModelType.{self.model_type.upper()} already exists")
                return
            
            # Find ModelType enum and add new entry before CUSTOM
            pattern = r'(class ModelType\(Enum\):.*?\n)((?:    [A-Z_]+ = "[^"]+"\n)+?)(    CUSTOM = "custom")'
            match = re.search(pattern, content, re.MULTILINE)
            
            if match:
                enum_entries = match.group(2)
                new_entry = f"    {self.model_type.upper()} = \"{self.model_type.lower()}\"\n"
                
                # Insert before CUSTOM
                updated_content = content.replace(
                    match.group(2) + match.group(3),
                    enum_entries + new_entry + match.group(3)
                )
                
                with open(file_path, 'w') as f:
                    f.write(updated_content)
                
                self.files_updated.append(str(file_path))
                logger.info(f"   ✅ Updated base_model_executor.py: Added ModelType.{self.model_type.upper()}")
            else:
                raise ValueError("Could not find ModelType enum in base_model_executor.py")
                
        except Exception as e:
            error_msg = f"Failed to update base_model_executor.py: {e}"
            logger.error(f"   ❌ {error_msg}")
            self.errors.append(error_msg)
    
    def create_model_executor(self):
        """Create model executor file with template"""
        executor_dir = self.project_root / "app/services/inference/executors"
        executor_file = executor_dir / f"{self.model_type.lower()}_executor.py"
        
        try:
            if executor_file.exists():
                logger.info(f"   ⏭️  Executor file already exists: {executor_file}")
                return
            
            executor_template = f'''# app/services/inference/executors/{self.model_type.lower()}_executor.py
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
            
            executor_file.parent.mkdir(parents=True, exist_ok=True)
            with open(executor_file, 'w') as f:
                f.write(executor_template)
            
            self.files_updated.append(str(executor_file))
            logger.info(f"   ✅ Created executor: {executor_file.name}")
            
        except Exception as e:
            error_msg = f"Failed to create executor file: {e}"
            logger.error(f"   ❌ {error_msg}")
            self.errors.append(error_msg)
    
    def update_package_imports(self):
        """Update __init__.py to import new executor"""
        file_path = self.project_root / "app/services/inference/__init__.py"
        
        try:
            self._backup_file(file_path)
            with open(file_path, 'r') as f:
                content = f.read()
            
            executor_class = self.executor_class_name
            executor_module = f"{self.model_type.lower()}_executor"
            
            # Add import if not exists
            import_line = f"from app.services.inference.executors.{executor_module} import {executor_class}"
            if import_line not in content:
                # Find the last executor import
                pattern = r'(from app\.services\.inference\.executors\.\w+_executor import \w+Executor\n)'
                matches = list(re.finditer(pattern, content))
                if matches:
                    last_match = matches[-1]
                    insert_pos = last_match.end()
                    content = content[:insert_pos] + import_line + "\n" + content[insert_pos:]
                else:
                    # Add after generic executor import
                    content = content.replace(
                        "from app.services.inference.executors.generic_executor import GenericExecutor\n",
                        f"from app.services.inference.executors.generic_executor import GenericExecutor\n{import_line}\n"
                    )
            
            # Add to __all__ if not exists
            if executor_class not in content:
                # Find __all__ list
                pattern = r"(__all__ = \[)(.*?)(\])"
                match = re.search(pattern, content, re.DOTALL)
                if match:
                    all_list = match.group(2)
                    if executor_class not in all_list:
                        # Add before GenericExecutor or at end
                        if 'GenericExecutor' in all_list:
                            all_list = all_list.replace(
                                "    'GenericExecutor',",
                                f"    '{executor_class}',\n    'GenericExecutor',"
                            )
                        else:
                            all_list = all_list.rstrip() + f"\n    '{executor_class}',"
                        content = content.replace(match.group(2), all_list)
            
            with open(file_path, 'w') as f:
                f.write(content)
            
            self.files_updated.append(str(file_path))
            logger.info(f"   ✅ Updated __init__.py: Added {executor_class}")
            
        except Exception as e:
            error_msg = f"Failed to update __init__.py: {e}"
            logger.error(f"   ❌ {error_msg}")
            self.errors.append(error_msg)
    
    # ========================================================================
    # Phase 2: Service Integration
    # ========================================================================
    
    def update_model_inference_service(self):
        """Update model_inference_service.py with file extensions and model type mapping"""
        file_path = self.project_root / "app/services/inference/model_inference_service.py"
        
        try:
            self._backup_file(file_path)
            with open(file_path, 'r') as f:
                content = f.read()
            
            # 1. Add file extensions (around line 83)
            extensions_pattern = r'(extensions = \{)(.*?)(\s+\})'
            match = re.search(extensions_pattern, content, re.DOTALL)
            if match:
                extensions_content = match.group(2)
                new_extension_entry = f"                    ModelType.{self.model_type.upper()}: {self.file_extensions},\n"
                
                if f"ModelType.{self.model_type.upper()}" not in extensions_content:
                    # Add before the closing brace
                    updated_extensions = extensions_content.rstrip() + "                    " + new_extension_entry
                    content = content.replace(extensions_content, updated_extensions)
            
            # 2. Add model type mapping (around line 329)
            type_map_pattern = r'(model_type_map = \{)(.*?)(\s+\})'
            match = re.search(type_map_pattern, content, re.DOTALL)
            if match:
                type_map_content = match.group(2)
                
                # Add main mapping
                if f"'{self.model_type}':" not in type_map_content:
                    new_mapping = f"            '{self.model_type}': ModelType.{self.model_type.upper()},\n"
                    # Add aliases
                    for alias in self.model_aliases:
                        if alias != self.model_type and f"'{alias}':" not in type_map_content:
                            new_mapping += f"            '{alias}': ModelType.{self.model_type.upper()},  # Alias\n"
                    
                    # Insert before 'custom' entry
                    if "'custom':" in type_map_content:
                        type_map_content = type_map_content.replace(
                            "            'custom': ModelType.CUSTOM",
                            new_mapping + "            'custom': ModelType.CUSTOM"
                        )
                    else:
                        type_map_content = type_map_content.rstrip() + "            " + new_mapping
                    
                    content = content.replace(match.group(2), type_map_content)
            
            with open(file_path, 'w') as f:
                f.write(content)
            
            self.files_updated.append(str(file_path))
            logger.info(f"   ✅ Updated model_inference_service.py: Added extensions and type mapping")
            
        except Exception as e:
            error_msg = f"Failed to update model_inference_service.py: {e}"
            logger.error(f"   ❌ {error_msg}")
            self.errors.append(error_msg)
    
    def update_feature_engineering(self):
        """Update feature_engineering.py with model requirements"""
        file_path = self.project_root / "app/services/transformation/feature_engineering.py"
        
        try:
            self._backup_file(file_path)
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Find _load_model_requirements method
            requirements_pattern = r'(def _load_model_requirements\(self\) -> Dict\[str, Any\]:.*?return \{)(.*?)(\s+\})'
            match = re.search(requirements_pattern, content, re.DOTALL)
            
            if match:
                requirements_content = match.group(2)
                
                # Check if already exists
                if f'"{self.model_name}"' in requirements_content:
                    logger.info(f"   ⏭️  Model requirements already exist for {self.model_name}")
                    return
                
                new_requirement = f'''
        "{self.model_name}": {{
            "type": "{self.model_type.lower()}",
            "required_columns": {self.required_columns},
            "target_column": "{self.target_column}",
            "feature_engineering": "basic",
            "preprocessing": "none",
            "frequency": "{self.frequency}",
            "column_mapping": {{
                "date_columns": "date",
                "target_columns": "{self.target_column}"
            }}
        }},'''
                
                # Insert before closing brace
                updated_requirements = requirements_content.rstrip() + new_requirement + "\n"
                content = content.replace(requirements_content, updated_requirements)
                
                with open(file_path, 'w') as f:
                    f.write(content)
                
                self.files_updated.append(str(file_path))
                logger.info(f"   ✅ Updated feature_engineering.py: Added {self.model_name} requirements")
            else:
                raise ValueError("Could not find _load_model_requirements method")
                
        except Exception as e:
            error_msg = f"Failed to update feature_engineering.py: {e}"
            logger.error(f"   ❌ {error_msg}")
            self.errors.append(error_msg)
    
    # ========================================================================
    # Phase 3: System-Wide Integration
    # ========================================================================
    
    def update_shared_utilities(self):
        """Update shared_utils.py normalize_model_type function"""
        file_path = self.project_root / "app/services/shared_utils.py"
        
        try:
            self._backup_file(file_path)
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Find normalize_model_type function
            pattern = r'(def normalize_model_type\(db_model_type: str\) -> str:.*?type_mapping = \{)(.*?)(\s+\})'
            match = re.search(pattern, content, re.DOTALL)
            
            if match:
                type_mapping_content = match.group(2)
                
                # Check if already exists
                if f"'{self.model_type}':" in type_mapping_content:
                    logger.info(f"   ⏭️  Model type mapping already exists for {self.model_type}")
                    return
                
                # Add mappings
                new_mappings = f'''        # {self.model_name} variants
        '{self.model_type}_regression': '{self.model_type}',
        '{self.model_type}': '{self.model_type}',
        
        '''
                
                # Insert before fallback
                if "'custom':" in type_mapping_content:
                    type_mapping_content = type_mapping_content.replace(
                        "        # Fallback",
                        new_mappings + "        # Fallback"
                    )
                else:
                    type_mapping_content = type_mapping_content.rstrip() + "        " + new_mappings
                
                content = content.replace(match.group(2), type_mapping_content)
                
                with open(file_path, 'w') as f:
                    f.write(content)
                
                self.files_updated.append(str(file_path))
                logger.info(f"   ✅ Updated shared_utils.py: Added {self.model_type} normalization")
            else:
                raise ValueError("Could not find normalize_model_type function")
                
        except Exception as e:
            error_msg = f"Failed to update shared_utils.py: {e}"
            logger.error(f"   ❌ {error_msg}")
            self.errors.append(error_msg)
    
    def update_rule_engine(self):
        """Update rule_engine.py _resolve_model_name method"""
        file_path = self.project_root / "app/knowledge_base/rule_layer/rule_engine.py"
        
        try:
            self._backup_file(file_path)
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Find _resolve_model_name method and model_name_mapping dict
            pattern = r'(model_name_mapping = \{)(.*?)(\s+\})'
            match = re.search(pattern, content, re.DOTALL)
            
            if match:
                mapping_content = match.group(2)
                
                # Check if already exists
                if f"'{self.model_name}'" in mapping_content or any(f"'{alias}':" in mapping_content for alias in self.model_aliases):
                    logger.info(f"   ⏭️  Model name mappings already exist")
                    return
                
                # Add mappings for all aliases
                new_mappings = ""
                for alias in self.model_aliases:
                    # Capitalize first letter for display name
                    display_name = alias.capitalize()
                    new_mappings += f"        '{display_name}': '{self.model_name}',\n"
                    new_mappings += f"        '{alias}': '{self.model_name}',\n"
                
                # Insert before the closing brace or after last mapping
                if new_mappings:
                    mapping_content = mapping_content.rstrip() + "\n        # NEW: " + self.model_name + " aliases\n        " + new_mappings.rstrip()
                    content = content.replace(match.group(2), mapping_content)
                    
                    with open(file_path, 'w') as f:
                        f.write(content)
                    
                    self.files_updated.append(str(file_path))
                    logger.info(f"   ✅ Updated rule_engine.py: Added {self.model_name} aliases")
            else:
                raise ValueError("Could not find model_name_mapping in rule_engine.py")
                
        except Exception as e:
            error_msg = f"Failed to update rule_engine.py: {e}"
            logger.error(f"   ❌ {error_msg}")
            self.errors.append(error_msg)
    
    def update_model_repository(self):
        """Update model_repository.py _verify_model_exists method"""
        file_path = self.project_root / "app/repositories/model_repository.py"
        
        try:
            self._backup_file(file_path)
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Find valid_model_names list
            pattern = r'(valid_model_names = \[)(.*?)(\s+\])'
            match = re.search(pattern, content, re.DOTALL)
            
            if match:
                names_content = match.group(2)
                
                # Check if already exists
                if f'"{self.model_name}"' in names_content:
                    logger.info(f"   ⏭️  Model name already in valid_model_names")
                    return
                
                # Add model name
                new_entry = f'            "{self.model_name}",  # NEW\n'
                names_content = names_content.rstrip() + "\n            " + new_entry
                content = content.replace(match.group(2), names_content)
                
                with open(file_path, 'w') as f:
                    f.write(content)
                
                self.files_updated.append(str(file_path))
                logger.info(f"   ✅ Updated model_repository.py: Added {self.model_name} to valid names")
            else:
                raise ValueError("Could not find valid_model_names list")
                
        except Exception as e:
            error_msg = f"Failed to update model_repository.py: {e}"
            logger.error(f"   ❌ {error_msg}")
            self.errors.append(error_msg)
    
    # ========================================================================
    # Phase 4: LLM Integration
    # ========================================================================
    
    def update_interpretation_service(self):
        """Update interpretation_service.py _convert_to_business_terms method"""
        file_path = self.project_root / "app/services/llm/interpretation_service.py"
        
        try:
            self._backup_file(file_path)
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Find term_mapping dict in _convert_to_business_terms
            pattern = r'(term_mapping = \{)(.*?)(\s+\})'
            match = re.search(pattern, content, re.DOTALL)
            
            if match:
                mapping_content = match.group(2)
                
                # Check if already exists
                if f"'{self.model_type}':" in mapping_content:
                    logger.info(f"   ⏭️  Business term mapping already exists")
                    return
                
                # Add mappings
                new_mappings = f'''        '{self.model_type}': '{self.business_term}',
        '{self.model_type.lower()}': '{self.business_term}',
        
        '''
                
                # Insert before closing brace
                mapping_content = mapping_content.rstrip() + "\n        # NEW: " + self.model_name + "\n        " + new_mappings.rstrip()
                content = content.replace(match.group(2), mapping_content)
                
                with open(file_path, 'w') as f:
                    f.write(content)
                
                self.files_updated.append(str(file_path))
                logger.info(f"   ✅ Updated interpretation_service.py: Added business terms")
            else:
                raise ValueError("Could not find term_mapping in interpretation_service.py")
                
        except Exception as e:
            error_msg = f"Failed to update interpretation_service.py: {e}"
            logger.error(f"   ❌ {error_msg}")
            self.errors.append(error_msg)
    
    def update_forecast_agent(self):
        """Update simplified_forecast_agent.py _convert_to_business_terms method"""
        file_path = self.project_root / "app/services/llm/simplified_forecast_agent.py"
        
        try:
            self._backup_file(file_path)
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Find term_mapping dict in _convert_to_business_terms
            pattern = r'(term_mapping = \{)(.*?)(\s+\})'
            match = re.search(pattern, content, re.DOTALL)
            
            if match:
                mapping_content = match.group(2)
                
                # Check if already exists
                if f"'{self.model_type}':" in mapping_content:
                    logger.info(f"   ⏭️  Business term mapping already exists")
                    return
                
                # Add mappings (same as interpretation_service)
                new_mappings = f'''        '{self.model_type}': '{self.business_term}',
        '{self.model_type.lower()}': '{self.business_term}',
        
        '''
                
                # Insert before closing brace
                mapping_content = mapping_content.rstrip() + "\n        # NEW: " + self.model_name + "\n        " + new_mappings.rstrip()
                content = content.replace(match.group(2), mapping_content)
                
                with open(file_path, 'w') as f:
                    f.write(content)
                
                self.files_updated.append(str(file_path))
                logger.info(f"   ✅ Updated simplified_forecast_agent.py: Added business terms")
            else:
                raise ValueError("Could not find term_mapping in simplified_forecast_agent.py")
                
        except Exception as e:
            error_msg = f"Failed to update simplified_forecast_agent.py: {e}"
            logger.error(f"   ❌ {error_msg}")
            self.errors.append(error_msg)
    
    def update_rag_knowledge(self):
        """Update rag_setup.py load_forecasting_knowledge method"""
        file_path = self.project_root / "app/services/llm/rag_setup.py"
        
        try:
            self._backup_file(file_path)
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Find "Model Selection Guidelines" section
            pattern = r'("title": "Model Selection Guidelines.*?"content": """)(.*?)(\n""")'
            match = re.search(pattern, content, re.DOTALL)
            
            if match:
                guidelines_content = match.group(2)
                
                # Check if already exists
                if self.model_name in guidelines_content or self.model_type.capitalize() in guidelines_content:
                    logger.info(f"   ⏭️  Model already in knowledge base")
                else:
                    # Add model entry
                    new_entry = f'''
{self.model_type.capitalize()}: Best for [describe your model's strengths]
- Requires: [list requirements]
- Use when: [list use cases]
'''
                    
                    # Insert before closing quotes
                    guidelines_content = guidelines_content.rstrip() + new_entry
                    content = content.replace(match.group(2), guidelines_content)
                    
                    with open(file_path, 'w') as f:
                        f.write(content)
                    
                    self.files_updated.append(str(file_path))
                    logger.info(f"   ✅ Updated rag_setup.py: Added {self.model_name} to knowledge base")
            else:
                logger.warning(f"   ⚠️  Could not find Model Selection Guidelines section")
                
        except Exception as e:
            error_msg = f"Failed to update rag_setup.py: {e}"
            logger.error(f"   ❌ {error_msg}")
            self.errors.append(error_msg)
    
    # ========================================================================
    # Reporting
    # ========================================================================
    
    def generate_summary_report(self):
        """Generate integration summary report"""
        report_path = self.project_root / f"integration_report_{self.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        
        report = f"""# Model Integration Summary Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Model Details

- **Name**: {self.model_name}
- **Type**: {self.model_type}
- **Executor Class**: {self.executor_class_name}
- **Target Column**: {self.target_column}
- **Frequency**: {self.frequency}
- **File Extensions**: {', '.join(self.file_extensions)}
- **Business Term**: {self.business_term}

## Files Updated

### Phase 1: Core Executor Files (3 files)
✅ `app/services/inference/base_model_executor.py` - Added ModelType.{self.model_type.upper()}
✅ `app/services/inference/executors/{self.model_type.lower()}_executor.py` - Created executor
✅ `app/services/inference/__init__.py` - Added import and __all__ entry

### Phase 2: Service Integration (2 files)
✅ `app/services/inference/model_inference_service.py` - Added extensions and type mapping
✅ `app/services/transformation/feature_engineering.py` - Added model requirements

### Phase 3: System-Wide Integration (3 files)
✅ `app/services/shared_utils.py` - Added normalize_model_type mappings
✅ `app/knowledge_base/rule_layer/rule_engine.py` - Added model name aliases
✅ `app/repositories/model_repository.py` - Added to valid_model_names

### Phase 4: LLM Integration (3 files)
✅ `app/services/llm/interpretation_service.py` - Added business term mappings
✅ `app/services/llm/simplified_forecast_agent.py` - Added business term mappings
✅ `app/services/llm/rag_setup.py` - Added to knowledge base

## Total Files Updated: {len(self.files_updated)}

## Next Steps

1. **Review Changes**: Check all updated files for correctness
2. **Test Executor**: Implement actual model loading logic in executor
3. **Add Tests**: Create test file: `tests/test_{self.model_type}_executor.py`
4. **Update Documentation**: Review MODEL_INTEGRATION_GUIDE.md if needed
5. **Feature Engineering**: Customize `_prepare_{self.model_type}_data()` if needed
6. **Knowledge Base**: Update RAG knowledge with specific model capabilities
7. **Business Terms**: Refine business term mappings if needed

## Verification Commands

```bash
# Verify executor is registered
python -c "from app.services.inference.base_model_executor import executor_registry; print(executor_registry.list_supported_types())"

# Check imports
python -c "from app.services.inference import {self.executor_class_name}; print('✅ Import successful')"

# Run tests (after creating test file)
pytest tests/test_{self.model_type}_executor.py -v
```

## Backup Location

All original files were backed up to: `{self.backup_dir}`

## Errors

{len(self.errors)} error(s) occurred during integration:
{chr(10).join(f"- {e}" for e in self.errors) if self.errors else "None"}

---
**Integration Status**: {'✅ SUCCESS' if not self.errors else '⚠️ COMPLETED WITH WARNINGS'}
"""
        
        with open(report_path, 'w') as f:
            f.write(report)
        
        logger.info(f"\n📄 Integration report saved to: {report_path}")
        print("\n" + "="*70)
        print(report)
        print("="*70)


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Automate ML model integration into the forecasting system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using command-line arguments
  python scripts/automate_model_integration.py \\
      --model-name "MyModel_Forecaster" \\
      --model-type "mymodel" \\
      --target-column "sales" \\
      --frequency "daily" \\
      --file-extensions ".pkl,.mymodel" \\
      --business-term "intelligent forecasting system"

  # Using config file
  python scripts/automate_model_integration.py --config model_config.yaml
        """
    )
    
    parser.add_argument(
        '--model-name',
        type=str,
        required=False,
        help='Model name (e.g., "MyModel_Forecaster")'
    )
    parser.add_argument(
        '--model-type',
        type=str,
        required=False,
        help='Model type (e.g., "mymodel")'
    )
    parser.add_argument(
        '--target-column',
        type=str,
        required=False,
        help='Target column name (e.g., "sales")'
    )
    parser.add_argument(
        '--frequency',
        type=str,
        required=False,
        choices=['daily', 'weekly', 'monthly'],
        help='Data frequency'
    )
    parser.add_argument(
        '--file-extensions',
        type=str,
        required=False,
        help='Comma-separated file extensions (e.g., ".pkl,.mymodel")'
    )
    parser.add_argument(
        '--business-term',
        type=str,
        required=False,
        help='Business-friendly term for the model (e.g., "intelligent forecasting system")'
    )
    parser.add_argument(
        '--executor-class-name',
        type=str,
        required=False,
        help='Executor class name (auto-generated if not provided)'
    )
    parser.add_argument(
        '--model-aliases',
        type=str,
        required=False,
        help='Comma-separated aliases for the model name'
    )
    parser.add_argument(
        '--required-columns',
        type=str,
        required=False,
        help='Comma-separated required columns (default: "date,{target_column}")'
    )
    parser.add_argument(
        '--config',
        type=str,
        required=False,
        help='Path to YAML config file'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be updated without making changes'
    )
    
    args = parser.parse_args()
    
    # Load config file if provided
    config = {}
    if args.config:
        config_path = Path(args.config)
        if config_path.exists():
            config = load_config(config_path)
        else:
            logger.error(f"❌ Config file not found: {config_path}")
            return 1
    
    # Get values from args or config
    model_name = args.model_name or config.get('model_name')
    model_type = args.model_type or config.get('model_type')
    target_column = args.target_column or config.get('target_column')
    frequency = args.frequency or config.get('frequency')
    
    if not all([model_name, model_type, target_column, frequency]):
        parser.error("Missing required arguments. Provide --config file or all required arguments.")
    
    # Parse optional arguments
    file_extensions = args.file_extensions or config.get('file_extensions', ['.pkl'])
    if isinstance(file_extensions, str):
        file_extensions = [ext.strip() for ext in file_extensions.split(',')]
    
    business_term = args.business_term or config.get('business_term')
    executor_class_name = args.executor_class_name or config.get('executor_class_name')
    model_aliases = args.model_aliases or config.get('model_aliases', [])
    if isinstance(model_aliases, str):
        model_aliases = [alias.strip() for alias in model_aliases.split(',')]
    
    required_columns = args.required_columns or config.get('required_columns', ['date', target_column])
    if isinstance(required_columns, str):
        required_columns = [col.strip() for col in required_columns.split(',')]
    
    # Create automator
    automator = ModelIntegrationAutomator(
        model_name=model_name,
        model_type=model_type,
        target_column=target_column,
        frequency=frequency,
        file_extensions=file_extensions,
        executor_class_name=executor_class_name,
        business_term=business_term,
        model_aliases=model_aliases,
        required_columns=required_columns
    )
    
    if args.dry_run:
        logger.info("🔍 DRY RUN MODE - No files will be modified")
        logger.info(f"   Would integrate: {model_name} ({model_type})")
        logger.info(f"   Files that would be updated: 11")
        return 0
    
    # Run automation
    success = automator.automate_integration()
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())

