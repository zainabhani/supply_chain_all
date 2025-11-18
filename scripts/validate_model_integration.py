#!/usr/bin/env python3
"""
Model Integration Validation Script
Validates that new models are properly integrated across all system components

This script checks:
1. All 11 required files are updated
2. ModelType enum is registered
3. Executor is created and registered
4. Imports are correct
5. Feature engineering includes model
6. System-wide integration is complete
7. LLM integration is complete
"""

import sys
import re
import yaml
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
import ast
import logging

logging.basicConfig(level=logging.WARNING, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelIntegrationValidator:
    """Validates model integration completeness"""
    
    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = project_root or Path(__file__).parent.parent
        
        # All 11 required files that must be updated
        self.required_files = {
            "base_model_executor": "app/services/inference/base_model_executor.py",
            "executor_file": None,  # Will be determined dynamically
            "package_init": "app/services/inference/__init__.py",
            "model_inference_service": "app/services/inference/model_inference_service.py",
            "feature_engineering": "app/services/transformation/feature_engineering.py",
            "shared_utils": "app/services/shared_utils.py",
            "rule_engine": "app/knowledge_base/rule_layer/rule_engine.py",
            "model_repository": "app/repositories/model_repository.py",
            "interpretation_service": "app/services/llm/interpretation_service.py",
            "forecast_agent": "app/services/llm/simplified_forecast_agent.py",
            "rag_setup": "app/services/llm/rag_setup.py"
        }
        
        self.errors = []
        self.warnings = []
        self.staged_files = self._get_staged_files()
    
    def _get_staged_files(self) -> Set[str]:
        """Get list of staged files from git"""
        try:
            result = subprocess.run(
                ['git', 'diff', '--cached', '--name-only', '--diff-filter=ACMR'],
                capture_output=True,
                text=True,
                cwd=self.project_root
            )
            if result.returncode == 0:
                return set(result.stdout.strip().split('\n'))
            return set()
        except Exception:
            return set()
    
    def _read_file(self, file_path: Path) -> Optional[str]:
        """Safely read file content"""
        try:
            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
        except Exception as e:
            logger.debug(f"Could not read {file_path}: {e}")
        return None
    
    def check_model_type_in_enum(self, model_type: str) -> Tuple[bool, str]:
        """Check if ModelType enum includes the new model type"""
        file_path = self.project_root / self.required_files["base_model_executor"]
        content = self._read_file(file_path)
        
        if not content:
            return False, f"Could not read {file_path}"
        
        # Check for enum entry
        pattern = rf'{model_type.upper()}\s*=\s*["\']{model_type.lower()}["\']'
        if re.search(pattern, content):
            return True, "ModelType enum entry found"
        
        return False, f"ModelType.{model_type.upper()} not found in enum"
    
    def check_executor_file_exists(self, model_type: str) -> Tuple[bool, str]:
        """Check if executor file exists"""
        executor_file = self.project_root / "app/services/inference/executors" / f"{model_type.lower()}_executor.py"
        
        if executor_file.exists():
            return True, f"Executor file exists: {executor_file.name}"
        
        return False, f"Executor file missing: {executor_file.name}"
    
    def check_executor_registration(self, model_type: str) -> Tuple[bool, str]:
        """Check if executor has @register_executor decorator"""
        executor_file = self.project_root / "app/services/inference/executors" / f"{model_type.lower()}_executor.py"
        content = self._read_file(executor_file)
        
        if not content:
            return False, "Could not read executor file"
        
        # Check for registration decorator
        pattern = rf'@register_executor\(ModelType\.{model_type.upper()}\)'
        if re.search(pattern, content):
            return True, "Executor registration decorator found"
        
        return False, f"@register_executor(ModelType.{model_type.upper()}) decorator missing"
    
    def check_package_imports(self, model_type: str, executor_class: str) -> Tuple[bool, str]:
        """Check if executor is imported in __init__.py"""
        file_path = self.project_root / self.required_files["package_init"]
        content = self._read_file(file_path)
        
        if not content:
            return False, f"Could not read {file_path}"
        
        # Check for import
        executor_module = f"{model_type.lower()}_executor"
        import_pattern = rf'from app\.services\.inference\.executors\.{executor_module} import {executor_class}'
        
        if re.search(import_pattern, content):
            # Check if in __all__
            if executor_class in content and "__all__" in content:
                all_pattern = rf"['\"]{executor_class}['\"]"
                if re.search(all_pattern, content):
                    return True, "Executor import and __all__ entry found"
                return False, f"{executor_class} not in __all__ list"
            return True, "Executor import found"
        
        return False, f"Import for {executor_class} not found in __init__.py"
    
    def check_model_inference_service(self, model_type: str) -> Tuple[bool, str]:
        """Check if model_inference_service.py includes model type"""
        file_path = self.project_root / self.required_files["model_inference_service"]
        content = self._read_file(file_path)
        
        if not content:
            return False, f"Could not read {file_path}"
        
        checks_passed = []
        
        # Check file extensions
        if f"ModelType.{model_type.upper()}" in content:
            checks_passed.append("File extensions mapping")
        
        # Check model type mapping
        if f"'{model_type}': ModelType.{model_type.upper()}" in content:
            checks_passed.append("Model type mapping")
        
        if checks_passed:
            return True, f"Found: {', '.join(checks_passed)}"
        
        return False, "Model type not found in model_inference_service.py"
    
    def check_feature_engineering(self, model_name: str) -> Tuple[bool, str]:
        """Check if model is in feature_engineering.py"""
        file_path = self.project_root / self.required_files["feature_engineering"]
        content = self._read_file(file_path)
        
        if not content:
            return False, f"Could not read {file_path}"
        
        # Check if model name is in requirements
        if f'"{model_name}"' in content or f"'{model_name}'" in content:
            return True, f"Model {model_name} found in feature_engineering.py"
        
        return False, f"Model {model_name} not found in feature_engineering.py"
    
    def check_shared_utils(self, model_type: str) -> Tuple[bool, str]:
        """Check if normalize_model_type includes model type"""
        file_path = self.project_root / self.required_files["shared_utils"]
        content = self._read_file(file_path)
        
        if not content:
            return False, f"Could not read {file_path}"
        
        # Check for type mapping
        if f"'{model_type}':" in content and "normalize_model_type" in content:
            return True, f"Model type mapping found in shared_utils.py"
        
        return False, f"Model type mapping not found in shared_utils.py"
    
    def check_rule_engine(self, model_name: str, model_aliases: List[str]) -> Tuple[bool, str]:
        """Check if rule_engine.py includes model name mappings"""
        file_path = self.project_root / self.required_files["rule_engine"]
        content = self._read_file(file_path)
        
        if not content:
            return False, f"Could not read {file_path}"
        
        # Check for model name in mappings
        found_aliases = []
        for alias in model_aliases + [model_name]:
            if f"'{alias}':" in content and model_name in content:
                found_aliases.append(alias)
        
        if found_aliases:
            return True, f"Found {len(found_aliases)} alias mapping(s) in rule_engine.py"
        
        return False, f"Model name mappings not found in rule_engine.py"
    
    def check_model_repository(self, model_name: str) -> Tuple[bool, str]:
        """Check if model_repository.py includes model name"""
        file_path = self.project_root / self.required_files["model_repository"]
        content = self._read_file(file_path)
        
        if not content:
            return False, f"Could not read {file_path}"
        
        # Check for model name in valid_model_names
        if f'"{model_name}"' in content and "valid_model_names" in content:
            return True, f"Model name found in model_repository.py"
        
        return False, f"Model name not found in model_repository.py"
    
    def check_llm_services(self, model_type: str) -> Tuple[bool, str]:
        """Check if LLM services include business term mappings"""
        interpretation_file = self.project_root / self.required_files["interpretation_service"]
        agent_file = self.project_root / self.required_files["forecast_agent"]
        
        interpretation_content = self._read_file(interpretation_file)
        agent_content = self._read_file(agent_file)
        
        checks = []
        
        if interpretation_content and f"'{model_type}':" in interpretation_content:
            checks.append("interpretation_service")
        
        if agent_content and f"'{model_type}':" in agent_content:
            checks.append("forecast_agent")
        
        if checks:
            return True, f"Business terms found in: {', '.join(checks)}"
        
        return False, "Business term mappings not found in LLM services"
    
    def check_rag_knowledge(self, model_type: str, model_name: str) -> Tuple[bool, str]:
        """Check if RAG knowledge base includes model"""
        file_path = self.project_root / self.required_files["rag_setup"]
        content = self._read_file(file_path)
        
        if not content:
            return False, f"Could not read {file_path}"
        
        # Check if model is mentioned in knowledge base
        if model_type.capitalize() in content or model_name in content:
            return True, "Model found in RAG knowledge base"
        
        return False, "Model not found in RAG knowledge base"
    
    def check_syntax_errors(self, file_path: Path) -> Tuple[bool, str]:
        """Check for Python syntax errors"""
        content = self._read_file(file_path)
        if not content:
            return True, "File not found or empty"  # Skip if file doesn't exist
        
        try:
            ast.parse(content)
            return True, "No syntax errors"
        except SyntaxError as e:
            return False, f"Syntax error: {e.msg} at line {e.lineno}"
    
    def detect_new_models_in_staged_files(self) -> List[Dict[str, str]]:
        """Detect new model integrations from staged files"""
        new_models = []
        
        # Check for new executor files
        for staged_file in self.staged_files:
            if 'executors' in staged_file and staged_file.endswith('_executor.py'):
                # Extract model type from filename
                match = re.search(r'/(\w+)_executor\.py$', staged_file)
                if match:
                    model_type = match.group(1)
                    
                    # Try to extract model name and executor class from file
                    executor_file = self.project_root / staged_file
                    content = self._read_file(executor_file)
                    
                    if content:
                        # Extract executor class name
                        class_match = re.search(r'class (\w+Executor)', content)
                        executor_class = class_match.group(1) if class_match else None
                        
                        # Try to extract model name from docstring or content
                        model_name_match = re.search(r'["\']([^"\']+_Forecaster)["\']', content)
                        model_name = model_name_match.group(1) if model_name_match else None
                        
                        if model_type and model_type != 'generic':
                            new_models.append({
                                'model_type': model_type,
                                'executor_class': executor_class or f"{model_type.capitalize()}Executor",
                                'model_name': model_name or f"{model_type.capitalize()}_Forecaster",
                                'executor_file': staged_file
                            })
        
        return new_models
    
    def validate_model_integration(self, model_type: str, model_name: str, 
                                  executor_class: str, model_aliases: List[str] = None) -> Dict[str, any]:
        """Validate complete model integration"""
        model_aliases = model_aliases or [model_type]
        
        checks = {
            "ModelType Enum": self.check_model_type_in_enum(model_type),
            "Executor File": self.check_executor_file_exists(model_type),
            "Executor Registration": self.check_executor_registration(model_type),
            "Package Imports": self.check_package_imports(model_type, executor_class),
            "Model Inference Service": self.check_model_inference_service(model_type),
            "Feature Engineering": self.check_feature_engineering(model_name),
            "Shared Utils": self.check_shared_utils(model_type),
            "Rule Engine": self.check_rule_engine(model_name, model_aliases),
            "Model Repository": self.check_model_repository(model_name),
            "LLM Services": self.check_llm_services(model_type),
            "RAG Knowledge": self.check_rag_knowledge(model_type, model_name),
        }
        
        # Check syntax for new/changed files
        syntax_checks = {}
        if model_type:
            executor_file = self.project_root / "app/services/inference/executors" / f"{model_type.lower()}_executor.py"
            syntax_checks["Executor Syntax"] = self.check_syntax_errors(executor_file)
        
        all_checks = {**checks, **syntax_checks}
        
        passed = sum(1 for result, _ in all_checks.values() if result)
        total = len(all_checks)
        
        return {
            "model_type": model_type,
            "model_name": model_name,
            "passed": passed,
            "total": total,
            "percentage": (passed / total * 100) if total > 0 else 0,
            "checks": all_checks,
            "all_passed": passed == total
        }
    
    def validate_staged_changes(self) -> Tuple[bool, List[Dict]]:
        """Validate model integrations in staged files"""
        new_models = self.detect_new_models_in_staged_files()
        
        if not new_models:
            return True, []
        
        results = []
        all_valid = True
        
        for model_info in new_models:
            result = self.validate_model_integration(
                model_type=model_info['model_type'],
                model_name=model_info['model_name'],
                executor_class=model_info['executor_class']
            )
            results.append(result)
            
            if not result["all_passed"]:
                all_valid = False
        
        return all_valid, results
    
    def print_validation_report(self, results: List[Dict]):
        """Print validation report"""
        print("\n" + "="*70)
        print("MODEL INTEGRATION VALIDATION")
        print("="*70)
        
        for result in results:
            print(f"\n[Model] {result['model_name']} ({result['model_type']})")
            print(f"   Status: {'[PASS]' if result['all_passed'] else '[FAIL]'}")
            print(f"   Checks: {result['passed']}/{result['total']} ({result['percentage']:.1f}%)")
            print(f"\n   Detailed Checks:")
            
            for check_name, (passed, message) in result['checks'].items():
                status = "[OK]" if passed else "[FAIL]"
                print(f"      {status} {check_name}: {message}")
            
            if not result['all_passed']:
                print(f"\n   [WARN] Missing or incomplete:")
                for check_name, (passed, message) in result['checks'].items():
                    if not passed:
                        print(f"      - {check_name}: {message}")
        
        print("\n" + "="*70)
        
        # Summary
        all_passed = all(r['all_passed'] for r in results)
        if all_passed:
            print("[SUCCESS] All model integrations are complete!")
        else:
            print("[ERROR] Some model integrations are incomplete.")
            print("   Please complete all required file updates before committing.")
            print("   See MODEL_INTEGRATION_GUIDE.md for details.")
        
        print("="*70 + "\n")


def main():
    """Main validation function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Validate model integration completeness"
    )
    parser.add_argument(
        '--model-type',
        type=str,
        help='Specific model type to validate'
    )
    parser.add_argument(
        '--model-name',
        type=str,
        help='Specific model name to validate'
    )
    parser.add_argument(
        '--executor-class',
        type=str,
        help='Executor class name'
    )
    parser.add_argument(
        '--check-staged',
        action='store_true',
        help='Validate staged changes automatically'
    )
    parser.add_argument(
        '--strict',
        action='store_true',
        help='Exit with error code if validation fails'
    )
    
    args = parser.parse_args()
    
    validator = ModelIntegrationValidator()
    
    if args.check_staged:
        # Validate staged changes
        all_valid, results = validator.validate_staged_changes()
        if results:
            validator.print_validation_report(results)
            if not all_valid and args.strict:
                sys.exit(1)
        else:
            print("INFO: No new model integrations detected in staged files.")
            return 0
    
    elif args.model_type:
        # Validate specific model
        model_name = args.model_name or f"{args.model_type.capitalize()}_Forecaster"
        executor_class = args.executor_class or f"{args.model_type.capitalize()}Executor"
        
        result = validator.validate_model_integration(
            model_type=args.model_type,
            model_name=model_name,
            executor_class=executor_class
        )
        validator.print_validation_report([result])
        
        if not result["all_passed"] and args.strict:
            sys.exit(1)
    else:
        parser.print_help()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
