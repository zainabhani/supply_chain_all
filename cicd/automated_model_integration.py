# scripts/automated_model_integration.py
"""
Automated Model Integration System
Automatically updates all 11+ files when a new model is added

Usage:
    python scripts/automated_model_integration.py \
        --model-config models/new_model/model_config.yaml

The model_config.yaml should contain:
    model_name: "Your_Model_Forecaster"
    model_type: "your_model"
    file_extensions: [".pkl", ".your_format"]
    business_terms:
      technical: "your_model"
      business: "intelligent forecasting system"
    aliases: ["yourmodel", "your-model"]
    ... (more config)
"""

import os
import re
import sys
import yaml
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import argparse

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for new model integration"""
    model_name: str
    model_type: str
    model_type_enum: str  # For ModelType enum (uppercase)
    file_extensions: List[str]
    business_terms: Dict[str, str]
    aliases: List[str]
    required_columns: List[str]
    target_column: str
    frequency: str
    feature_engineering: str
    preprocessing: str
    column_mapping: Dict[str, Any]
    use_cases: List[str]
    strengths: List[str]
    requirements: List[str]
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'ModelConfig':
        """Load configuration from YAML file"""
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return cls(
            model_name=config['model_name'],
            model_type=config['model_type'],
            model_type_enum=config['model_type'].upper().replace('-', '_'),
            file_extensions=config.get('file_extensions', ['.pkl']),
            business_terms=config.get('business_terms', {}),
            aliases=config.get('aliases', []),
            required_columns=config.get('required_columns', []),
            target_column=config.get('target_column', 'target'),
            frequency=config.get('frequency', 'daily'),
            feature_engineering=config.get('feature_engineering', 'basic'),
            preprocessing=config.get('preprocessing', 'none'),
            column_mapping=config.get('column_mapping', {}),
            use_cases=config.get('use_cases', []),
            strengths=config.get('strengths', []),
            requirements=config.get('requirements', [])
        )


class ModelIntegrationAutomator:
    """Automates all file updates for new model integration"""
    
    def __init__(self, config: ModelConfig, project_root: Path):
        self.config = config
        self.project_root = project_root
        self.files_updated = []
        self.backup_dir = project_root / '.model_integration_backups'
        self.backup_dir.mkdir(exist_ok=True)
    
    def run(self, dry_run: bool = False):
        """Execute all integration steps"""
        logger.info("="*80)
        logger.info(f"🚀 Starting Automated Model Integration: {self.config.model_name}")
        logger.info("="*80)
        
        if dry_run:
            logger.info("🔍 DRY RUN MODE - No files will be modified")
        
        steps = [
            ("Phase 1: Core Executor Updates", [
                self.update_base_executor,
                self.verify_executor_file,
                self.update_init_file
            ]),
            ("Phase 2: Service Integration", [
                self.update_model_inference_service,
                self.update_feature_engineering
            ]),
            ("Phase 3: System-Wide Integration", [
                self.update_shared_utils,
                self.update_rule_engine,
                self.update_model_repository
            ]),
            ("Phase 4: LLM Integration", [
                self.update_interpretation_service,
                self.update_forecast_agent,
                self.update_rag_setup
            ])
        ]
        
        for phase_name, phase_steps in steps:
            logger.info(f"\n{'='*80}")
            logger.info(f"📋 {phase_name}")
            logger.info(f"{'='*80}")
            
            for step_func in phase_steps:
                try:
                    step_func(dry_run=dry_run)
                except Exception as e:
                    logger.error(f"❌ Failed: {step_func.__name__}: {e}")
                    if not dry_run:
                        logger.error("Rolling back changes...")
                        self.rollback()
                    raise
        
        logger.info("\n" + "="*80)
        logger.info("✅ INTEGRATION COMPLETE")
        logger.info("="*80)
        logger.info(f"Files updated: {len(self.files_updated)}")
        for file in self.files_updated:
            logger.info(f"  ✓ {file}")
        
        if not dry_run:
            logger.info(f"\n💾 Backups saved to: {self.backup_dir}")
            logger.info("\n🔧 Next steps:")
            logger.info("  1. Review the changes: git diff")
            logger.info("  2. Run tests: pytest tests/test_model_integration.py")
            logger.info("  3. Commit changes: git add . && git commit -m 'Add [model_name] integration'")
    
    # ========================================================================
    # PHASE 1: CORE EXECUTOR UPDATES
    # ========================================================================
    
    def update_base_executor(self, dry_run: bool = False):
        """Update base_model_executor.py - Add ModelType enum"""
        file_path = self.project_root / 'app/services/inference/base_model_executor.py'
        logger.info(f"📝 Updating {file_path.name}...")
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self._backup_file(file_path)
        content = file_path.read_text()
        
        # Find ModelType enum
        enum_pattern = r'(class ModelType\(Enum\):.*?)(CUSTOM = "custom")'
        
        new_enum_entry = f'    {self.config.model_type_enum} = "{self.config.model_type}"\n    '
        
        # Check if already exists
        if self.config.model_type_enum in content:
            logger.info(f"  ⏭️  {self.config.model_type_enum} already exists in ModelType enum")
            return
        
        # Insert before CUSTOM
        updated_content = re.sub(
            enum_pattern,
            r'\1' + new_enum_entry + r'\2',
            content,
            flags=re.DOTALL
        )
        
        if updated_content == content:
            logger.warning(f"  ⚠️  Could not find insertion point in {file_path.name}")
            return
        
        if not dry_run:
            file_path.write_text(updated_content)
            self.files_updated.append(str(file_path.relative_to(self.project_root)))
        
        logger.info(f"  ✅ Added {self.config.model_type_enum} to ModelType enum")
    
    def verify_executor_file(self, dry_run: bool = False):
        """Verify executor file exists"""
        executor_file = (self.project_root / 
                        f'app/services/inference/executors/{self.config.model_type}_executor.py')
        
        logger.info(f"🔍 Verifying executor file: {executor_file.name}...")
        
        if not executor_file.exists():
            logger.warning(f"  ⚠️  Executor file not found: {executor_file}")
            logger.warning(f"  📄 AI engineers should create this file with the executor implementation")
            logger.warning(f"  📖 See Model Integration Guide for template")
        else:
            logger.info(f"  ✅ Executor file exists: {executor_file.name}")
    
    def update_init_file(self, dry_run: bool = False):
        """Update __init__.py - Add executor import"""
        file_path = self.project_root / 'app/services/inference/__init__.py'
        logger.info(f"📝 Updating {file_path.name}...")
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self._backup_file(file_path)
        content = file_path.read_text()
        
        # Create import statement
        class_name = ''.join(word.capitalize() for word in self.config.model_type.split('_')) + 'Executor'
        import_statement = f"from app.services.inference.executors.{self.config.model_type}_executor import {class_name}\n"
        
        # Check if already imported
        if class_name in content:
            logger.info(f"  ⏭️  {class_name} already imported")
            return
        
        # Add import after other executor imports
        import_section_end = content.find("from app.services.inference.executors.generic_executor")
        if import_section_end == -1:
            logger.warning("  ⚠️  Could not find import section")
            return
        
        # Insert before generic_executor
        updated_content = content[:import_section_end] + import_statement + content[import_section_end:]
        
        # Add to __all__ list
        all_pattern = r"(__all__ = \[)(.*?)(\])"
        match = re.search(all_pattern, updated_content, re.DOTALL)
        
        if match:
            all_list = match.group(2)
            if class_name not in all_list:
                # Add before last item
                updated_all = all_list.rstrip().rstrip(',') + f",\n    '{class_name}'"
                updated_content = re.sub(
                    all_pattern,
                    r'\1' + updated_all + r'\3',
                    updated_content,
                    flags=re.DOTALL
                )
        
        if not dry_run:
            file_path.write_text(updated_content)
            self.files_updated.append(str(file_path.relative_to(self.project_root)))
        
        logger.info(f"  ✅ Added {class_name} import and __all__ entry")
    
    # ========================================================================
    # PHASE 2: SERVICE INTEGRATION
    # ========================================================================
    
    def update_model_inference_service(self, dry_run: bool = False):
        """Update model_inference_service.py"""
        file_path = self.project_root / 'app/services/inference/model_inference_service.py'
        logger.info(f"📝 Updating {file_path.name}...")
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self._backup_file(file_path)
        content = file_path.read_text()
        
        # 1. Add file extensions
        extensions_pattern = r"(extensions = \{.*?)(ModelType\.CUSTOM:)"
        extensions_entry = f"            ModelType.{self.config.model_type_enum}: {self.config.file_extensions},\n            "
        
        if self.config.model_type_enum not in content:
            content = re.sub(
                extensions_pattern,
                r'\1' + extensions_entry + r'\2',
                content,
                flags=re.DOTALL
            )
            logger.info(f"  ✅ Added file extensions: {self.config.file_extensions}")
        else:
            logger.info(f"  ⏭️  File extensions already configured")
        
        # 2. Add model type mapping
        model_type_map_pattern = r"(model_type_map = \{.*?)('custom': ModelType\.CUSTOM)"
        
        map_entries = []
        for alias in [self.config.model_type] + self.config.aliases:
            map_entries.append(f"            '{alias}': ModelType.{self.config.model_type_enum},")
        
        mapping_text = '\n'.join(map_entries) + '\n            '
        
        if f"'{self.config.model_type}'" not in content:
            content = re.sub(
                model_type_map_pattern,
                r'\1' + mapping_text + r'\2',
                content,
                flags=re.DOTALL
            )
            logger.info(f"  ✅ Added model type mappings: {[self.config.model_type] + self.config.aliases}")
        else:
            logger.info(f"  ⏭️  Model type mappings already configured")
        
        if not dry_run:
            file_path.write_text(content)
            self.files_updated.append(str(file_path.relative_to(self.project_root)))
    
    def update_feature_engineering(self, dry_run: bool = False):
        """Update feature_engineering.py"""
        file_path = self.project_root / 'app/services/transformation/feature_engineering.py'
        logger.info(f"📝 Updating {file_path.name}...")
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self._backup_file(file_path)
        content = file_path.read_text()
        
        # Check if model already exists
        if self.config.model_name in content:
            logger.info(f"  ⏭️  {self.config.model_name} already in feature engineering")
            return
        
        # Create model requirements entry
        requirements_entry = f'''
        "{self.config.model_name}": {{
            "type": "{self.config.model_type}",
            "required_columns": {self.config.required_columns},
            "target_column": "{self.config.target_column}",
            "feature_engineering": "{self.config.feature_engineering}",
            "preprocessing": "{self.config.preprocessing}",
            "frequency": "{self.config.frequency}",
            "column_mapping": {json.dumps(self.config.column_mapping, indent=16)}
        }},'''
        
        # Find insertion point (before closing brace of _load_model_requirements)
        pattern = r'(def _load_model_requirements.*?return \{.*?})([\n\s]+\})'
        
        updated_content = re.sub(
            pattern,
            r'\1,' + requirements_entry + r'\2',
            content,
            flags=re.DOTALL,
            count=1
        )
        
        if updated_content == content:
            logger.warning(f"  ⚠️  Could not add model requirements automatically")
            logger.warning(f"  📝 Manual update required in _load_model_requirements()")
        else:
            if not dry_run:
                file_path.write_text(updated_content)
                self.files_updated.append(str(file_path.relative_to(self.project_root)))
            logger.info(f"  ✅ Added model requirements for {self.config.model_name}")
    
    # ========================================================================
    # PHASE 3: SYSTEM-WIDE INTEGRATION
    # ========================================================================
    
    def update_shared_utils(self, dry_run: bool = False):
        """Update shared_utils.py"""
        file_path = self.project_root / 'app/services/shared_utils.py'
        logger.info(f"📝 Updating {file_path.name}...")
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self._backup_file(file_path)
        content = file_path.read_text()
        
        # Check if already exists
        if f"'{self.config.model_type}'" in content and 'type_mapping' in content:
            logger.info(f"  ⏭️  {self.config.model_type} already in shared_utils")
            return
        
        # Add type mappings
        mappings = []
        for alias in self.config.aliases + [self.config.model_type]:
            mappings.append(f"        '{alias}': '{self.config.model_type}',")
        
        mapping_text = '\n'.join(mappings) + '\n'
        
        # Find type_mapping dict in normalize_model_type function
        pattern = r"(type_mapping = \{.*?)(        # Fallback)"
        
        updated_content = re.sub(
            pattern,
            r'\1' + mapping_text + '\n        ' + r'\2',
            content,
            flags=re.DOTALL
        )
        
        if updated_content == content:
            logger.warning(f"  ⚠️  Could not update shared_utils automatically")
        else:
            if not dry_run:
                file_path.write_text(updated_content)
                self.files_updated.append(str(file_path.relative_to(self.project_root)))
            logger.info(f"  ✅ Added type mappings: {self.config.aliases}")
    
    def update_rule_engine(self, dry_run: bool = False):
        """Update rule_engine.py"""
        file_path = self.project_root / 'app/knowledge_base/rule_layer/rule_engine.py'
        logger.info(f"📝 Updating {file_path.name}...")
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self._backup_file(file_path)
        content = file_path.read_text()
        
        # Check if already exists
        if self.config.model_name in content and 'model_name_mapping' in content:
            logger.info(f"  ⏭️  {self.config.model_name} already in rule_engine")
            return
        
        # Add model name mappings
        mappings = []
        for alias in self.config.aliases:
            alias_formatted = alias.replace('_', '').replace('-', '')
            mappings.append(f"        '{alias_formatted}': '{self.config.model_name}',")
        
        mapping_text = '\n'.join(mappings) + '\n'
        
        # Find model_name_mapping dict in _resolve_model_name
        pattern = r"(model_name_mapping = \{.*?)(        # Assume exact database name)"
        
        updated_content = re.sub(
            pattern,
            r'\1' + mapping_text + '\n        ' + r'\2',
            content,
            flags=re.DOTALL
        )
        
        if updated_content == content:
            logger.warning(f"  ⚠️  Could not update rule_engine automatically")
        else:
            if not dry_run:
                file_path.write_text(updated_content)
                self.files_updated.append(str(file_path.relative_to(self.project_root)))
            logger.info(f"  ✅ Added model name mappings")
    
    def update_model_repository(self, dry_run: bool = False):
        """Update model_repository.py"""
        file_path = self.project_root / 'app/repositories/model_repository.py'
        logger.info(f"📝 Updating {file_path.name}...")
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self._backup_file(file_path)
        content = file_path.read_text()
        
        # Check if already exists
        if self.config.model_name in content and 'valid_model_names' in content:
            logger.info(f"  ⏭️  {self.config.model_name} already in model_repository")
            return
        
        # Add to valid_model_names list
        pattern = r'(valid_model_names = \[.*?)(\])'
        new_entry = f'            "{self.config.model_name}",\n        '
        
        updated_content = re.sub(
            pattern,
            r'\1' + new_entry + r'\2',
            content,
            flags=re.DOTALL
        )
        
        if updated_content == content:
            logger.warning(f"  ⚠️  Could not update model_repository automatically")
        else:
            if not dry_run:
                file_path.write_text(updated_content)
                self.files_updated.append(str(file_path.relative_to(self.project_root)))
            logger.info(f"  ✅ Added {self.config.model_name} to valid_model_names")
    
    # ========================================================================
    # PHASE 4: LLM INTEGRATION
    # ========================================================================
    
    def update_interpretation_service(self, dry_run: bool = False):
        """Update interpretation_service.py"""
        file_path = self.project_root / 'app/services/llm/interpretation_service.py'
        logger.info(f"📝 Updating {file_path.name}...")
        
        if not file_path.exists():
            logger.warning(f"  ⚠️  File not found: {file_path}")
            return
        
        self._backup_file(file_path)
        content = file_path.read_text()
        
        # Add business term mappings
        mappings = []
        for tech_term, business_term in self.config.business_terms.items():
            mappings.append(f"        '{tech_term}': '{business_term}',")
        
        mapping_text = '\n'.join(mappings) + '\n'
        
        pattern = r"(term_mapping = \{.*?)(        # .*technical terms)"
        
        updated_content = re.sub(
            pattern,
            r'\1' + mapping_text + '\n        ' + r'\2',
            content,
            flags=re.DOTALL
        )
        
        if updated_content == content:
            logger.warning(f"  ⚠️  Could not update interpretation_service automatically")
        else:
            if not dry_run:
                file_path.write_text(updated_content)
                self.files_updated.append(str(file_path.relative_to(self.project_root)))
            logger.info(f"  ✅ Added business term mappings")
    
    def update_forecast_agent(self, dry_run: bool = False):
        """Update simplified_forecast_agent.py"""
        file_path = self.project_root / 'app/services/llm/simplified_forecast_agent.py'
        logger.info(f"📝 Updating {file_path.name}...")
        
        if not file_path.exists():
            logger.warning(f"  ⚠️  File not found: {file_path}")
            return
        
        # Same logic as interpretation_service
        self._backup_file(file_path)
        content = file_path.read_text()
        
        mappings = []
        for tech_term, business_term in self.config.business_terms.items():
            mappings.append(f"        '{tech_term}': '{business_term}',")
        
        mapping_text = '\n'.join(mappings) + '\n'
        pattern = r"(term_mapping = \{.*?)(        # .*technical terms)"
        
        updated_content = re.sub(
            pattern,
            r'\1' + mapping_text + '\n        ' + r'\2',
            content,
            flags=re.DOTALL
        )
        
        if updated_content == content:
            logger.warning(f"  ⚠️  Could not update forecast_agent automatically")
        else:
            if not dry_run:
                file_path.write_text(updated_content)
                self.files_updated.append(str(file_path.relative_to(self.project_root)))
            logger.info(f"  ✅ Added business term mappings")
    
    def update_rag_setup(self, dry_run: bool = False):
        """Update rag_setup.py"""
        file_path = self.project_root / 'app/services/llm/rag_setup.py'
        logger.info(f"📝 Updating {file_path.name}...")
        
        if not file_path.exists():
            logger.warning(f"  ⚠️  File not found: {file_path}")
            return
        
        self._backup_file(file_path)
        content = file_path.read_text()
        
        # Create RAG knowledge entry
        knowledge_entry = f"""
{self.config.model_name}: Best for {', '.join(self.config.use_cases)}
- Requires: {', '.join(self.config.requirements)}
- Strengths: {', '.join(self.config.strengths)}
- Use when: {self.config.frequency} data with {', '.join(self.config.required_columns)} columns
"""
        
        # Find Model Selection Guidelines section
        pattern = r'(Model Selection Guidelines.*?content: """)(.*?)(Prophet:)'
        
        updated_content = re.sub(
            pattern,
            r'\1\2' + knowledge_entry + '\n' + r'\3',
            content,
            flags=re.DOTALL
        )
        
        if updated_content == content:
            logger.warning(f"  ⚠️  Could not update rag_setup automatically")
            logger.warning(f"  📝 Manual update required in load_forecasting_knowledge()")
        else:
            if not dry_run:
                file_path.write_text(updated_content)
                self.files_updated.append(str(file_path.relative_to(self.project_root)))
            logger.info(f"  ✅ Added RAG knowledge base entry")
    
    # ========================================================================
    # UTILITY METHODS
    # ========================================================================
    
    def _backup_file(self, file_path: Path):
        """Create backup of file before modification"""
        if not file_path.exists():
            return
        
        backup_path = self.backup_dir / f"{file_path.name}.backup"
        backup_path.write_text(file_path.read_text())
    
    def rollback(self):
        """Rollback all changes"""
        logger.warning("🔄 Rolling back all changes...")
        
        for file_rel_path in self.files_updated:
            file_path = self.project_root / file_rel_path
            backup_path = self.backup_dir / f"{file_path.name}.backup"
            
            if backup_path.exists():
                file_path.write_text(backup_path.read_text())
                logger.info(f"  ↩️  Restored: {file_rel_path}")
        
        logger.info("✅ Rollback complete")


def main():
    parser = argparse.ArgumentParser(
        description='Automate model integration into supply chain forecasting system'
    )
    parser.add_argument(
        '--model-config',
        required=True,
        help='Path to model configuration YAML file'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Preview changes without modifying files'
    )
    parser.add_argument(
        '--project-root',
        default='.',
        help='Project root directory (default: current directory)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        config = ModelConfig.from_yaml(args.model_config)
    except Exception as e:
        logger.error(f"❌ Failed to load configuration: {e}")
        sys.exit(1)
    
    # Run automation
    project_root = Path(args.project_root).resolve()
    automator = ModelIntegrationAutomator(config, project_root)
    
    try:
        automator.run(dry_run=args.dry_run)
    except Exception as e:
        logger.error(f"❌ Integration failed: {e}")
        sys.exit(1)
    
    logger.info("\n✅ SUCCESS! Model integration automated.")
    
    if args.dry_run:
        logger.info("\n🔍 This was a dry run. Re-run without --dry-run to apply changes.")


if __name__ == '__main__':
    main()