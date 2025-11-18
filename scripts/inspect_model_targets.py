"""
Utility script to inspect all model metadata and check what each model was trained to predict.

This script:
1. Scans all model metadata files
2. Extracts target variable information
3. Shows what each model was actually trained to predict
4. Identifies inconsistencies or missing target information

Usage:
    python scripts/inspect_model_targets.py
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
from collections import defaultdict

# Color codes for terminal output
GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
BLUE = '\033[94m'
RESET = '\033[0m'


def load_metadata_file(metadata_path: Path) -> Optional[Dict[str, Any]]:
    """Load a metadata JSON file"""
    try:
        with open(metadata_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"{RED}[-] Error loading {metadata_path}: {e}{RESET}")
        return None


def load_schema_file(schema_path: Path) -> Optional[Dict[str, Any]]:
    """Load a schema JSON file"""
    try:
        with open(schema_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        return None


def extract_target_variable(metadata: Dict[str, Any], schema: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Extract target variable information from model metadata
    
    Returns:
        Dict with target information and source
    """
    result = {
        'target': None,
        'source': None,
        'confidence': 'low',
        'details': {}
    }
    
    # ✅ METHOD 1: Check use_case_profile.target_variable (highest priority - explicit training objective)
    use_case = metadata.get('use_case_profile', {})
    target = use_case.get('target_variable', '')
    
    if target:
        result['target'] = target
        result['source'] = 'use_case_profile.target_variable'
        result['confidence'] = 'high'
        result['details'] = {
            'forecasting_type': use_case.get('forecasting_type', ''),
            'forecast_frequency': use_case.get('forecast_frequency', ''),
            'granularity': use_case.get('granularity', ''),
            'horizon': use_case.get('horizon', '')
        }
        return result
    
    # ✅ METHOD 2: Check schema target_variable
    if schema:
        schema_target = schema.get('target_variable', {})
        if isinstance(schema_target, dict):
            target_name = schema_target.get('name', '')
        elif isinstance(schema_target, str):
            target_name = schema_target
        else:
            target_name = ''
        
        if target_name:
            result['target'] = target_name
            result['source'] = 'schema.target_variable'
            result['confidence'] = 'high'
            if isinstance(schema_target, dict):
                result['details'] = {
                    'type': schema_target.get('type', ''),
                    'transformation': schema_target.get('transformation', 'none'),
                    'purpose': schema_target.get('purpose', '')
                }
            return result
    
    # ✅ METHOD 3: Check technical_specifications input_requirements
    tech_specs = metadata.get('technical_specifications', {})
    input_req = tech_specs.get('input_requirements', {})
    required_cols = input_req.get('required_columns', [])
    
    # Look for target-like columns
    target_keywords = ['totalrevenue', 'total_revenue', 'revenue', 'sales', 'numberofpieces', 
                      'number_of_pieces', 'pieces', 'quantity', 'y', 'target', 'demand']
    
    for col in required_cols:
        if col.lower() in target_keywords:
            result['target'] = col
            result['source'] = 'technical_specifications.input_requirements.required_columns'
            result['confidence'] = 'medium'
            return result
    
    # ✅ METHOD 4: Infer from forecasting_type
    forecasting_type = use_case.get('forecasting_type', '').lower()
    
    if 'revenue' in forecasting_type:
        result['target'] = 'TotalRevenue'
        result['source'] = 'inferred from forecasting_type (revenue)'
        result['confidence'] = 'medium'
    elif 'sales' in forecasting_type:
        result['target'] = 'sales'
        result['source'] = 'inferred from forecasting_type (sales)'
        result['confidence'] = 'medium'
    elif 'pieces' in forecasting_type or 'quantity' in forecasting_type:
        result['target'] = 'NumberOfPieces'
        result['source'] = 'inferred from forecasting_type (pieces/quantity)'
        result['confidence'] = 'medium'
    elif 'order' in forecasting_type:
        result['target'] = 'y'  # Prophet convention
        result['source'] = 'inferred from forecasting_type (order volume)'
        result['confidence'] = 'medium'
    else:
        result['target'] = None
        result['source'] = 'not found'
        result['confidence'] = 'low'
    
    return result


def inspect_model(model_dir: Path) -> Optional[Dict[str, Any]]:
    """Inspect a single model directory"""
    model_name = model_dir.name
    
    # Find metadata files (also check subdirectories for lightgbm)
    metadata_files = list(model_dir.glob('**/*rag_metadata*.json'))
    schema_files = list(model_dir.glob('**/*schema*.json'))
    
    if not metadata_files:
        return None
    
    # Load metadata
    metadata = load_metadata_file(metadata_files[0])
    if not metadata:
        return None
    
    # Load schema if available
    schema = None
    if schema_files:
        schema = load_schema_file(schema_files[0])
    
    # Extract target variable
    target_info = extract_target_variable(metadata, schema)
    
    # Extract model identity
    model_identity = metadata.get('model_identity', {})
    model_type = model_identity.get('model_type', model_identity.get('type', 'unknown'))
    model_id = model_identity.get('model_id', model_identity.get('id', model_name))
    
    # Extract use case profile
    use_case = metadata.get('use_case_profile', {})
    forecasting_type = use_case.get('forecasting_type', 'unknown')
    frequency = use_case.get('forecast_frequency', model_identity.get('forecasting_frequency', 'unknown'))
    
    # Extract performance
    perf_profile = metadata.get('performance_profile', {})
    accuracy = perf_profile.get('accuracy_metrics', {})
    
    return {
        'model_name': model_name,
        'model_id': model_id,
        'model_type': model_type,
        'target_info': target_info,
        'forecasting_type': forecasting_type,
        'frequency': frequency,
        'metadata_file': str(metadata_files[0]),
        'schema_file': str(schema_files[0]) if schema_files else None,
        'r2_score': accuracy.get('r2_score', 'N/A'),
        'metadata': metadata
    }


def main():
    """Main inspection function"""
    print(f"{BLUE}{'='*80}{RESET}")
    print(f"{BLUE}Model Target Variable Inspector{RESET}")
    print(f"{BLUE}{'='*80}{RESET}\n")
    
    # Find models directory
    models_dir = Path('models/forecasting')
    if not models_dir.exists():
        print(f"{RED}[-] Models directory not found: {models_dir}{RESET}")
        return
    
    print(f"{GREEN}[*] Scanning models directory: {models_dir}{RESET}\n")
    
    # Find all model directories
    model_dirs = [d for d in models_dir.iterdir() if d.is_dir()]
    
    if not model_dirs:
        print(f"{YELLOW}[!] No model directories found{RESET}")
        return
    
    results = []
    
    # Inspect each model
    for model_dir in sorted(model_dirs):
        print(f"{BLUE}[*] Inspecting: {model_dir.name}{RESET}")
        result = inspect_model(model_dir)
        if result:
            results.append(result)
            print(f"   [+] Found metadata")
        else:
            print(f"   {YELLOW}[!] No metadata found{RESET}")
    
    print(f"\n{GREEN}{'='*80}{RESET}")
    print(f"{GREEN}SUMMARY: Model Target Variables{RESET}")
    print(f"{GREEN}{'='*80}{RESET}\n")
    
    # Group by target variable
    by_target = defaultdict(list)
    by_confidence = defaultdict(list)
    
    for result in results:
        target = result['target_info']['target'] or 'UNKNOWN'
        by_target[target].append(result)
        by_confidence[result['target_info']['confidence']].append(result)
    
    # Print summary table
    print(f"{BLUE}[*] Target Variable Distribution:{RESET}\n")
    print(f"{'Target Variable':<30} {'Models':<10} {'Confidence'}")
    print(f"{'-'*80}")
    
    for target, models in sorted(by_target.items()):
        confidences = [m['target_info']['confidence'] for m in models]
        high_conf = confidences.count('high')
        med_conf = confidences.count('medium')
        low_conf = confidences.count('low')
        
        conf_str = f"H:{high_conf} M:{med_conf} L:{low_conf}"
        print(f"{target:<30} {len(models):<10} {conf_str}")
    
    print(f"\n{BLUE}[*] Detailed Model Information:{RESET}\n")
    
    # Print detailed information for each model
    for result in sorted(results, key=lambda x: (x['target_info']['confidence'] == 'high', x['target_info']['target'] or '')):
        target_info = result['target_info']
        target = target_info['target'] or f"{RED}UNKNOWN{RESET}"
        confidence = target_info['confidence']
        source = target_info['source']
        
        # Color code confidence
        if confidence == 'high':
            conf_color = GREEN
        elif confidence == 'medium':
            conf_color = YELLOW
        else:
            conf_color = RED
        
        print(f"{BLUE}Model: {result['model_name']}{RESET}")
        print(f"   Type: {result['model_type']}")
        print(f"   Target Variable: {conf_color}{target}{RESET}")
        print(f"   Source: {source}")
        print(f"   Confidence: {conf_color}{confidence.upper()}{RESET}")
        print(f"   Forecasting Type: {result['forecasting_type']}")
        print(f"   Frequency: {result['frequency']}")
        
        if target_info['details']:
            print(f"   Details:")
            for key, value in target_info['details'].items():
                print(f"      {key}: {value}")
        
        if result['r2_score'] != 'N/A':
            print(f"   Performance (R²): {result['r2_score']}")
        
        print(f"   Metadata: {result['metadata_file']}")
        if result['schema_file']:
            print(f"   Schema: {result['schema_file']}")
        
        print()
    
    # Summary statistics
    print(f"{GREEN}{'='*80}{RESET}")
    print(f"{GREEN}STATISTICS{RESET}")
    print(f"{GREEN}{'='*80}{RESET}\n")
    
    total = len(results)
    high_conf = len(by_confidence.get('high', []))
    med_conf = len(by_confidence.get('medium', []))
    low_conf = len(by_confidence.get('low', []))
    
    print(f"Total Models: {total}")
    print(f"{GREEN}High Confidence Target: {high_conf} ({high_conf/total*100:.1f}%){RESET}")
    print(f"{YELLOW}Medium Confidence Target: {med_conf} ({med_conf/total*100:.1f}%){RESET}")
    print(f"{RED}Low Confidence Target: {low_conf} ({low_conf/total*100:.1f}%){RESET}")
    
    # Recommendations
    print(f"\n{YELLOW}[!] RECOMMENDATIONS:{RESET}\n")
    
    if low_conf > 0:
        print(f"{YELLOW}1. Add explicit target_variable to use_case_profile for {low_conf} model(s){RESET}")
        for result in by_confidence.get('low', []):
            print(f"   - {result['model_name']}")
    
    if med_conf > 0:
        print(f"{YELLOW}2. Improve target variable detection for {med_conf} model(s) by adding explicit target_variable{RESET}")
    
    unique_targets = len(by_target)
    print(f"{BLUE}3. Found {unique_targets} unique target variables across {total} models{RESET}")
    
    print(f"\n{GREEN}[+] Inspection complete!{RESET}\n")


if __name__ == '__main__':
    main()

