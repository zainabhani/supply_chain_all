#!/usr/bin/env python3
"""
Setup script for pre-commit hook (Windows-compatible)
Installs the model integration validation pre-commit hook
"""

import os
import sys
import shutil
from pathlib import Path
import subprocess


def main():
    """Setup pre-commit hook"""
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    hook_dir = project_root / ".git" / "hooks"
    hook_file = hook_dir / "pre-commit"
    
    print("Setting up pre-commit hook for model integration validation...")
    
    # Check if .git directory exists
    if not (project_root / ".git").exists():
        print("[ERROR] .git directory not found. Are you in a Git repository?")
        return 1
    
    # Create hooks directory if it doesn't exist
    hook_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if pre-commit hook already exists
    if hook_file.exists():
        print("[WARN] Pre-commit hook already exists.")
        backup_file = hook_file.with_suffix('.backup')
        if not backup_file.exists():
            shutil.copy2(hook_file, backup_file)
            print(f"   Backup saved to: {backup_file}")
    
    # The hook file should already be created, but verify it exists
    if hook_file.exists():
        print("[OK] Pre-commit hook found")
        
        # On Unix systems, make executable
        if sys.platform != 'win32':
            try:
                os.chmod(hook_file, 0o755)
                print("[OK] Pre-commit hook is executable")
            except Exception as e:
                print(f"[WARN] Could not make hook executable: {e}")
    else:
        print("[ERROR] Pre-commit hook file not found")
        return 1
    
    # Test the validation script
    print("\nTesting validation script...")
    validation_script = project_root / "scripts" / "validate_model_integration.py"
    
    try:
        result = subprocess.run(
            [sys.executable, str(validation_script), "--help"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            print("[OK] Validation script is working")
        else:
            print("[WARN] Validation script returned non-zero exit code")
    except Exception as e:
        print(f"[WARN] Could not run validation script: {e}")
    
    print("\n[SUCCESS] Pre-commit hook setup complete!")
    print("\nThe hook will now run automatically before each commit to validate model integrations.")
    print("\nTo test the hook:")
    print("  1. Stage some model-related files")
    print("  2. Try to commit: git commit -m 'test'")
    print("\nTo disable the hook temporarily:")
    print("  git commit --no-verify")
    print("\nFor more information, see MODEL_INTEGRATION_GUIDE.md")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

