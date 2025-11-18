#!/bin/bash
#
# Setup script for pre-commit hook
# This script installs the model integration validation pre-commit hook
#

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
HOOK_DIR="$PROJECT_ROOT/.git/hooks"
HOOK_FILE="$HOOK_DIR/pre-commit"

echo "🔧 Setting up pre-commit hook for model integration validation..."

# Check if .git directory exists
if [ ! -d "$PROJECT_ROOT/.git" ]; then
    echo "❌ Error: .git directory not found. Are you in a Git repository?"
    exit 1
fi

# Create hooks directory if it doesn't exist
mkdir -p "$HOOK_DIR"

# Check if pre-commit hook already exists
if [ -f "$HOOK_FILE" ]; then
    echo "⚠️  Warning: pre-commit hook already exists."
    echo "   Backup saved to: $HOOK_FILE.backup"
    cp "$HOOK_FILE" "$HOOK_FILE.backup"
fi

# Copy the hook (already exists, but ensure it's up to date)
if [ -f "$PROJECT_ROOT/.git/hooks/pre-commit" ]; then
    echo "✅ Pre-commit hook already exists and is up to date"
else
    echo "📋 Creating pre-commit hook..."
    cp "$PROJECT_ROOT/.git/hooks/pre-commit" "$HOOK_FILE" 2>/dev/null || true
fi

# Make hook executable
chmod +x "$HOOK_FILE"

# Verify hook is executable
if [ -x "$HOOK_FILE" ]; then
    echo "✅ Pre-commit hook installed and executable"
else
    echo "⚠️  Warning: Could not make hook executable. Please run: chmod +x $HOOK_FILE"
fi

# Test the validation script
echo ""
echo "🧪 Testing validation script..."
if python3 "$PROJECT_ROOT/scripts/validate_model_integration.py" --help >/dev/null 2>&1; then
    echo "✅ Validation script is working"
else
    echo "⚠️  Warning: Could not run validation script. Please check Python installation."
fi

echo ""
echo "✅ Pre-commit hook setup complete!"
echo ""
echo "The hook will now run automatically before each commit to validate model integrations."
echo ""
echo "To test the hook:"
echo "  1. Stage some model-related files"
echo "  2. Try to commit: git commit -m 'test'"
echo ""
echo "To disable the hook temporarily:"
echo "  git commit --no-verify"

