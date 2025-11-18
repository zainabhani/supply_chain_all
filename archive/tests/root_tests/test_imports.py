"""Test imports for new routers"""
import sys
sys.path.insert(0, '.')

print("Testing router imports...")
try:
    from app.api.routers.analytics_router import router as ar
    print("[OK] analytics_router imported")
except Exception as e:
    print(f"[FAIL] analytics_router failed: {e}")
    sys.exit(1)

try:
    from app.api.routers.data_explorer_router import router as der
    print("[OK] data_explorer_router imported")
except Exception as e:
    print(f"[FAIL] data_explorer_router failed: {e}")
    sys.exit(1)

try:
    from app.api.routers.validation_router import router as vr
    print("[OK] validation_router imported")
except Exception as e:
    print(f"[FAIL] validation_router failed: {e}")
    sys.exit(1)

print("\nTesting router registration...")
try:
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(ar)
    app.include_router(der)
    app.include_router(vr)
    print("[OK] All routers registered successfully")
except Exception as e:
    print(f"[FAIL] Router registration failed: {e}")
    sys.exit(1)

print("\nTesting dependencies...")
try:
    from app.api.dependencies import get_session_manager
    print("[OK] dependencies.py imported")
except Exception as e:
    print(f"[FAIL] dependencies.py failed: {e}")
    sys.exit(1)

print("\nAll imports successful!")

