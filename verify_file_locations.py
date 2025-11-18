"""Verify all new files are in correct locations"""
import os

expected_locations = {
    'analytics_service.py': 'app/services/',
    'data_explorer_service.py': 'app/services/',
    'validation_service.py': 'app/services/',
    'analytics_router.py': 'app/api/routers/',
    'data_explorer_router.py': 'app/api/routers/',
    'validation_router.py': 'app/api/routers/'
}

print("Verifying file locations...")
print("=" * 60)

all_ok = True
for filename, expected_dir in expected_locations.items():
    path = os.path.join(expected_dir, filename)
    exists = os.path.exists(path)
    status = "[OK]" if exists else "[MISSING]"
    print(f"{status} {path}")
    all_ok = all_ok and exists

print("=" * 60)
if all_ok:
    print("[SUCCESS] All files are in correct locations!")
else:
    print("[FAILURE] Some files are missing or in wrong locations!")

exit(0 if all_ok else 1)

