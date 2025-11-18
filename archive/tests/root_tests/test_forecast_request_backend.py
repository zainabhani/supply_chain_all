"""Test ForecastRequest model validation and backward compatibility"""
from app.api.main import ForecastRequest

# Test 1: Backward compatibility - horizon only
print("Test 1: Backward compatibility (horizon only)")
r1 = ForecastRequest(session_id='test', horizon=30)
print(f"  horizon={r1.horizon}, horizon_periods={r1.horizon_periods}, frequency={r1.frequency}")
assert r1.horizon == 30
assert r1.horizon_periods == 30
assert r1.frequency == 'D'
print("  PASSED\n")

# Test 2: New format - horizon_periods + frequency
print("Test 2: New format (horizon_periods + frequency)")
r2 = ForecastRequest(session_id='test', horizon_periods=20, frequency='W')
print(f"  horizon={r2.horizon}, horizon_periods={r2.horizon_periods}, frequency={r2.frequency}")
assert r2.horizon == 20
assert r2.horizon_periods == 20
assert r2.frequency == 'W'
print("  PASSED\n")

# Test 3: Both provided - horizon_periods takes priority in endpoint
print("Test 3: Both provided")
r3 = ForecastRequest(session_id='test', horizon=30, horizon_periods=20, frequency='W', model_preference='fastest')
print(f"  horizon={r3.horizon}, horizon_periods={r3.horizon_periods}, frequency={r3.frequency}, model_preference={r3.model_preference}")
assert r3.horizon == 30
assert r3.horizon_periods == 20
assert r3.frequency == 'W'
assert r3.model_preference == 'fastest'
print("  PASSED\n")

# Test 4: Validation - invalid frequency
print("Test 4: Validation - invalid frequency")
try:
    r4 = ForecastRequest(session_id='test', frequency='X')
    print("  FAILED - Should have raised ValueError")
    assert False
except ValueError as e:
    print(f"  PASSED - Validation works: {str(e)}\n")

# Test 5: Validation - invalid model_preference
print("Test 5: Validation - invalid model_preference")
try:
    r5 = ForecastRequest(session_id='test', model_preference='invalid')
    print("  FAILED - Should have raised ValueError")
    assert False
except ValueError as e:
    print(f"  PASSED - Validation works: {str(e)}\n")

# Test 6: All fields with valid values
print("Test 6: All fields with valid values")
r6 = ForecastRequest(
    session_id='test',
    horizon_periods=6,
    frequency='M',
    model_preference='robust',
    business_context={'custom': 'value'}
)
print(f"  horizon={r6.horizon}, horizon_periods={r6.horizon_periods}, frequency={r6.frequency}, model_preference={r6.model_preference}")
assert r6.horizon == 6
assert r6.horizon_periods == 6
assert r6.frequency == 'M'
assert r6.model_preference == 'robust'
assert r6.business_context == {'custom': 'value'}
print("  PASSED\n")

print("All tests passed!")

