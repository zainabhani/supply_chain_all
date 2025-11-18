#!/usr/bin/env python3
"""
Test script for new API endpoints
Tests: analytics, data_explorer, and validation routers
"""
import requests
import json
import sys

BASE_URL = "http://localhost:8000"
AUTH_TOKEN = "forecasting-api-token-v1"

headers = {
    "Authorization": f"Bearer {AUTH_TOKEN}",
    "Content-Type": "application/json"
}

def test_endpoint(name, method, url, data=None, expected_status=None):
    """Test an endpoint and return results"""
    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"Method: {method}")
    print(f"URL: {url}")
    if data:
        print(f"Data: {json.dumps(data, indent=2)}")
    print(f"{'='*60}")
    
    try:
        if method == "GET":
            response = requests.get(url, headers=headers, timeout=5)
        elif method == "POST":
            response = requests.post(url, headers=headers, json=data, timeout=5)
        else:
            print(f"❌ Unsupported method: {method}")
            return False
        
        print(f"Status Code: {response.status_code}")
        
        try:
            response_json = response.json()
            print(f"Response: {json.dumps(response_json, indent=2)}")
        except:
            print(f"Response (text): {response.text[:500]}")
        
        if expected_status:
            if response.status_code == expected_status:
                print(f"[PASS] Expected status {expected_status}")
                return True
            else:
                print(f"[FAIL] Expected status {expected_status}, got {response.status_code}")
                return False
        else:
            # Accept 200-299 as success, 400-499 as client error (expected for missing session)
            if 200 <= response.status_code < 300:
                print(f"[PASS] Success (2xx)")
                return True
            elif 400 <= response.status_code < 500:
                print(f"[INFO] Client error (4xx) - Expected for missing session")
                return True  # This is expected for non-existent sessions
            else:
                print(f"[FAIL] Server error (5xx)")
                return False
                
    except requests.exceptions.ConnectionError:
        print(f"[ERROR] Connection Error: Server not running on {BASE_URL}")
        print(f"   Please start the server with: uvicorn app.api.main:app --host 0.0.0.0 --port 8000")
        return False
    except requests.exceptions.Timeout:
        print(f"[ERROR] Timeout: Server took too long to respond")
        return False
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {str(e)}")
        return False

def main():
    """Run all endpoint tests"""
    print("Testing New API Endpoints")
    print("="*60)
    
    results = []
    
    # Test 1: Health check
    results.append((
        "Health Check",
        test_endpoint(
            "Health Check",
            "GET",
            f"{BASE_URL}/health",
            expected_status=200
        )
    ))
    
    # Test 2: Data Explorer - Overview
    results.append((
        "Data Explorer - Overview",
        test_endpoint(
            "Data Explorer - Overview",
            "GET",
            f"{BASE_URL}/api/v1/data/overview/test_session",
            expected_status=404  # Expected: session doesn't exist
        )
    ))
    
    # Test 3: Validation - Status
    results.append((
        "Validation - Status",
        test_endpoint(
            "Validation - Status",
            "GET",
            f"{BASE_URL}/api/v1/validation/status/test_session",
            expected_status=404  # Expected: session doesn't exist
        )
    ))
    
    # Test 4: Analytics - Basic Stats
    results.append((
        "Analytics - Basic Stats",
        test_endpoint(
            "Analytics - Basic Stats",
            "POST",
            f"{BASE_URL}/api/v1/analytics/basic_stats",
            data={"session_id": "test"},
            expected_status=404  # Expected: session doesn't exist
        )
    ))
    
    # Summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print(f"{'='*60}")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"{status} - {name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("[SUCCESS] All tests passed!")
        return 0
    else:
        print("[FAILURE] Some tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())

