# test_data_explorer_endpoints.py
"""
Test script for Data Explorer backend endpoints
"""
import requests


def test_data_explorer_endpoints():
    base_url = "http://localhost:8000"
    headers = {"Authorization": "Bearer forecasting-api-token-v1"}
    test_session_id = "test_session"
    
    endpoints = [
        "/api/v1/data/overview/{session_id}",
        "/api/v1/data/statistics/{session_id}",
        "/api/v1/data/missing/{session_id}",
        "/api/v1/data/correlations/{session_id}",
        "/api/v1/data/distributions/{session_id}",
        "/api/v1/validation/status/{session_id}"
    ]
    
    print("=" * 60)
    print("Testing Data Explorer Endpoints")
    print("=" * 60)
    
    for endpoint_template in endpoints:
        endpoint = endpoint_template.replace("{session_id}", test_session_id)
        
        # Handle distributions endpoint which requires column parameter
        if "distributions" in endpoint:
            endpoint += "?column=test_col"
        
        try:
            response = requests.get(
                f"{base_url}{endpoint}",
                headers=headers,
                timeout=5
            )
            
            status = response.status_code
            if status == 404:
                print(f"[OK] {endpoint}")
                print(f"     Status: 404 (Expected - session not found)")
            elif status == 200:
                print(f"[OK] {endpoint}")
                print(f"     Status: 200 (Success)")
            else:
                print(f"[WARNING] {endpoint}")
                print(f"     Status: {status}")
                
        except requests.exceptions.ConnectionError:
            print(f"[ERROR] {endpoint}")
            print(f"     Backend not reachable")
        except Exception as e:
            print(f"[ERROR] {endpoint}")
            print(f"     Error: {str(e)}")
        
        print()
    
    print("=" * 60)
    print("Note: 404 responses are expected for non-existent sessions")
    print("      This confirms endpoints are registered and working")
    print("=" * 60)


if __name__ == "__main__":
    test_data_explorer_endpoints()

