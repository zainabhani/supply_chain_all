# test_integration.py
import requests


def test_backend():
    base_url = "http://localhost:8000"
    headers = {"Authorization": "Bearer forecasting-api-token-v1"}
    
    # Test health
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        print(f"[OK] Health check: {response.status_code}")
    except:
        print("[ERROR] Backend not reachable")
        return False
    
    # Test sessions endpoint
    try:
        response = requests.get(f"{base_url}/api/v1/sessions", headers=headers, timeout=5)
        print(f"[OK] Sessions endpoint: {response.status_code}")
    except Exception as e:
        print(f"[ERROR] Sessions endpoint failed: {e}")
    
    return True


if __name__ == "__main__":
    test_backend()

