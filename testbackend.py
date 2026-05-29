# test_backend.py
import json
import urllib.request
import os
from core.logger import log

def hit_endpoint(url: str, payload: dict = None) -> dict:
    req = urllib.request.Request(url)
    req.add_header('Content-Type', 'application/json')
    data = json.dumps(payload).encode('utf-8') if payload else None
    
    try:
        with urllib.request.urlopen(req, data=data) as response:
            return json.loads(response.read().decode('utf-8'))
    except Exception as e:
        log.error(f"HTTP Request failed to connect to endpoint {url}: {e}")
        return {}

def run_integration_test():
    # Verify there's an image crop to pass
    crop_dir = "storage/crops"
    crops = [f for f in os.listdir(crop_dir) if f.endswith(".jpg")]
    if not crops:
        log.error("No valid local crop target files available. Run Phase 3 first.")
        return
    
    target_crop_path = os.path.abspath(os.path.join(crop_dir, crops[0]))
    
    # 1. Test Health Connection
    log.info("Verifying API gateway status connection...")
    health = hit_endpoint("http://127.0.0.1:8000/health")
    log.info(f"Health Response: {health}")

    # 2. Test Live High-Speed Ingestion Hook
    log.info("Simulating high-speed Edge Ingestion POST stream update...")
    mock_payload = {
        "label": "cell phone",
        "confidence": 0.884,
        "bbox": [50, 120, 200, 450],
        "crop_path": target_crop_path
    }
    ingest_res = hit_endpoint("http://127.0.0.1:8000/api/v1/ingest", mock_payload)
    log.info(f"Ingest Response (Should be HTTP 202): {ingest_res}")

    # 3. Test Live Vector Semantic Lookup Engine
    log.info("Simulating Analytical dashboard search request...")
    search_payload = {
        "text_query": "mobile device hardware communication",
        "limit": 2
    }
    search_res = hit_endpoint("http://127.0.0.1:8000/api/v1/search", search_payload)
    log.info(f"Search Results: {json.dumps(search_res, indent=2)}")

if __name__ == "__main__":
    run_integration_test()