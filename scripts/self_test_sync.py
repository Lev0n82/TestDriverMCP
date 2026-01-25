import os
import json
from src.test_data_manager import data_manager
from src.security_scanner import scanner
from src.drift_detector import drift_detector
from src.replay_engine import replay_engine

def test_sync():
    print("--- Testing TestDataManager ---")
    data_manager.generate_order()
    print("TestDataManager OK")
    
    print("\n--- Testing SecurityScanner ---")
    scanner.scan_headers("https://google.com")
    print("SecurityScanner OK")
    
    print("\n--- Testing DriftDetector ---")
    drift_detector.capture_state()
    print("DriftDetector OK")
    
    print("\n--- Testing ReplayEngine ---")
    session_id = "test-session"
    steps = [{"step_id": "1", "step_type": "navigate", "input_data": "https://google.com"}]
    results = [{"step_id": "1", "success": True}]
    replay_engine.record_session(session_id, steps, results)
    print("ReplayEngine OK")

if __name__ == "__main__":
    test_sync()
