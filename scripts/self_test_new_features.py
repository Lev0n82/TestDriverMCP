import asyncio
import os
import json
from src.test_data_manager import data_manager
from src.security_scanner import scanner
from src.cross_layer_validator import validator
from src.performance_tester import perf_tester
from src.drift_detector import drift_detector
from src.replay_engine import replay_engine

async def test_all():
    print("--- Testing TestDataManager ---")
    data_manager.generate_order()
    print("TestDataManager OK")
    
    print("\n--- Testing SecurityScanner ---")
    scanner.scan_headers("https://google.com")
    print("SecurityScanner OK")
    
    print("\n--- Testing CrossLayerValidator ---")
    # This is the first async call
    await validator.validate_consistency("user-123", ["ui", "api"])
    print("CrossLayerValidator OK")
    
    print("\n--- Testing PerformanceTester ---")
    perf_tester._generate_locustfile("https://google.com")
    print("PerformanceTester OK")
    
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
    asyncio.run(test_all())
