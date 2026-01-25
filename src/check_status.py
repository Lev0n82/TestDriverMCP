#!/usr/bin/env python3
"""
Quick Test Status Checker - Monitor running tests without blocking
"""

import json
import os
import sys
from datetime import datetime

def check_test_status():
    """Check status of running MCP tests."""
    status_file = "test_status.json"
    
    print("🔍 Checking Test Status...")
    print("=" * 40)
    
    try:
        if os.path.exists(status_file):
            with open(status_file, 'r') as f:
                status = json.load(f)
            
            if status.get('active', False):
                print("🟢 TEST CURRENTLY RUNNING")
                print(f"   📋 Process ID: {status.get('process_id', 'N/A')}")
                print(f"   🎯 Test Type: {status.get('test_type', 'N/A')}")
                print(f"   📄 Script: {status.get('script', 'N/A')}")
                print(f"   ⏱️  Started: {status.get('started_at', 'N/A')}")
                print(f"   🔗 URL: {status.get('url', 'N/A')}")
                print(f"   📊 Status: {status.get('status', 'unknown')}")
                
                # Calculate runtime if possible
                if status.get('started_at'):
                    try:
                        start_time = datetime.fromisoformat(status['started_at'])
                        runtime = (datetime.now() - start_time).total_seconds()
                        print(f"   ⏲️  Runtime: {runtime:.0f} seconds")
                    except:
                        pass
                
            else:
                print("🔴 NO TESTS CURRENTLY RUNNING")
                if status.get('completed_at'):
                    print(f"   📅 Last completed: {status.get('completed_at', 'N/A')}")
                    print(f"   📊 Final status: {status.get('status', 'unknown')}")
                    if status.get('exit_code') is not None:
                        print(f"   🚪 Exit code: {status.get('exit_code')}")
                
        else:
            print("🔴 NO TESTS RUNNING")
            print("   📄 No status file found")
            
    except Exception as e:
        print(f"❌ Error checking status: {str(e)}")
    
    print("=" * 40)

if __name__ == "__main__":
    check_test_status()