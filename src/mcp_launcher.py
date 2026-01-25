#!/usr/bin/env python3
"""
Non-blocking Test Launcher - Starts MCP-driven tests without blocking communication
"""

import asyncio
import subprocess
import sys
import os
import json
import time
import threading
from datetime import datetime
from typing import Dict, Any
import psutil

class MCPTestLauncher:
    """Launches and monitors MCP-driven tests without blocking."""
    
    def __init__(self):
        self.active_processes = {}
        self.status_file = "test_status.json"
        self.log_file = "live_test.log"
        
    def launch_test_async(self, test_type: str = "auto_execute", url: str = None) -> Dict[str, Any]:
        """Launch test in background process via MCP."""
        
        # Default URL if not provided
        if not url:
            url = "https://stage.opensims.tcu.gov.on.ca"
        
        print(f"🚀 Launching {test_type} test via MCP...")
        print(f"🔗 Target URL: {url}")
        
        try:
            # Determine which test script to run
            if test_type == "auto_execute":
                script_name = "auto_execute_test.py"
            elif test_type == "live_logging":
                script_name = "live_test_runner.py"
            else:
                script_name = "auto_execute_test.py"
            
            script_path = os.path.join(os.path.dirname(__file__), script_name)
            
            if not os.path.exists(script_path):
                return {
                    "success": False,
                    "error": f"Test script not found: {script_name}",
                    "launched_at": datetime.now().isoformat()
                }
            
            # Launch as background process
            cmd = [sys.executable, script_path]
            
            # Use subprocess.Popen for non-blocking execution
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=os.path.dirname(__file__),
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
            )
            
            # Store process info
            process_id = process.pid
            self.active_processes[process_id] = {
                "process": process,
                "test_type": test_type,
                "script": script_name,
                "started_at": datetime.now().isoformat(),
                "url": url
            }
            
            # Create status file
            self.update_status({
                "active": True,
                "process_id": process_id,
                "test_type": test_type,
                "script": script_name,
                "started_at": datetime.now().isoformat(),
                "url": url,
                "status": "launching"
            })
            
            print(f"✅ Test launched successfully!")
            print(f"📋 Process ID: {process_id}")
            print(f"📄 Script: {script_name}")
            print(f"💬 You can continue chatting while test runs...")
            
            # Start monitoring thread
            monitor_thread = threading.Thread(
                target=self._monitor_process, 
                args=(process_id,), 
                daemon=True
            )
            monitor_thread.start()
            
            return {
                "success": True,
                "process_id": process_id,
                "test_type": test_type,
                "script": script_name,
                "launched_at": datetime.now().isoformat(),
                "message": "Test running in background - you can continue chatting!"
            }
            
        except Exception as e:
            error_msg = f"Failed to launch test: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                "success": False,
                "error": error_msg,
                "launched_at": datetime.now().isoformat()
            }
    
    def _monitor_process(self, process_id: int):
        """Monitor process in background thread."""
        if process_id not in self.active_processes:
            return
        
        process_info = self.active_processes[process_id]
        process = process_info["process"]
        
        try:
            # Wait for process to complete
            stdout, stderr = process.communicate()
            
            # Process completed
            exit_code = process.returncode
            completed_at = datetime.now().isoformat()
            
            # Update status
            final_status = {
                "active": False,
                "process_id": process_id,
                "test_type": process_info["test_type"],
                "script": process_info["script"],
                "started_at": process_info["started_at"],
                "completed_at": completed_at,
                "exit_code": exit_code,
                "status": "completed" if exit_code == 0 else "failed",
                "stdout": stdout[-2000:] if stdout else "",  # Last 2000 chars
                "stderr": stderr[-1000:] if stderr else ""   # Last 1000 chars
            }
            
            self.update_status(final_status)
            
            # Clean up
            if process_id in self.active_processes:
                del self.active_processes[process_id]
            
            print(f"\n📋 Test Process {process_id} completed with exit code: {exit_code}")
            
        except Exception as e:
            print(f"❌ Monitor error for process {process_id}: {str(e)}")
            self.update_status({
                "active": False,
                "process_id": process_id,
                "status": "monitor_error",
                "error": str(e),
                "completed_at": datetime.now().isoformat()
            })
    
    def update_status(self, status_data: Dict[str, Any]):
        """Update status file for external monitoring."""
        try:
            with open(self.status_file, 'w') as f:
                json.dump(status_data, f, indent=2)
        except Exception as e:
            print(f"⚠️ Status update error: {str(e)}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get current test status."""
        try:
            if os.path.exists(self.status_file):
                with open(self.status_file, 'r') as f:
                    return json.load(f)
            else:
                return {"active": False, "message": "No tests running"}
        except Exception as e:
            return {"active": False, "error": f"Status read error: {str(e)}"}
    
    def stop_test(self, process_id: int = None) -> Dict[str, Any]:
        """Stop running test process."""
        try:
            if process_id and process_id in self.active_processes:
                # Stop specific process
                process = self.active_processes[process_id]["process"]
                process.terminate()
                
                # Wait briefly for graceful shutdown
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                
                del self.active_processes[process_id]
                
                self.update_status({
                    "active": False,
                    "process_id": process_id,
                    "status": "stopped",
                    "stopped_at": datetime.now().isoformat()
                })
                
                return {
                    "success": True,
                    "message": f"Test process {process_id} stopped",
                    "stopped_at": datetime.now().isoformat()
                }
            
            elif self.active_processes:
                # Stop all processes
                stopped_count = 0
                for pid, info in list(self.active_processes.items()):
                    try:
                        info["process"].terminate()
                        stopped_count += 1
                    except:
                        pass
                
                self.active_processes.clear()
                self.update_status({
                    "active": False,
                    "status": "all_stopped",
                    "stopped_at": datetime.now().isoformat()
                })
                
                return {
                    "success": True,
                    "message": f"Stopped {stopped_count} test processes",
                    "stopped_at": datetime.now().isoformat()
                }
            
            else:
                return {
                    "success": False,
                    "message": "No active test processes to stop"
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": f"Stop failed: {str(e)}"
            }
    
    def list_active_processes(self) -> Dict[str, Any]:
        """List all active test processes."""
        active_list = []
        
        for pid, info in self.active_processes.items():
            # Check if process is still running
            try:
                process = psutil.Process(pid)
                if process.is_running():
                    active_list.append({
                        "process_id": pid,
                        "test_type": info["test_type"],
                        "script": info["script"],
                        "started_at": info["started_at"],
                        "runtime": f"{(datetime.now() - datetime.fromisoformat(info['started_at'])).total_seconds():.0f}s"
                    })
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                # Process no longer exists, will be cleaned up
                pass
        
        return {
            "active_count": len(active_list),
            "processes": active_list
        }


# Quick launcher functions for easy access
def quick_launch_auto_test(url: str = None) -> Dict[str, Any]:
    """Quick launcher for auto-execute test."""
    launcher = MCPTestLauncher()
    return launcher.launch_test_async("auto_execute", url)

def quick_launch_live_logging(url: str = None) -> Dict[str, Any]:
    """Quick launcher for live logging test."""
    launcher = MCPTestLauncher()
    return launcher.launch_test_async("live_logging", url)

def quick_status() -> Dict[str, Any]:
    """Quick status check."""
    launcher = MCPTestLauncher()
    return launcher.get_status()

def quick_stop(process_id: int = None) -> Dict[str, Any]:
    """Quick stop all or specific process."""
    launcher = MCPTestLauncher()
    return launcher.stop_test(process_id)


if __name__ == "__main__":
    """Command-line interface for quick testing."""
    
    print("🚀 MCP Test Launcher - Non-blocking Execution")
    print("=" * 50)
    
    launcher = MCPTestLauncher()
    
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == "launch":
            test_type = sys.argv[2] if len(sys.argv) > 2 else "auto_execute"
            url = sys.argv[3] if len(sys.argv) > 3 else None
            result = launcher.launch_test_async(test_type, url)
            print(json.dumps(result, indent=2))
            
        elif command == "status":
            status = launcher.get_status()
            print(json.dumps(status, indent=2))
            
        elif command == "stop":
            pid = int(sys.argv[2]) if len(sys.argv) > 2 else None
            result = launcher.stop_test(pid)
            print(json.dumps(result, indent=2))
            
        elif command == "list":
            processes = launcher.list_active_processes()
            print(json.dumps(processes, indent=2))
            
        else:
            print("Available commands: launch, status, stop, list")
    
    else:
        # Interactive demo
        print("🎯 Launching auto-execute test as demonstration...")
        result = launcher.launch_test_async("auto_execute")
        print(json.dumps(result, indent=2))
        
        print("\n💡 Test is now running in background!")
        print("💬 You can continue using the system normally.")
        print("📋 Use 'python mcp_launcher.py status' to check progress.")