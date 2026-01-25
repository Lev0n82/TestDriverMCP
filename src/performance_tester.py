"""
Performance Testing Module for TestDriver MCP.
Integrates with Locust for load testing.
"""

import structlog
import asyncio
import subprocess
from typing import Dict, Any, Optional

logger = structlog.get_logger()

class PerformanceTester:
    """
    Manages performance tests using Locust.
    """
    
    def __init__(self):
        logger.info("PerformanceTester initialized")
        
    async def run_load_test(self, url: str, users: int = 10, duration: str = "30s") -> Dict[str, Any]:
        """
        Run a basic load test against the target URL.
        """
        logger.info("Starting load test", url=url, users=users, duration=duration)
        
        locustfile_path = self._generate_locustfile(url)
        
        try:
            # Run locust in headless mode
            cmd = [
                "locust",
                "-f", locustfile_path,
                "--headless",
                "-u", str(users),
                "-r", "5", # Spawn rate
                "--run-time", duration,
                "--host", url,
                "--json"
            ]
            
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout, stderr = await process.communicate()
            
            if process.returncode != 0:
                logger.error("Locust execution failed", error=stderr.decode())
                return {"status": "failed", "error": stderr.decode()}
            
            # Parse JSON output (Locust outputs stats to stdout in headless mode with --json)
            import json
            results = json.loads(stdout.decode())
            
            return {
                "url": url,
                "users": users,
                "duration": duration,
                "status": "passed",
                "metrics": results
            }
        except Exception as e:
            logger.error("Load test failed", error=str(e))
            return {
                "status": "failed",
                "error": str(e)
            }
        finally:
            # Cleanup locustfile
            import os
            if os.path.exists(locustfile_path):
                os.remove(locustfile_path)

    def _generate_locustfile(self, url: str) -> str:
        """Generate a temporary locustfile."""
        import tempfile
        content = f"""
from locust import HttpUser, task, between

class WebsiteUser(HttpUser):
    wait_time = between(1, 5)
    
    @task
    def index_page(self):
        self.client.get("/")
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(content)
            return f.name

# Global instance
perf_tester = PerformanceTester()
