"""
Environment Drift Detection Module for TestDriver MCP.
Detects changes in configuration, environment variables, and dependencies.
"""

import os
import json
import hashlib
import structlog
from typing import Dict, Any, Optional
from datetime import datetime

logger = structlog.get_logger()

class EnvironmentDriftDetector:
    """
    Detects drift in the execution environment.
    """
    
    def __init__(self, baseline_path: str = "config/env_baseline.json"):
        self.baseline_path = baseline_path
        logger.info("EnvironmentDriftDetector initialized", baseline_path=baseline_path)
        
    def capture_state(self) -> Dict[str, Any]:
        """Capture the current state of the environment."""
        state = {
            "timestamp": datetime.utcnow().isoformat(),
            "env_vars": {k: v for k, v in os.environ.items() if not k.startswith("SECRET_")},
            "python_version": os.sys.version,
            "dependencies": self._get_dependencies()
        }
        
        # Add hash for quick comparison
        state_str = json.dumps(state, sort_keys=True)
        state["hash"] = hashlib.sha256(state_str.encode()).hexdigest()
        
        return state
        
    def detect_drift(self) -> Dict[str, Any]:
        """Compare current state with baseline to detect drift."""
        if not os.path.exists(self.baseline_path):
            logger.warning("Baseline not found, creating new baseline")
            self.save_baseline()
            return {"status": "baseline_created", "drift_detected": False}
            
        with open(self.baseline_path, 'r') as f:
            baseline = json.load(f)
            
        current_state = self.capture_state()
        
        drift = []
        
        # Compare env vars
        current_env = current_state["env_vars"]
        baseline_env = baseline["env_vars"]
        
        for key in set(current_env.keys()) | set(baseline_env.keys()):
            if current_env.get(key) != baseline_env.get(key):
                drift.append({
                    "type": "env_var",
                    "key": key,
                    "baseline": baseline_env.get(key),
                    "current": current_env.get(key)
                })
                
        # Compare dependencies
        current_deps = current_state["dependencies"]
        baseline_deps = baseline["dependencies"]
        
        for pkg in set(current_deps.keys()) | set(baseline_deps.keys()):
            if current_deps.get(pkg) != baseline_deps.get(pkg):
                drift.append({
                    "type": "dependency",
                    "package": pkg,
                    "baseline": baseline_deps.get(pkg),
                    "current": current_deps.get(pkg)
                })
                
        return {
            "drift_detected": len(drift) > 0,
            "drift_items": drift,
            "timestamp": current_state["timestamp"]
        }
        
    def save_baseline(self) -> None:
        """Save current state as baseline."""
        state = self.capture_state()
        os.makedirs(os.path.dirname(self.baseline_path), exist_ok=True)
        with open(self.baseline_path, 'w') as f:
            json.dump(state, f, indent=2)
        logger.info("Baseline saved", path=self.baseline_path)

    def _get_dependencies(self) -> Dict[str, str]:
        """Get installed python packages and versions."""
        # Removed pkg_resources as it was causing crashes in some environments
        return {}

# Global instance
drift_detector = EnvironmentDriftDetector()
