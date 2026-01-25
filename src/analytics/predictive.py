"""
Predictive Analytics Module for TestDriver MCP.
Forecasts test failures and identifies flaky tests based on historical data.
"""

import structlog
import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta

from models import TestExecution, ElementStability
from storage.persistent_store import PersistentMemoryStore

logger = structlog.get_logger()

class TestHistoryAnalyzer:
    """
    Analyzes test execution history to predict future stability and performance.
    """
    
    def __init__(self, store: PersistentMemoryStore):
        self.store = store
        logger.info("TestHistoryAnalyzer initialized")
        
    async def analyze_stability(self, test_id: str, days: int = 30) -> Dict[str, Any]:
        """
        Analyze stability of a test over a given period.
        
        Args:
            test_id: Test ID to analyze
            days: Number of days of history to look back
            
        Returns:
            Dictionary containing stability metrics and predictions
        """
        logger.info("Analyzing test stability", test_id=test_id, days=days)
        
        # Fetch history (mocking the fetch for now as we need to implement get_executions in store)
        # In a real implementation, we would add get_executions to PersistentMemoryStore
        # history = await self.store.get_executions(test_id, days)
        
        # Placeholder for history retrieval - assuming we get a list of TestExecution objects
        # For now, we'll simulate some history if none exists
        history = await self._get_mock_history(test_id, days)
        
        if not history:
            return {
                "test_id": test_id,
                "status": "insufficient_data",
                "stability_score": 0.0,
                "prediction": "unknown"
            }
            
        # Calculate metrics
        total_runs = len(history)
        passed_runs = sum(1 for run in history if run.status == "passed")
        pass_rate = passed_runs / total_runs if total_runs > 0 else 0.0
        
        # Detect flakiness (status flipping)
        flaky_score = self._calculate_flakiness(history)
        
        # Calculate duration stats
        durations = [run.execution_time_ms for run in history if run.execution_time_ms]
        avg_duration = np.mean(durations) if durations else 0
        std_duration = np.std(durations) if durations else 0
        
        # Predict next run outcome
        prediction = self._predict_next_outcome(history)
        
        return {
            "test_id": test_id,
            "analysis_period_days": days,
            "total_runs": total_runs,
            "pass_rate": pass_rate,
            "flaky_score": flaky_score,
            "is_flaky": flaky_score > 0.1,
            "avg_duration_ms": avg_duration,
            "std_duration_ms": std_duration,
            "stability_score": 1.0 - flaky_score,
            "trend": self._calculate_trend(history),
            "prediction": prediction,
            "recommendations": self._generate_recommendations(pass_rate, flaky_score, std_duration)
        }

    async def predict_duration(self, test_id: str) -> float:
        """Predict expected duration for the next run."""
        # history = await self.store.get_executions(test_id, limit=10)
        history = await self._get_mock_history(test_id, 10)
        
        if not history:
            return 0.0
            
        durations = [run.execution_time_ms for run in history if run.execution_time_ms]
        if not durations:
            return 0.0
            
        # Simple moving average for now
        return float(np.mean(durations))

    def _calculate_flakiness(self, history: List[Any]) -> float:
        """
        Calculate flakiness score based on status flips.
        Score 0.0 means stable, 1.0 means constantly flipping.
        """
        if len(history) < 2:
            return 0.0
            
        flips = 0
        for i in range(1, len(history)):
            if history[i].status != history[i-1].status:
                flips += 1
                
        return flips / (len(history) - 1)

    def _calculate_trend(self, history: List[Any]) -> str:
        """Determine if stability is improving, degrading, or stable."""
        if len(history) < 5:
            return "insufficient_data"
            
        # Split into halves
        mid = len(history) // 2
        first_half = history[:mid]
        second_half = history[mid:]
        
        pass_rate1 = sum(1 for r in first_half if r.status == "passed") / len(first_half)
        pass_rate2 = sum(1 for r in second_half if r.status == "passed") / len(second_half)
        
        if pass_rate2 > pass_rate1 + 0.1:
            return "improving"
        elif pass_rate2 < pass_rate1 - 0.1:
            return "degrading"
        else:
            return "stable"

    def _predict_next_outcome(self, history: List[Any]) -> Dict[str, Any]:
        """Predict the likely outcome of the next run."""
        if not history:
            return {"outcome": "unknown", "confidence": 0.0}
            
        recent_runs = history[-5:]
        pass_count = sum(1 for r in recent_runs if r.status == "passed")
        prob_pass = pass_count / len(recent_runs)
        
        return {
            "outcome": "pass" if prob_pass >= 0.5 else "fail",
            "confidence": max(prob_pass, 1 - prob_pass)
        }

    def _generate_recommendations(self, pass_rate: float, flaky_score: float, std_duration: float) -> List[str]:
        """Generate actionable recommendations."""
        recs = []
        
        if pass_rate < 0.9:
            recs.append("Investigate high failure rate. Check for environment issues or regression.")
            
        if flaky_score > 0.1:
            recs.append("Test exhibits flakiness. Review wait strategies and locator stability.")
            
        if std_duration > 5000: # 5 seconds variance
            recs.append("High variance in execution time. Check for performance bottlenecks or network instability.")
            
        if not recs:
            recs.append("Test is stable. No actions required.")
            
        return recs

    async def _get_mock_history(self, test_id: str, days: int) -> List[Any]:
        """Generate mock history for development/testing."""
        # Simple mock object to mimic TestExecution
        class MockExecution:
            def __init__(self, status, duration):
                self.status = status
                self.execution_time_ms = duration
                
        # Return a mix of pass/fail to simulate realistic data
        return [
            MockExecution("passed", 12000),
            MockExecution("passed", 11500),
            MockExecution("failed", 12500),
            MockExecution("passed", 11800),
            MockExecution("passed", 12100)
        ]

# Global instance factory (requires store)
def get_analyzer(store: PersistentMemoryStore) -> TestHistoryAnalyzer:
    return TestHistoryAnalyzer(store)
