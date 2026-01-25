"""
Tests for Predictive Analytics Module.
"""
import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock
from src.analytics.predictive import TestHistoryAnalyzer, get_analyzer
from src.models import TestExecution

@pytest.mark.asyncio
async def test_analyze_stability_mock_data():
    """Test stability analysis with mock data."""
    store = MagicMock()
    analyzer = TestHistoryAnalyzer(store)
    
    # The current implementation uses _get_mock_history internally
    # so we don't need to mock the store's return value yet
    
    result = await analyzer.analyze_stability("test-123", days=30)
    
    assert result["test_id"] == "test-123"
    assert result["total_runs"] == 5
    assert result["pass_rate"] == 0.8  # 4/5 passed
    # Flaky score is 0.5 (2 flips / 4 transitions), so it is flaky
    assert result["is_flaky"] is True
    assert result["prediction"]["outcome"] == "pass"

@pytest.mark.asyncio
async def test_predict_duration():
    """Test duration prediction."""
    store = MagicMock()
    analyzer = TestHistoryAnalyzer(store)
    
    duration = await analyzer.predict_duration("test-123")
    
    assert duration > 0
    assert isinstance(duration, float)

def test_flakiness_calculation():
    """Test flakiness score calculation."""
    store = MagicMock()
    analyzer = TestHistoryAnalyzer(store)
    
    # Stable history
    history_stable = [
        MagicMock(status="passed"),
        MagicMock(status="passed"),
        MagicMock(status="passed")
    ]
    assert analyzer._calculate_flakiness(history_stable) == 0.0
    
    # Flaky history (flip-flop)
    history_flaky = [
        MagicMock(status="passed"),
        MagicMock(status="failed"),
        MagicMock(status="passed"),
        MagicMock(status="failed")
    ]
    # 3 flips / 3 transitions = 1.0
    assert analyzer._calculate_flakiness(history_flaky) == 1.0
