"""
Tests for Chaos Engine Module.
"""
import pytest
import asyncio
from src.chaos.engine import ChaosEngine

@pytest.mark.asyncio
async def test_inject_network_latency():
    """Test network latency injection."""
    engine = ChaosEngine()
    
    # Force injection
    result = await engine.inject_network_latency(delay_seconds=0.1, probability=1.0)
    
    assert result["injected"] is True
    assert result["type"] == "latency"
    assert result["duration"] == 0.1

@pytest.mark.asyncio
async def test_simulate_network_error():
    """Test network error simulation."""
    engine = ChaosEngine()
    
    # Force error
    result = await engine.simulate_network_error(error_rate=1.0)
    
    assert result["injected"] is True
    assert result["type"] == "network_error"
    assert "500" in result["error"]

@pytest.mark.asyncio
async def test_mutate_ui_element_no_driver():
    """Test UI mutation without driver."""
    engine = ChaosEngine()
    
    result = await engine.mutate_ui_element(None, "#test")
    
    assert result["injected"] is False
    assert "Driver not supported" in result["error"]
