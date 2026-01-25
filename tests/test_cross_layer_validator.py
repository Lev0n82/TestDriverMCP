"""
Tests for Cross-Layer Validator Module.
"""
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from src.cross_layer_validator import CrossLayerValidator

@pytest.mark.asyncio
async def test_validate_consistency_ui_api_match():
    """Test validation when UI and API match."""
    validator = CrossLayerValidator()
    
    # Mock UI driver
    mock_driver = MagicMock()
    mock_driver.locator.return_value.count = AsyncMock(return_value=1)
    mock_driver.locator.return_value.text_content = AsyncMock(return_value="test-value")
    
    # Mock API response
    with patch("src.cross_layer_validator.requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"value": "test-value"}
        
        # We need to mock _get_api_data to return a comparable structure or adjust the test
        # The current implementation returns the whole JSON as 'data'
        # Let's mock the internal methods for simpler testing of the core logic
        
        with patch.object(validator, "_get_ui_data", new_callable=AsyncMock) as mock_ui, \
             patch.object(validator, "_get_api_data") as mock_api:
            
            mock_ui.return_value = {"id": "1", "value": "test", "source": "ui"}
            mock_api.return_value = {"id": "1", "value": "test", "source": "api"}
            
            result = await validator.validate_consistency("1", ["ui", "api"], ui_driver=mock_driver)
            
            assert result["consistent"] is True
            assert result["status"] == "passed"

@pytest.mark.asyncio
async def test_validate_consistency_mismatch():
    """Test validation when there is a mismatch."""
    validator = CrossLayerValidator()
    
    with patch.object(validator, "_get_ui_data", new_callable=AsyncMock) as mock_ui, \
         patch.object(validator, "_get_api_data") as mock_api:
        
        mock_ui.return_value = {"id": "1", "value": "test-ui", "source": "ui"}
        mock_api.return_value = {"id": "1", "value": "test-api", "source": "api"}
        
        result = await validator.validate_consistency("1", ["ui", "api"], ui_driver=MagicMock())
        
        assert result["consistent"] is False
        assert result["status"] == "failed"
        assert len(result["mismatches"]) > 0

@pytest.mark.asyncio
async def test_get_ui_data_playwright():
    """Test UI data fetching with Playwright mock."""
    validator = CrossLayerValidator()
    mock_driver = MagicMock()
    # Simulate Playwright locator
    mock_driver.locator.return_value.count = AsyncMock(return_value=1)
    mock_driver.locator.return_value.text_content = AsyncMock(return_value="found-it")
    
    data = await validator._get_ui_data("element-id", mock_driver)
    
    assert data["value"] == "found-it"
    assert data["source"] == "ui"
