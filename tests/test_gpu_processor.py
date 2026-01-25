"""
Tests for GPU Vision Processor Module.
"""
import pytest
from src.vision.gpu_processor import GPUVisionProcessor

@pytest.mark.asyncio
async def test_process_image_cpu_fallback():
    """Test CPU fallback when GPU is unavailable."""
    processor = GPUVisionProcessor(enable_gpu=False)
    
    result = await processor.process_image("test.jpg", "detect")
    
    assert result["success"] is True
    assert result["mode"] == "cpu"
    assert result["operation"] == "detect"

@pytest.mark.asyncio
async def test_process_image_gpu_mock():
    """Test GPU processing path (mocked)."""
    # Force GPU available for testing logic flow
    processor = GPUVisionProcessor(enable_gpu=True)
    processor.gpu_available = True 
    
    result = await processor.process_image("test.jpg", "detect")
    
    assert result["success"] is True
    assert result["mode"] == "gpu"
