"""
Cross-Layer Validation Module for TestDriver MCP.
Validates consistency across UI, API, and Database layers.
"""

import structlog
import requests
from sqlalchemy import create_engine, text
from typing import Dict, Any, List, Optional

logger = structlog.get_logger()

class CrossLayerValidator:
    """
    Validates data consistency across different application layers.
    """
    
    def __init__(self, db_url: Optional[str] = None):
        self.db_url = db_url
        self.engine = create_engine(db_url) if db_url else None
        logger.info("CrossLayerValidator initialized", db_enabled=bool(db_url))
        
    async def validate_consistency(self, entity_id: str, layers: List[str], ui_driver: Any = None) -> Dict[str, Any]:
        """
        Check consistency of an entity across specified layers.
        """
        logger.info("Validating consistency", entity_id=entity_id, layers=layers)
        
        data = {}
        
        if 'ui' in layers and ui_driver:
            data['ui'] = await self._get_ui_data(entity_id, ui_driver)
            
        if 'api' in layers:
            data['api'] = self._get_api_data(entity_id)
            
        if 'db' in layers and self.engine:
            data['db'] = self._get_db_data(entity_id)
            
        # Compare data
        consistent = True
        mismatches = []
        
        # Simple comparison logic (can be expanded)
        base_layer = layers[0]
        for layer in layers[1:]:
            if layer in data and base_layer in data:
                # Compare 'value' if present in both
                if "value" in data[base_layer] and "value" in data[layer]:
                    if data[base_layer]["value"] != data[layer]["value"]:
                        consistent = False
                        mismatches.append(f"Value mismatch between {base_layer} and {layer}")
                else:
                    # Fallback to full comparison excluding source
                    d1 = data[base_layer].copy()
                    d2 = data[layer].copy()
                    d1.pop("source", None)
                    d2.pop("source", None)
                    
                    if d1 != d2:
                        consistent = False
                        mismatches.append(f"Mismatch between {base_layer} and {layer}")
        
        return {
            "entity_id": entity_id,
            "consistent": consistent,
            "mismatches": mismatches,
            "layer_data": data,
            "status": "passed" if consistent else "failed"
        }

    async def _get_ui_data(self, entity_id: str, driver: Any) -> Dict[str, Any]:
        """Fetch data from UI using the browser driver."""
        try:
            # Assuming driver is a Playwright Page or Selenium WebDriver
            # This is a generic implementation that would need specific selectors
            # For now, we'll try to find an element with the entity ID
            
            # Example for Playwright
            if hasattr(driver, "locator"):
                # Try to find element by ID or data-testid
                element = driver.locator(f"#{entity_id}")
                if await element.count() > 0:
                    text_content = await element.text_content()
                    return {"id": entity_id, "value": text_content.strip(), "source": "ui"}
            
            # Example for Selenium
            elif hasattr(driver, "find_element"):
                from selenium.webdriver.common.by import By
                element = driver.find_element(By.ID, entity_id)
                return {"id": entity_id, "value": element.text, "source": "ui"}
                
            return {"id": entity_id, "error": "Driver not supported or element not found", "source": "ui"}
            
        except Exception as e:
            logger.error("UI data fetch failed", error=str(e))
            return {"id": entity_id, "error": str(e), "source": "ui"}

    def _get_api_data(self, entity_id: str) -> Dict[str, Any]:
        """Fetch data from API."""
        try:
            # In a real app, the endpoint would be configurable or passed in
            # For this implementation, we'll assume a standard pattern or use a provided base URL
            # Since we don't have a real API to call, we'll simulate a successful call if it looks like a URL
            
            if entity_id.startswith("http"):
                response = requests.get(entity_id, timeout=5)
                if response.status_code == 200:
                    return {"id": entity_id, "data": response.json(), "source": "api"}
            
            # Fallback for testing
            return {"id": entity_id, "status": "mock_success", "source": "api"}
            
        except Exception as e:
            logger.error("API data fetch failed", error=str(e))
            return {"id": entity_id, "error": str(e), "source": "api"}

    def _get_db_data(self, entity_id: str) -> Dict[str, Any]:
        """Fetch data from Database."""
        if not self.engine:
            return {"error": "Database not configured", "source": "db"}
            
        try:
            with self.engine.connect() as conn:
                # Generic query - in production this would need to be table-specific
                # We'll assume a table named 'entities' exists
                result = conn.execute(
                    text("SELECT * FROM entities WHERE id = :id"), 
                    {"id": entity_id}
                )
                row = result.fetchone()
                if row:
                    # Convert row to dict
                    return {**dict(row._mapping), "source": "db"}
                else:
                    return {"id": entity_id, "error": "Not found", "source": "db"}
                    
        except Exception as e:
            logger.error("DB data fetch failed", error=str(e))
            return {"id": entity_id, "error": str(e), "source": "db"}

# Global instance
validator = CrossLayerValidator()
