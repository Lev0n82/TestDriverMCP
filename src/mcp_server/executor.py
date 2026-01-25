import asyncio
import structlog
import base64
import json
import requests
import re
from typing import Dict, Any, List, Tuple, Optional
from playwright.async_api import async_playwright, Page, Browser

logger = structlog.get_logger()

class TestExecutor:
    """Executes test plans using Computer Vision (AI)."""

    def __init__(self):
        self.browser = None
        self.context = None
        self.page = None
        self.playwright = None
        self.playwright = None
        from config import config
        self.config = config

    async def start(self, headless: bool = False):
        """Start the browser (visible by default for vision debugging)."""
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(headless=headless)
        self.context = await self.browser.new_context(viewport=self.config.browser_viewport)
        self.page = await self.context.new_page()
        logger.info("Browser started", headless=headless)

    async def stop(self):
        """Stop the browser."""
        if self.context:
            await self.context.close()
        if self.browser:
            await self.browser.close()
        if self.playwright:
            await self.playwright.stop()
        logger.info("Browser stopped")

    async def _get_coordinates_from_ai(self, description: str) -> Optional[Tuple[int, int]]:
        """Ask AI to locate element coordinates from screenshot."""
        try:
            # 1. Capture Screenshot
            screenshot_bytes = await self.page.screenshot()
            screenshot_b64 = base64.b64encode(screenshot_bytes).decode('utf-8')
            
            viewport = self.page.viewport_size
            width = viewport['width']
            height = viewport['height']
            
            # 2. Prompt Ollama
            prompt = f"""
            You are a web automation assistant. Look at this screenshot ({width}x{height}).
            
            Task: Locate the center point of the element described as: "{description}".
            
            Return ONLY a JSON object with the X and Y coordinates:
            {{
                "x": <integer>,
                "y": <integer>
            }}
            """
            
            logger.info("Asking AI for coordinates", description=description)
            
            response = requests.post(
                f"{self.config.ollama_host}/api/generate",
                json={
                    "model": self.config.ollama_vision_model,
                    "prompt": prompt,
                    "images": [screenshot_b64],
                    "stream": False,
                    "options": {"temperature": self.config.ollama_temperature} # Low temp for precision
                },
                timeout=self.config.ollama_timeout
            )
            
            if response.status_code == 200:
                response_text = response.json().get("response", "")
                logger.debug("AI Vision Response", response=response_text)
                
                # Extract JSON
                match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if match:
                    coords = json.loads(match.group())
                    if "x" in coords and "y" in coords:
                        return (int(coords["x"]), int(coords["y"]))
            
            return None
        except Exception as e:
            logger.error("Vision processing failed", error=str(e))
            return None

    async def execute_step(self, step: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single test step using Vision."""
        step_id = step.get("step_id")
        action = step.get("action")
        target_desc = step.get("target_element") # Now a description, not a selector
        value = step.get("input_data")
        description = step.get("description")

        logger.info("Executing step", step_id=step_id, action=action, description=description)

        result = {
            "step_id": step_id,
            "status": "passed",
            "message": "",
            "screenshot": None
        }

        try:
            if action == "navigate":
                await self.page.goto(value)
                await self.page.wait_for_load_state("networkidle")
            
            elif action in ["click", "type", "check"]:
                if not target_desc:
                     raise ValueError(f"Target description required for {action}")
                
                # Use AI to find coordinates
                coords = await self._get_coordinates_from_ai(target_desc)
                
                if coords:
                    x, y = coords
                    logger.info("AI found coordinates", x=x, y=y)
                    
                    # Visual feedback (move mouse)
                    await self.page.mouse.move(x, y)
                    await self.page.wait_for_timeout(500) # Simulate human pause
                    
                    if action == "click":
                        await self.page.mouse.click(x, y)
                    elif action == "type":
                        await self.page.mouse.click(x, y)
                        if value:
                            await self.page.keyboard.type(value)
                    elif action == "check":
                        # Just verifying it exists/is visible by finding it
                        result["message"] = f"Element found at ({x}, {y})"
                else:
                    raise Exception(f"AI could not visually locate: '{target_desc}'")
            
            elif action == "wait":
                await self.page.wait_for_timeout(int(value) if value else 1000)

            else:
                result["status"] = "skipped"
                result["message"] = f"Unknown action: {action}"

        except Exception as e:
            result["status"] = "failed"
            result["message"] = str(e)
            logger.error("Step failed", step_id=step_id, error=str(e))
            
            try:
                # Capture failure screenshot
                await self.page.screenshot(path=f"failure_{step_id}.png")
            except:
                pass

        return result

    async def execute_plan(self, test_plan: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a full test plan."""
        await self.start(headless=self.config.browser_headless)
        
        execution_results = {
            "test_id": test_plan.get("test_id"),
            "steps": [],
            "status": "passed"
        }

        try:
            for step in test_plan.get("steps", []):
                step_result = await self.execute_step(step)
                execution_results["steps"].append(step_result)
                
                if step_result["status"] == "failed":
                    execution_results["status"] = "failed"
                    break 
        finally:
            await self.stop()
            
        return execution_results
