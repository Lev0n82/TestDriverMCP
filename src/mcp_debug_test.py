#!/usr/bin/env python3
"""
MCP-Driven Autonomous Testing with Full Debugging
Shows real-time AI-MCP communication and actual browser automation
"""

import asyncio
import sys
import os
import json
import logging
from datetime import datetime
from typing import Dict, Any

# Add src to path for imports
sys.path.append(os.path.dirname(__file__))

from mcp_server.server import MCPServer
from vision.local_vlm_adapter import OllamaVLMAdapter  
from execution.playwright_driver import PlaywrightDriver
from PIL import Image
from io import BytesIO
import structlog

# Configure detailed logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="ISO"),
        structlog.dev.ConsoleRenderer(colors=True)
    ],
    wrapper_class=structlog.stdlib.LoggerFactory(),
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)


class MCPTestOrchestrator:
    """
    MCP-driven test orchestrator with full debugging visibility.
    Shows all AI-MCP communication and real browser actions.
    """
    
    def __init__(self):
        self.config = {
            "vision": {
                "host": "http://localhost:11434",
                "model": "llava",
                "timeout": 120
            },
            "execution": {
                "browser": "chromium", 
                "headless": False,  # Visual browser for debugging
                "timeout": 30000,
                "slow_mo": 2000  # Slow down for visibility
            },
            "mcp": {
                "debug": True,
                "log_requests": True,
                "log_responses": True
            }
        }
        
        # Initialize components
        self.mcp_server = MCPServer(self.config)
        self.vision_adapter = OllamaVLMAdapter(self.config["vision"])
        self.driver = PlaywrightDriver(self.config["execution"])
        
        logger.info("🚀 MCP Test Orchestrator initialized with full debugging")
    
    def log_separator(self, title: str, char: str = "="):
        """Print a visual separator for debugging clarity."""
        line = char * 80
        print(f"\n{line}")
        print(f"{title:^80}")
        print(f"{line}\n")
    
    async def debug_ollama_connection(self) -> bool:
        """Test Ollama connection and show debug info."""
        self.log_separator("🔗 TESTING OLLAMA CONNECTION")
        
        try:
            import requests
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json()
                print("✅ Ollama is running")
                print("📋 Available models:")
                for model in models.get('models', []):
                    name = model.get('name', 'Unknown')
                    size = model.get('size', 0)
                    print(f"   - {name} ({size/1e9:.1f}GB)")
                
                # Check if LLaVA is available
                llava_models = [m for m in models.get('models', []) if 'llava' in m.get('name', '').lower()]
                if llava_models:
                    print(f"✅ LLaVA model available: {llava_models[0]['name']}")
                    return True
                else:
                    print("❌ No LLaVA model found")
                    return False
            else:
                print(f"❌ Ollama responded with status {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Failed to connect to Ollama: {str(e)}")
            print("   Make sure Ollama is running on http://localhost:11434")
            return False
    
    async def debug_mcp_request(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Send MCP request with full debugging."""
        self.log_separator(f"📡 MCP REQUEST: {method}")
        
        request_data = {
            "jsonrpc": "2.0",
            "id": f"test_{datetime.now().timestamp()}",
            "method": method,
            "params": params
        }
        
        print("📤 Sending to MCP Server:")
        print(json.dumps(request_data, indent=2))
        print()
        
        try:
            response = await self.mcp_server.handle_request(request_data)
            
            print("📥 MCP Server Response:")
            print(json.dumps(response, indent=2, default=str))
            print()
            
            if response.get("error"):
                print(f"❌ MCP Error: {response['error']}")
            else:
                print("✅ MCP Request successful")
            
            return response
            
        except Exception as e:
            error_response = {
                "jsonrpc": "2.0", 
                "id": request_data.get("id"),
                "error": {"code": -1, "message": str(e)}
            }
            print(f"❌ MCP Exception: {str(e)}")
            return error_response
    
    async def debug_vision_analysis(self, screenshot_image: Image.Image, prompt: str) -> Dict[str, Any]:
        """Perform vision analysis with full debugging."""
        self.log_separator("👁️ AI VISION ANALYSIS")
        
        print(f"🖼️ Screenshot size: {screenshot_image.size}")
        print(f"📝 Vision prompt: {prompt}")
        print()
        
        try:
            print("📡 Sending to Ollama LLaVA...")
            
            # Show the actual API call being made
            print("🔍 API Details:")
            print(f"   Host: {self.config['vision']['host']}")
            print(f"   Model: {self.config['vision']['model']}")
            print(f"   Timeout: {self.config['vision']['timeout']}s")
            print()
            
            result = await self.vision_adapter.locate_element(screenshot_image, prompt)
            
            print("📥 Vision Analysis Result:")
            print(json.dumps(result, indent=2, default=str))
            print()
            
            if result.get("found"):
                print("✅ Element located by AI")
                coords = result.get("coordinates", {})
                if coords:
                    print(f"📍 Coordinates: ({coords.get('x', 0):.3f}, {coords.get('y', 0):.3f})")
            else:
                print("❌ Element not found by AI")
            
            return result
            
        except Exception as e:
            print(f"❌ Vision analysis failed: {str(e)}")
            return {"found": False, "error": str(e)}
    
    async def debug_browser_action(self, action: str, **kwargs) -> bool:
        """Perform browser action with debugging."""
        self.log_separator(f"🌐 BROWSER ACTION: {action}")
        
        try:
            print(f"🎯 Action: {action}")
            print(f"📋 Parameters: {kwargs}")
            print()
            
            if action == "navigate":
                url = kwargs.get("url")
                print(f"🔗 Navigating to: {url}")
                await self.driver.navigate(url)
                print("✅ Navigation successful")
                
            elif action == "click_coordinates":
                coords = kwargs.get("coordinates", {})
                print(f"🖱️ Clicking at coordinates: {coords}")
                
                # Show actual pixel coordinates
                if coords and self.driver.page:
                    viewport = await self.driver.page.evaluate('() => ({width: window.innerWidth, height: window.innerHeight})')
                    x_pixel = int(coords.get('x', 0) * viewport['width'])
                    y_pixel = int(coords.get('y', 0) * viewport['height'])
                    print(f"   📍 Pixel coordinates: ({x_pixel}, {y_pixel})")
                    print(f"   🖥️ Viewport: {viewport['width']}x{viewport['height']}")
                
                success = await self.driver.click_at_coordinates(coords)
                if success:
                    print("✅ Click successful")
                else:
                    print("❌ Click failed")
                return success
                
            elif action == "take_screenshot":
                print("📸 Taking screenshot...")
                screenshot_bytes = await self.driver.take_screenshot()
                timestamp = int(datetime.now().timestamp())
                filename = f"debug_screenshot_{timestamp}.png"
                
                with open(filename, "wb") as f:
                    f.write(screenshot_bytes)
                
                print(f"✅ Screenshot saved: {filename}")
                return Image.open(BytesIO(screenshot_bytes))
                
            return True
            
        except Exception as e:
            print(f"❌ Browser action failed: {str(e)}")
            return False
    
    async def show_page_debug_info(self):
        """Show comprehensive page information."""
        self.log_separator("🔍 PAGE DEBUG INFORMATION")
        
        if not self.driver.page:
            print("❌ No page available")
            return
        
        try:
            # Get basic page info
            title = await self.driver.page.title()
            url = self.driver.page.url
            
            print(f"📄 Title: {title}")
            print(f"🔗 URL: {url}")
            
            # Get page structure
            page_info = await self.driver.page.evaluate("""
                () => {
                    return {
                        readyState: document.readyState,
                        forms: document.querySelectorAll('form').length,
                        buttons: document.querySelectorAll('button').length,
                        inputs: document.querySelectorAll('input').length,
                        links: document.querySelectorAll('a').length,
                        bodyText: document.body ? document.body.innerText.substring(0, 200) + '...' : 'No body'
                    };
                }
            """)
            
            print(f"📊 Page Stats:")
            print(f"   Ready State: {page_info['readyState']}")
            print(f"   Forms: {page_info['forms']}")
            print(f"   Buttons: {page_info['buttons']}")
            print(f"   Inputs: {page_info['inputs']}")
            print(f"   Links: {page_info['links']}")
            print(f"📝 Page Text Preview: {page_info['bodyText']}")
            
        except Exception as e:
            print(f"❌ Failed to get page info: {str(e)}")
    
    async def run_mcp_driven_test(self, target_url: str):
        """Run a complete MCP-driven test with full debugging."""
        self.log_separator("🚀 STARTING MCP-DRIVEN TEST", "=")
        
        try:
            # Step 1: Test Ollama connection
            ollama_ok = await self.debug_ollama_connection()
            if not ollama_ok:
                print("❌ Cannot proceed without Ollama. Please start Ollama and ensure LLaVA is available.")
                return
            
            # Step 2: Initialize browser
            self.log_separator("🌐 INITIALIZING BROWSER")
            await self.driver.initialize()
            print("✅ Browser initialized")
            
            # Step 3: Navigate to target
            await self.debug_browser_action("navigate", url=target_url)
            
            # Step 4: Show page information
            await self.show_page_debug_info()
            
            # Step 5: Take initial screenshot
            screenshot = await self.debug_browser_action("take_screenshot")
            
            # Step 6: MCP-driven test plan generation
            test_plan_response = await self.debug_mcp_request("tools/call", {
                "name": "generate_test_plan",
                "arguments": {
                    "requirements": "Find and click the registration/sign up button to access new user registration form",
                    "target_url": target_url,
                    "test_type": "functional"
                }
            })
            
            # Step 7: AI vision analysis for registration button
            vision_result = await self.debug_vision_analysis(
                screenshot, 
                "As an AI Test Expert, locate the primary Sign Up, Register, or Create Account button on this page. Provide exact coordinates for clicking."
            )
            
            # Step 8: Attempt to click if element found
            if vision_result.get("found") and vision_result.get("coordinates"):
                coords = vision_result["coordinates"]
                print(f"\n🎯 AI found element at coordinates: {coords}")
                
                # Highlight first (if highlight method exists)
                try:
                    await self.driver.highlight_element(coords, duration=3000)
                    print("✅ Element highlighted")
                except Exception as e:
                    print(f"⚠️ Could not highlight: {str(e)}")
                
                # Attempt real click
                click_success = await self.debug_browser_action("click_coordinates", coordinates=coords)
                
                if click_success:
                    print("🎉 Successfully clicked element!")
                    
                    # Wait and take another screenshot to see result
                    await asyncio.sleep(3)
                    await self.show_page_debug_info()
                    await self.debug_browser_action("take_screenshot")
                else:
                    print("❌ Click action failed")
            else:
                print("❌ AI could not locate registration element")
            
            # Step 9: MCP-driven test execution
            if test_plan_response.get("result"):
                execution_response = await self.debug_mcp_request("tools/call", {
                    "name": "execute_test",
                    "arguments": {
                        "test_plan": test_plan_response["result"],
                        "environment": {"browser": "chromium", "debug": True}
                    }
                })
            
            self.log_separator("✅ MCP-DRIVEN TEST COMPLETE", "=")
            
        except Exception as e:
            print(f"❌ Test execution failed: {str(e)}")
            import traceback
            traceback.print_exc()
        
        finally:
            # Cleanup
            if self.driver:
                print("\n🧹 Cleaning up browser...")
                await self.driver.shutdown()


async def main():
    """Main entry point for MCP-driven testing."""
    print("🤖 TestDriver MCP Framework - Debug Mode")
    print("=" * 60)
    print("This will show:")
    print("✅ Real-time MCP server communication")
    print("✅ AI vision analysis with Ollama LLaVA")
    print("✅ Actual browser actions (not simulated)")
    print("✅ Detailed debugging information")
    print("=" * 60)
    
    orchestrator = MCPTestOrchestrator()
    
    # Test with the Ontario SIMS system
    target_url = "https://stage.opensims.tcu.gov.on.ca"
    
    await orchestrator.run_mcp_driven_test(target_url)


if __name__ == "__main__":
    asyncio.run(main())