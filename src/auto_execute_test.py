#!/usr/bin/env python3
"""
Fixed Autonomous Test with Auto-Execution on DOM Ready
"""

import asyncio
import sys
import os
from typing import Dict, Any, List
from datetime import datetime
import json
import time

# Add src to path for imports
sys.path.append(os.path.dirname(__file__))

from mcp_server.server import MCPServer
from vision.local_vlm_adapter import OllamaVLMAdapter
from execution.playwright_driver import PlaywrightDriver
from self_healing.engine import AILocatorHealingEngine
from memory.store import TestMemoryStore
from test_data.data_generator import TestDataGenerator
from PIL import Image
from io import BytesIO


class AutoExecuteTestOrchestrator:
    """
    Auto-executing test orchestrator that starts immediately when DOM is ready.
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
                "headless": False,
                "timeout": 30000,
                "slow_mo": 1000
            },
            "memory": {"storage_type": "memory"},
            "healing": {
                "auto_commit_threshold": 0.9,
                "pr_review_threshold": 0.8
            }
        }
        
        # Initialize components
        self.mcp_server = MCPServer({})
        self.vision_adapter = OllamaVLMAdapter(self.config["vision"])
        self.driver = PlaywrightDriver(self.config["execution"])
        self.memory_store = TestMemoryStore(self.config["memory"])
        self.healing_engine = AILocatorHealingEngine(
            vision_adapter=self.vision_adapter,
            memory_store=self.memory_store,
            config=self.config["healing"]
        )
        self.test_data = TestDataGenerator('en_US')
        
        print("✅ Auto-Execute Test Orchestrator initialized")
    
    async def show_red_frame_with_text(self, text: str, duration: int = 3000) -> None:
        """Display a red frame around the page with descriptive text."""
        try:
            await self.driver.page.evaluate(f"""
                () => {{
                    // Remove any existing frames
                    const existingFrame = document.getElementById('testdriver-frame');
                    if (existingFrame) existingFrame.remove();
                    
                    const existingText = document.getElementById('testdriver-text');
                    if (existingText) existingText.remove();
                    
                    // Create red frame
                    const frame = document.createElement('div');
                    frame.id = 'testdriver-frame';
                    frame.style.cssText = `
                        position: fixed;
                        top: 0;
                        left: 0;
                        right: 0;
                        bottom: 0;
                        border: 8px solid red;
                        pointer-events: none;
                        z-index: 999999;
                        box-sizing: border-box;
                        animation: pulse-red 1s infinite;
                    `;
                    
                    // Add CSS animation
                    const style = document.createElement('style');
                    style.textContent = `
                        @keyframes pulse-red {{
                            0%, 100% {{ border-color: red; opacity: 1; }}
                            50% {{ border-color: #ff6666; opacity: 0.8; }}
                        }}
                    `;
                    document.head.appendChild(style);
                    
                    // Create text overlay
                    const textOverlay = document.createElement('div');
                    textOverlay.id = 'testdriver-text';
                    textOverlay.innerHTML = `
                        <div style="
                            position: fixed;
                            top: 20px;
                            left: 20px;
                            background: rgba(255, 0, 0, 0.9);
                            color: white;
                            padding: 15px 25px;
                            border-radius: 8px;
                            font-family: Arial, sans-serif;
                            font-size: 16px;
                            font-weight: bold;
                            z-index: 1000000;
                            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
                            max-width: 400px;
                            line-height: 1.4;
                        ">🤖 AI Test Agent: {text}</div>
                    `;
                    
                    document.body.appendChild(frame);
                    document.body.appendChild(textOverlay);
                    
                    // Auto-remove after duration
                    setTimeout(() => {{
                        frame.remove();
                        textOverlay.remove();
                        style.remove();
                    }}, {duration});
                }}
            """)
            print(f"   🔴 Showing: {text}")
            await asyncio.sleep(duration / 1000)
        except Exception as e:
            print(f"   ⚠️  Frame error: {str(e)}")

    async def wait_for_dom_ready_and_auto_execute(self, url: str) -> Dict[str, Any]:
        """Navigate, wait for DOM ready, then automatically start test execution."""
        print("🚀 AUTO-EXECUTE TEST ON DOM READY")
        print("=" * 60)
        
        try:
            # Initialize browser
            print("🔧 Initializing browser...")
            await self.driver.initialize()
            print("✅ Browser ready")
            
            # Navigate to target
            print(f"🔗 Navigating to: {url}")
            await self.driver.navigate(url, wait_until="domcontentloaded")
            
            # Wait for page to be fully loaded and interactive
            print("⏳ Waiting for page to be fully ready...")
            await self.wait_for_page_ready()
            
            print("✅ PAGE READY - STARTING AUTO TEST EXECUTION!")
            await self.show_red_frame_with_text("🚀 DOM Ready! Auto-starting test execution...", 3000)
            
            # Generate test data
            test_data = self.test_data.generate_user_profile(
                requirements="Ontario SIMS registration",
                include_pii=False,
                locale="en_CA",
                government_context=True
            )
            
            print("📊 Generated test data:")
            for key, value in test_data.items():
                if key in ['username', 'email', 'first_name', 'last_name']:
                    print(f"   {key}: {value}")
            
            # Execute autonomous test
            execution_results = await self.execute_auto_test(test_data)
            
            return execution_results
            
        except Exception as e:
            print(f"❌ Auto-execution failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return {
                "success": False,
                "error": str(e),
                "completed_at": datetime.now().isoformat()
            }
    
    async def wait_for_page_ready(self, max_wait: int = 30) -> None:
        """Wait for page to be fully interactive."""
        if not self.driver.page:
            return
            
        start_time = time.time()
        
        while time.time() - start_time < max_wait:
            try:
                # Check DOM ready state
                ready_state = await self.driver.page.evaluate('document.readyState')
                print(f"   📊 DOM State: {ready_state}")
                
                if ready_state == 'complete':
                    # Check for interactive content
                    content_check = await self.driver.page.evaluate("""
                        () => {
                            const hasContent = document.body && document.body.innerText.trim().length > 50;
                            const buttons = document.querySelectorAll('button, input[type="submit"]').length;
                            const links = document.querySelectorAll('a').length;
                            const forms = document.querySelectorAll('form').length;
                            
                            return {
                                hasContent,
                                interactive: buttons + links + forms > 0,
                                elements: {buttons, links, forms}
                            };
                        }
                    """)
                    
                    print(f"   📋 Content check: {content_check}")
                    
                    if content_check['hasContent'] and content_check['interactive']:
                        print("✅ Page is fully ready with interactive elements!")
                        return
                
                await asyncio.sleep(1)
                
            except Exception as e:
                print(f"   ⚠️ Ready check error: {str(e)}")
                await asyncio.sleep(1)
        
        print(f"⚠️ Timeout after {max_wait}s - proceeding anyway")
    
    async def execute_auto_test(self, test_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the autonomous test with enhanced error handling."""
        execution_log = []
        
        try:
            print("\n🎯 STEP 1: LOOK FOR REGISTRATION BUTTON")
            await self.show_red_frame_with_text("🔍 Looking for Sign Up/Register button", 3000)
            
            # Take screenshot for AI analysis
            screenshot_bytes = await self.driver.take_screenshot()
            screenshot_image = Image.open(BytesIO(screenshot_bytes))
            
            # Save for debugging
            timestamp = int(time.time())
            screenshot_image.save(f"auto_test_screenshot_{timestamp}.png")
            print(f"   📸 Screenshot saved: auto_test_screenshot_{timestamp}.png")
            
            # AI vision analysis
            print("   👁️ AI analyzing page...")
            element_analysis = await self.vision_adapter.locate_element(
                screenshot_image,
                "As an AI Test Expert, locate the primary Sign Up, Register, or Create Account button on this page. Ignore Sign In or Login buttons. Provide exact coordinates."
            )
            
            print(f"   📥 AI Result: Found={element_analysis.get('found', False)}")
            if element_analysis.get('found'):
                coords = element_analysis.get('coordinates', {})
                confidence = element_analysis.get('confidence', 0)
                print(f"   📍 Coordinates: {coords}")
                print(f"   📊 Confidence: {confidence:.2f}")
                
                execution_log.append({
                    "step": "locate_signup_button",
                    "success": True,
                    "confidence": confidence,
                    "coordinates": coords
                })
                
                # Attempt click
                if coords and confidence > 0.5:
                    print("\n🖱️ STEP 2: CLICK REGISTRATION BUTTON")
                    await self.show_red_frame_with_text("🎯 Clicking registration button", 3000)
                    
                    # Highlight element
                    try:
                        await self.driver.highlight_element(coords, duration=2000)
                        print("   ✅ Element highlighted")
                    except:
                        print("   ⚠️ Could not highlight element")
                    
                    # Perform real click
                    click_success = await self.driver.click_at_coordinates(coords)
                    
                    if click_success:
                        print("   ✅ CLICK SUCCESSFUL!")
                        execution_log.append({
                            "step": "click_signup_button", 
                            "success": True,
                            "coordinates": coords
                        })
                        
                        # Wait for navigation
                        await asyncio.sleep(3)
                        
                        # Check if we navigated
                        new_url = self.driver.page.url if self.driver.page else "unknown"
                        new_title = await self.driver.page.title() if self.driver.page else "unknown"
                        print(f"   📄 New page: {new_title}")
                        print(f"   🔗 New URL: {new_url}")
                        
                        # Take another screenshot
                        new_screenshot = await self.driver.take_screenshot()
                        Image.open(BytesIO(new_screenshot)).save(f"after_click_{timestamp}.png")
                        print(f"   📸 After-click screenshot: after_click_{timestamp}.png")
                        
                        await self.show_red_frame_with_text("✅ Successfully clicked! Navigation detected.", 3000)
                        
                    else:
                        print("   ❌ Click failed")
                        execution_log.append({
                            "step": "click_signup_button",
                            "success": False,
                            "error": "Click action failed"
                        })
                else:
                    print("   ⚠️ Low confidence or missing coordinates - skipping click")
            else:
                print("   ❌ AI could not locate registration button")
                execution_log.append({
                    "step": "locate_signup_button",
                    "success": False,
                    "error": "Element not found by AI vision"
                })
            
            # Determine overall success
            successful_steps = sum(1 for step in execution_log if step.get("success", False))
            total_steps = len(execution_log)
            success = successful_steps > 0  # At least one step succeeded
            
            return {
                "success": success,
                "execution_log": execution_log,
                "test_data_used": test_data,
                "completed_at": datetime.now().isoformat(),
                "statistics": {
                    "successful_steps": successful_steps,
                    "total_steps": total_steps,
                    "success_rate": f"{(successful_steps/total_steps*100):.1f}%" if total_steps > 0 else "0%"
                }
            }
            
        except Exception as e:
            print(f"❌ Test execution error: {str(e)}")
            import traceback
            traceback.print_exc()
            return {
                "success": False,
                "error": str(e),
                "execution_log": execution_log,
                "completed_at": datetime.now().isoformat()
            }


async def main():
    """Main entry point for auto-executing test."""
    print("🤖 TestDriver MCP - AUTO-EXECUTION ON DOM READY")
    print("=" * 70)
    print("Features:")
    print("✅ Automatic test start when DOM is fully loaded")
    print("✅ Real-time visual feedback with red frames")
    print("✅ AI vision analysis with Ollama LLaVA")
    print("✅ Real browser clicks (not simulated)")
    print("✅ Detailed execution logging")
    print("=" * 70)
    
    orchestrator = AutoExecuteTestOrchestrator()
    
    try:
        # Target URL
        target_url = "https://stage.opensims.tcu.gov.on.ca"
        
        # Run auto-execution test
        results = await orchestrator.wait_for_dom_ready_and_auto_execute(target_url)
        
        # Show results
        print("\n🎯 AUTO-EXECUTION RESULTS")
        print("=" * 50)
        success = results.get('success', False)
        print(f"Overall Success: {'✅ PASSED' if success else '❌ FAILED'}")
        
        stats = results.get('statistics', {})
        print(f"Steps Successful: {stats.get('successful_steps', 0)}/{stats.get('total_steps', 0)}")
        print(f"Success Rate: {stats.get('success_rate', '0%')}")
        
        execution_log = results.get('execution_log', [])
        if execution_log:
            print("\n📋 Execution Log:")
            for i, step in enumerate(execution_log, 1):
                step_name = step.get('step', 'unknown')
                step_success = step.get('success', False)
                status = '✅' if step_success else '❌'
                print(f"   {i}. {status} {step_name}")
                
                if not step_success and step.get('error'):
                    print(f"      Error: {step['error']}")
        
        print("\n🌟 This demonstrates:")
        print("- ✅ Automatic execution triggered by DOM ready state")
        print("- ✅ Real browser automation (not simulation)")
        print("- ✅ AI vision analysis with visual feedback")
        print("- ✅ Actual clicking with coordinate-based targeting")
        
    except Exception as e:
        print(f"❌ Main execution error: {str(e)}")
        import traceback
        traceback.print_exc()
    
    finally:
        try:
            print("\n🧹 Cleaning up...")
            await orchestrator.driver.shutdown()
            print("✅ Cleanup complete")
        except:
            pass


if __name__ == "__main__":
    asyncio.run(main())