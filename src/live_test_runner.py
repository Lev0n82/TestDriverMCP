#!/usr/bin/env python3
"""
Live Test Runner with Real-Time MCP/AI Communication Logs
Shows browser window alongside detailed logging panel
"""

import asyncio
import sys
import os
import json
import time
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk
from datetime import datetime
from typing import Dict, Any, List
from PIL import Image
from io import BytesIO
import logging
from contextlib import redirect_stdout, redirect_stderr
import io

# Add src to path for imports
sys.path.append(os.path.dirname(__file__))

from mcp_server.server import MCPServer
from vision.local_vlm_adapter import OllamaVLMAdapter
from execution.playwright_driver import PlaywrightDriver
from self_healing.engine import AILocatorHealingEngine
from memory.store import TestMemoryStore
from test_data.data_generator import TestDataGenerator


class LiveTestLogger:
    """Real-time logging system for MCP/AI communications."""
    
    def __init__(self):
        self.log_buffer = []
        self.gui_initialized = False
        self.log_window = None
        self.log_text = None
        self.setup_logging()
    
    def setup_logging(self):
        """Configure logging to capture all MCP/AI communications."""
        # Create custom log handler
        self.log_handler = logging.StreamHandler(self)
        self.log_handler.setLevel(logging.DEBUG)
        
        # Format for detailed logs
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)s | %(name)s | %(message)s',
            datefmt='%H:%M:%S'
        )
        self.log_handler.setFormatter(formatter)
        
        # Add to root logger and specific loggers
        logging.getLogger().addHandler(self.log_handler)
        logging.getLogger().setLevel(logging.DEBUG)
        
        # Capture specific MCP/AI loggers
        for logger_name in ['mcp_server', 'vision', 'playwright', 'ollama']:
            logger = logging.getLogger(logger_name)
            logger.addHandler(self.log_handler)
            logger.setLevel(logging.DEBUG)
    
    def write(self, message):
        """Capture log messages."""
        if message.strip():
            timestamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
            formatted_msg = f"[{timestamp}] {message.strip()}"
            self.log_buffer.append(formatted_msg)
            
            # Update GUI if available
            if self.gui_initialized and self.log_text:
                self.update_gui_log(formatted_msg)
    
    def flush(self):
        """Required for stream interface."""
        pass
    
    def setup_gui(self):
        """Create the logging GUI window."""
        self.log_window = tk.Toplevel()
        self.log_window.title("🤖 Live Test Logs - MCP/AI Communications")
        self.log_window.geometry("800x600+100+100")
        
        # Configure window
        self.log_window.configure(bg='#1e1e1e')
        
        # Header
        header_frame = tk.Frame(self.log_window, bg='#2d2d2d', height=40)
        header_frame.pack(fill='x', padx=5, pady=5)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame,
            text="🤖 LIVE TEST EXECUTION LOGS",
            font=('Consolas', 12, 'bold'),
            bg='#2d2d2d',
            fg='#00ff00'
        )
        title_label.pack(side='left', padx=10, pady=10)
        
        status_label = tk.Label(
            header_frame,
            text="● MONITORING MCP/AI COMMUNICATIONS",
            font=('Consolas', 10),
            bg='#2d2d2d',
            fg='#ffff00'
        )
        status_label.pack(side='right', padx=10, pady=10)
        
        # Main log area
        log_frame = tk.Frame(self.log_window, bg='#1e1e1e')
        log_frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Scrolled text widget with dark theme
        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            wrap=tk.WORD,
            font=('Consolas', 9),
            bg='#0d1117',
            fg='#c9d1d9',
            insertbackground='#c9d1d9',
            selectbackground='#264f78'
        )
        self.log_text.pack(fill='both', expand=True)
        
        # Configure text tags for colored output
        self.setup_text_tags()
        
        # Add initial message
        self.log_text.insert(tk.END, "🚀 Live Test Logger Initialized\n", 'header')
        self.log_text.insert(tk.END, f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n", 'info')
        
        self.gui_initialized = True
        
        # Position window to the right of screen
        self.log_window.update_idletasks()
        screen_width = self.log_window.winfo_screenwidth()
        self.log_window.geometry(f"800x600+{screen_width-820}+50")
    
    def setup_text_tags(self):
        """Configure colored text tags for different log levels."""
        self.log_text.tag_configure('header', foreground='#00ff00', font=('Consolas', 10, 'bold'))
        self.log_text.tag_configure('info', foreground='#58a6ff')
        self.log_text.tag_configure('success', foreground='#3fb950')
        self.log_text.tag_configure('warning', foreground='#d29922')
        self.log_text.tag_configure('error', foreground='#f85149')
        self.log_text.tag_configure('mcp', foreground='#a5a5f0', font=('Consolas', 9, 'bold'))
        self.log_text.tag_configure('ai', foreground='#ff7b72', font=('Consolas', 9, 'bold'))
        self.log_text.tag_configure('coordinates', foreground='#ffa657')
    
    def update_gui_log(self, message):
        """Update the GUI log display."""
        if not self.log_text:
            return
        
        try:
            # Determine message type for coloring
            tag = 'info'
            if 'ERROR' in message or '❌' in message:
                tag = 'error'
            elif 'WARNING' in message or '⚠️' in message:
                tag = 'warning'
            elif '✅' in message or 'SUCCESS' in message:
                tag = 'success'
            elif 'MCP' in message or 'mcp_server' in message:
                tag = 'mcp'
            elif 'AI' in message or 'vision' in message or 'ollama' in message:
                tag = 'ai'
            elif 'coordinates' in message.lower() or 'x:' in message or 'y:' in message:
                tag = 'coordinates'
            
            # Insert message
            self.log_text.insert(tk.END, message + '\n', tag)
            self.log_text.see(tk.END)
            
            # Limit buffer size
            lines = int(self.log_text.index('end-1c').split('.')[0])
            if lines > 1000:
                self.log_text.delete('1.0', '100.0')
                
        except Exception as e:
            print(f"GUI update error: {e}")
    
    def log_mcp_call(self, method: str, params: Dict[str, Any], response: Any = None):
        """Log MCP server calls with detailed information."""
        timestamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
        
        msg = f"🔄 MCP CALL: {method}"
        if params:
            msg += f" | Params: {json.dumps(params, indent=None)[:100]}..."
        
        self.write(msg)
        
        if response:
            resp_msg = f"📥 MCP RESPONSE: {str(response)[:200]}..."
            self.write(resp_msg)
    
    def log_ai_interaction(self, prompt: str, response: Any = None, coordinates: Dict = None):
        """Log AI vision/analysis interactions."""
        timestamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
        
        msg = f"🧠 AI VISION: {prompt[:100]}..."
        self.write(msg)
        
        if coordinates:
            coord_msg = f"📍 AI COORDINATES: x={coordinates.get('x', 'N/A')}, y={coordinates.get('y', 'N/A')}"
            self.write(coord_msg)
        
        if response:
            resp_msg = f"🤖 AI RESPONSE: {str(response)[:200]}..."
            self.write(resp_msg)


class LiveTestRunner:
    """Test runner with real-time logging and side-by-side display."""
    
    def __init__(self):
        self.logger = LiveTestLogger()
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
        
        # Initialize components with logging
        self.logger.write("🔧 Initializing MCP Server...")
        self.mcp_server = MCPServer({})
        
        self.logger.write("🔧 Initializing Vision Adapter...")
        self.vision_adapter = OllamaVLMAdapter(self.config["vision"])
        
        self.logger.write("🔧 Initializing Playwright Driver...")
        self.driver = PlaywrightDriver(self.config["execution"])
        
        self.logger.write("🔧 Initializing Memory Store...")
        self.memory_store = TestMemoryStore(self.config["memory"])
        
        self.logger.write("🔧 Initializing Healing Engine...")
        self.healing_engine = AILocatorHealingEngine(
            vision_adapter=self.vision_adapter,
            memory_store=self.memory_store,
            config=self.config["healing"]
        )
        
        self.logger.write("🔧 Initializing Test Data Generator...")
        self.test_data = TestDataGenerator('en_US')
        
        self.logger.write("✅ All components initialized successfully!")
    
    def setup_gui_and_browser(self):
        """Setup GUI logging window and browser positioning."""
        # Start GUI in separate thread
        gui_thread = threading.Thread(target=self.run_gui, daemon=True)
        gui_thread.start()
        
        # Wait for GUI to initialize
        time.sleep(2)
        
        self.logger.write("🖥️ GUI logging window created")
        self.logger.write("🌐 Browser will open on the left side")
    
    def run_gui(self):
        """Run the GUI in a separate thread."""
        root = tk.Tk()
        root.withdraw()  # Hide main window
        
        self.logger.setup_gui()
        
        # Keep GUI running
        root.mainloop()
    
    async def show_visual_feedback(self, message: str, duration: int = 3000):
        """Show visual feedback in browser with logging."""
        self.logger.write(f"🔴 VISUAL: {message}")
        
        try:
            await self.driver.page.evaluate(f"""
                () => {{
                    // Remove existing feedback
                    const existing = document.getElementById('live-test-feedback');
                    if (existing) existing.remove();
                    
                    // Create feedback overlay
                    const overlay = document.createElement('div');
                    overlay.id = 'live-test-feedback';
                    overlay.innerHTML = `
                        <div style="
                            position: fixed;
                            top: 20px;
                            right: 20px;
                            background: rgba(255, 0, 0, 0.9);
                            color: white;
                            padding: 15px 25px;
                            border-radius: 8px;
                            font-family: Arial, sans-serif;
                            font-size: 16px;
                            font-weight: bold;
                            z-index: 999999;
                            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
                            max-width: 350px;
                            animation: slideIn 0.3s ease-out;
                        ">🤖 {message}</div>
                    `;
                    
                    // Add animation
                    const style = document.createElement('style');
                    style.textContent = `
                        @keyframes slideIn {{
                            from {{ transform: translateX(100%); opacity: 0; }}
                            to {{ transform: translateX(0); opacity: 1; }}
                        }}
                    `;
                    document.head.appendChild(style);
                    
                    document.body.appendChild(overlay);
                    
                    // Auto-remove
                    setTimeout(() => {{
                        overlay.remove();
                        style.remove();
                    }}, {duration});
                }}
            """)
            await asyncio.sleep(duration / 1000)
        except Exception as e:
            self.logger.write(f"⚠️ Visual feedback error: {str(e)}")
    
    async def run_live_test(self, url: str):
        """Run the live test with real-time logging."""
        self.logger.write("🚀 STARTING LIVE TEST EXECUTION")
        self.logger.write("=" * 50)
        
        try:
            # Setup GUI first
            self.setup_gui_and_browser()
            
            # Initialize browser with positioning
            self.logger.write("🌐 Initializing browser...")
            await self.driver.initialize()
            
            # Position browser on left side of screen
            if self.driver.page:
                await self.driver.page.set_viewport_size({"width": 1200, "height": 800})
                self.logger.write("📐 Browser positioned on left side")
            
            # Navigate to target
            self.logger.write(f"🔗 Navigating to: {url}")
            await self.driver.navigate(url, wait_until="domcontentloaded")
            
            # Wait for page ready
            self.logger.write("⏳ Waiting for page to be fully interactive...")
            await self.wait_for_page_ready_with_logging()
            
            # Generate test data
            self.logger.write("📊 Generating test data...")
            test_data = self.test_data.generate_user_profile(
                requirements="Ontario SIMS registration",
                include_pii=False,
                locale="en_CA",
                government_context=True
            )
            
            self.logger.write("✅ Test data generated:")
            for key, value in test_data.items():
                if key in ['username', 'email', 'first_name', 'last_name']:
                    self.logger.write(f"   {key}: {value}")
            
            # Start visual feedback
            await self.show_visual_feedback("🔍 Analyzing page with AI vision...", 4000)
            
            # Execute test steps with detailed logging
            await self.execute_test_with_logging(test_data)
            
        except Exception as e:
            self.logger.write(f"❌ Test execution failed: {str(e)}")
            import traceback
            self.logger.write(f"📋 Full traceback: {traceback.format_exc()}")
    
    async def wait_for_page_ready_with_logging(self, max_wait: int = 30):
        """Wait for page ready with detailed logging."""
        if not self.driver.page:
            return
            
        start_time = time.time()
        
        while time.time() - start_time < max_wait:
            try:
                # Check ready state with logging
                ready_state = await self.driver.page.evaluate('document.readyState')
                self.logger.write(f"📊 DOM State: {ready_state}")
                
                if ready_state == 'complete':
                    # Check content with logging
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
                    
                    self.logger.write(f"📋 Content check: {json.dumps(content_check, indent=2)}")
                    
                    if content_check['hasContent'] and content_check['interactive']:
                        self.logger.write("✅ Page is fully ready with interactive elements!")
                        return
                
                await asyncio.sleep(1)
                
            except Exception as e:
                self.logger.write(f"⚠️ Ready check error: {str(e)}")
                await asyncio.sleep(1)
        
        self.logger.write(f"⚠️ Timeout after {max_wait}s - proceeding anyway")
    
    async def execute_test_with_logging(self, test_data: Dict[str, Any]):
        """Execute test with detailed MCP/AI logging."""
        self.logger.write("\n🎯 STEP 1: AI VISION ANALYSIS")
        self.logger.write("-" * 30)
        
        # Take screenshot with logging
        self.logger.write("📸 Taking screenshot for AI analysis...")
        screenshot_bytes = await self.driver.take_screenshot()
        screenshot_image = Image.open(BytesIO(screenshot_bytes))
        
        # Save screenshot with timestamp
        timestamp = int(time.time())
        screenshot_path = f"live_test_screenshot_{timestamp}.png"
        screenshot_image.save(screenshot_path)
        self.logger.write(f"💾 Screenshot saved: {screenshot_path}")
        
        # AI vision analysis with detailed logging
        self.logger.write("🧠 Sending image to Ollama LLaVA for analysis...")
        
        prompt = "Locate the primary Sign Up, Register, or Create Account button on this page. Ignore Sign In or Login buttons. Return exact pixel coordinates."
        self.logger.log_ai_interaction(prompt)
        
        try:
            element_analysis = await self.vision_adapter.locate_element(screenshot_image, prompt)
            
            self.logger.log_ai_interaction(
                prompt, 
                element_analysis, 
                element_analysis.get('coordinates', {})
            )
            
            # Process results
            found = element_analysis.get('found', False)
            confidence = element_analysis.get('confidence', 0)
            coordinates = element_analysis.get('coordinates', {})
            
            self.logger.write(f"📥 AI Analysis Results:")
            self.logger.write(f"   Found: {found}")
            self.logger.write(f"   Confidence: {confidence:.2f}")
            self.logger.write(f"   Coordinates: {coordinates}")
            
            if found and confidence > 0.5 and coordinates:
                self.logger.write("\n🖱️ STEP 2: EXECUTE CLICK ACTION")
                self.logger.write("-" * 30)
                
                await self.show_visual_feedback(f"🎯 Clicking at ({coordinates.get('x', '?')}, {coordinates.get('y', '?')})", 3000)
                
                # Log MCP click call
                self.logger.log_mcp_call("click_at_coordinates", {"coordinates": coordinates})
                
                # Perform click
                self.logger.write(f"🖱️ Executing click at coordinates: {coordinates}")
                click_success = await self.driver.click_at_coordinates(coordinates)
                
                if click_success:
                    self.logger.write("✅ CLICK SUCCESSFUL!")
                    await self.show_visual_feedback("✅ Click successful! Checking for navigation...", 3000)
                    
                    # Wait and check navigation
                    await asyncio.sleep(3)
                    
                    new_url = self.driver.page.url if self.driver.page else "unknown"
                    new_title = await self.driver.page.title() if self.driver.page else "unknown"
                    
                    self.logger.write(f"📄 Post-click page title: {new_title}")
                    self.logger.write(f"🔗 Post-click URL: {new_url}")
                    
                    # Take after-click screenshot
                    after_screenshot = await self.driver.take_screenshot()
                    after_image = Image.open(BytesIO(after_screenshot))
                    after_path = f"after_click_{timestamp}.png"
                    after_image.save(after_path)
                    self.logger.write(f"📸 After-click screenshot: {after_path}")
                    
                else:
                    self.logger.write("❌ Click action failed")
                    
            else:
                self.logger.write("❌ Insufficient AI analysis results for clicking")
                if not found:
                    self.logger.write("   Reason: Element not found by AI")
                elif confidence <= 0.5:
                    self.logger.write(f"   Reason: Low confidence ({confidence:.2f})")
                elif not coordinates:
                    self.logger.write("   Reason: No coordinates provided")
                    
        except Exception as e:
            self.logger.write(f"❌ AI analysis error: {str(e)}")
            import traceback
            self.logger.write(f"📋 AI Error traceback: {traceback.format_exc()}")
        
        self.logger.write("\n🎯 TEST EXECUTION COMPLETE")
        self.logger.write("=" * 50)
        self.logger.write("💡 Check the log panel for detailed MCP/AI communication traces!")


async def main():
    """Main entry point for live test runner."""
    print("🤖 Live Test Runner - MCP/AI Communication Logs")
    print("=" * 60)
    print("Features:")
    print("✅ Real-time MCP/AI communication logging")
    print("✅ Side-by-side browser and log display")
    print("✅ Detailed execution tracing")
    print("✅ Visual feedback in browser")
    print("=" * 60)
    
    runner = LiveTestRunner()
    
    try:
        target_url = "https://stage.opensims.tcu.gov.on.ca"
        await runner.run_live_test(target_url)
        
        # Keep running to show logs
        print("\n🔍 Test complete! Check the log window for detailed traces.")
        print("🖥️ Log window should be visible on the right side of your screen.")
        print("⌨️ Press Ctrl+C to exit when done reviewing logs.")
        
        # Keep alive for log viewing
        while True:
            await asyncio.sleep(1)
            
    except KeyboardInterrupt:
        print("\n👋 Test runner stopped by user")
    except Exception as e:
        print(f"❌ Runner error: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            await runner.driver.shutdown()
        except:
            pass


if __name__ == "__main__":
    asyncio.run(main())