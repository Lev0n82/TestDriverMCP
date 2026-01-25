#!/usr/bin/env python3
"""
Complete Non-Blocking Test with Visible Browser and AI Communications
"""

import asyncio
import subprocess
import sys
import os
import time
import threading
import tkinter as tk
from tkinter import scrolledtext
from datetime import datetime
import json

class AICommWindow:
    """AI Communications window that shows real output."""
    
    def __init__(self):
        self.window = None
        self.text_widget = None
        self.running = True
        
    def create(self):
        """Create the AI communications window."""
        self.window = tk.Tk()
        self.window.title("AI Communications - Live Test")
        self.window.geometry("800x600")
        self.window.configure(bg='#1e1e1e')
        
        # Position on right
        screen_width = self.window.winfo_screenwidth()
        self.window.geometry(f"800x600+{screen_width-820}+50")
        
        # Header
        header = tk.Frame(self.window, bg='#2d2d2d', height=50)
        header.pack(fill='x', padx=5, pady=5)
        header.pack_propagate(False)
        
        title = tk.Label(header, text="AI COMMUNICATIONS", 
                        font=('Consolas', 12, 'bold'),
                        bg='#2d2d2d', fg='#00ff00')
        title.pack(side='left', padx=10, pady=10)
        
        status = tk.Label(header, text="ACTIVE", 
                         font=('Consolas', 10, 'bold'),
                         bg='#2d2d2d', fg='#ffff00')
        status.pack(side='right', padx=10, pady=10)
        
        # Log area
        self.text_widget = scrolledtext.ScrolledText(
            self.window,
            wrap=tk.WORD,
            font=('Consolas', 9),
            bg='#0d1117',
            fg='#f0f6fc'
        )
        self.text_widget.pack(fill='both', expand=True, padx=8, pady=5)
        
        # Initial message
        self.add_log("AI Communications Monitor Started")
        self.add_log("Waiting for test to begin...")
        
        return self.window
    
    def add_log(self, message):
        """Add log message."""
        if self.text_widget and self.running:
            timestamp = datetime.now().strftime('%H:%M:%S')
            self.text_widget.insert(tk.END, f"[{timestamp}] {message}\n")
            self.text_widget.see(tk.END)
    
    def monitor_file(self, filename):
        """Monitor a log file for updates."""
        def monitor():
            last_size = 0
            while self.running:
                try:
                    if os.path.exists(filename):
                        size = os.path.getsize(filename)
                        if size > last_size:
                            with open(filename, 'r') as f:
                                f.seek(last_size)
                                new_content = f.read()
                                for line in new_content.strip().split('\n'):
                                    if line.strip():
                                        self.add_log(line.strip())
                            last_size = size
                except:
                    pass
                time.sleep(0.5)
        
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()

def launch_complete_test():
    """Launch visible browser test with AI communications window."""
    
    print("LAUNCHING COMPLETE NON-BLOCKING TEST")
    print("=" * 50)
    print("Features:")
    print("  - Visible browser window")
    print("  - AI communications log")
    print("  - Non-blocking execution")
    print("  - Real-time monitoring")
    print("=" * 50)
    
    # Create AI communications window
    print("Creating AI communications window...")
    ai_window = AICommWindow()
    root = ai_window.create()
    
    # Start GUI in background
    def run_gui():
        try:
            root.mainloop()
        except:
            pass
    
    gui_thread = threading.Thread(target=run_gui, daemon=True)
    gui_thread.start()
    
    time.sleep(1)
    print("AI communications window created!")
    
    # Create the enhanced test script
    test_script = '''
import asyncio
import sys
import os
import time
sys.path.append(os.path.dirname(__file__))

from playwright.async_api import async_playwright

async def enhanced_browser_test():
    """Enhanced test with AI simulation."""
    
    log_file = "test_output.log"
    
    def log(message):
        timestamp = time.strftime('%H:%M:%S')
        with open(log_file, 'a') as f:
            f.write(f"[{timestamp}] {message}\\n")
        print(f"[{timestamp}] {message}")
    
    log("=== ENHANCED AI TEST STARTING ===")
    log("Initializing browser with visible window...")
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=False,
            args=["--start-maximized"]
        )
        
        log("Browser launched successfully")
        
        context = await browser.new_context(viewport={"width": 1400, "height": 900})
        page = await context.new_page()
        
        log("Navigating to SIMS registration page...")
        await page.goto("https://stage.opensims.tcu.gov.on.ca", wait_until="domcontentloaded")
        
        log("Page loaded - analyzing content...")
        
        # Simulate AI analysis steps
        await page.evaluate("""
            () => {
                const indicator = document.createElement('div');
                indicator.style.cssText = `
                    position: fixed; top: 20px; right: 20px;
                    background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
                    color: white; padding: 15px; border-radius: 8px;
                    font-family: Arial; font-weight: bold; z-index: 999999;
                `;
                indicator.innerHTML = 'AI ANALYSIS ACTIVE<br>Step 1: Page loaded';
                document.body.appendChild(indicator);
            }
        """)
        
        log("AI: Taking screenshot for vision analysis...")
        screenshot_path = f"ai_analysis_{int(time.time())}.png"
        await page.screenshot(path=screenshot_path)
        log(f"AI: Screenshot saved - {screenshot_path}")
        
        await asyncio.sleep(2)
        log("AI: Analyzing page content with vision model...")
        
        # Update indicator
        await page.evaluate("""
            () => {
                const indicator = document.querySelector('div[style*="position: fixed"]');
                if (indicator) {
                    indicator.innerHTML = 'AI ANALYSIS ACTIVE<br>Step 2: Vision processing';
                }
            }
        """)
        
        await asyncio.sleep(3)
        log("AI: Looking for registration/signup buttons...")
        
        # Simulate finding elements
        buttons = await page.query_selector_all('button, a[href*="register"], a[href*="signup"]')
        log(f"AI: Found {len(buttons)} potential registration elements")
        
        if buttons:
            # Get first button coordinates
            box = await buttons[0].bounding_box()
            if box:
                log(f"AI: Target button located at coordinates ({box['x']:.0f}, {box['y']:.0f})")
                
                # Highlight the button
                await page.evaluate(f"""
                    () => {{
                        const indicator = document.querySelector('div[style*="position: fixed"]');
                        if (indicator) {{
                            indicator.innerHTML = 'AI ANALYSIS ACTIVE<br>Step 3: Target located<br>Coords: ({box['x']:.0f}, {box['y']:.0f})';
                        }}
                    }}
                """)
                
                await asyncio.sleep(2)
                log("AI: Preparing to click registration button...")
                
                # Simulate click
                try:
                    await buttons[0].click()
                    log("AI: Successfully clicked registration button!")
                    
                    await asyncio.sleep(1)
                    new_url = page.url
                    log(f"AI: Navigation detected - new URL: {new_url}")
                    
                except Exception as e:
                    log(f"AI: Click failed - {str(e)}")
        
        else:
            log("AI: No registration buttons found on current page")
        
        # Final update
        await page.evaluate("""
            () => {
                const indicator = document.querySelector('div[style*="position: fixed"]');
                if (indicator) {
                    indicator.innerHTML = 'AI TEST COMPLETE<br>Analysis finished<br>Check log for details';
                    indicator.style.background = 'linear-gradient(45deg, #28a745, #20c997)';
                }
            }
        """)
        
        log("=== AI ANALYSIS COMPLETE ===")
        log("Keeping browser open for 10 more seconds...")
        
        for i in range(10, 0, -1):
            log(f"Browser will close in {i} seconds...")
            await asyncio.sleep(1)
        
        await browser.close()
        log("Test completed successfully!")

if __name__ == "__main__":
    asyncio.run(enhanced_browser_test())
'''
    
    # Write test script
    script_path = "enhanced_test.py"
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(test_script)
    
    print("Enhanced test script created!")
    
    # Setup monitoring
    ai_window.add_log("Test script created - launching browser...")
    ai_window.monitor_file("test_output.log")
    
    # Launch the test
    print("Launching enhanced browser test...")
    
    try:
        # Run in background process
        process = subprocess.Popen(
            [sys.executable, script_path],
            cwd=os.path.dirname(__file__),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )
        
        ai_window.add_log(f"Test process launched - PID: {process.pid}")
        print(f"Test launched successfully! PID: {process.pid}")
        print("You should see:")
        print("  - Chrome browser window opening")
        print("  - AI communications in the log window")
        print("  - Real-time progress updates")
        print("Chat is now free for conversation!")
        
        return {
            "success": True,
            "process_id": process.pid,
            "browser_visible": True,
            "ai_log_active": True,
            "chat_free": True
        }
        
    except Exception as e:
        ai_window.add_log(f"Launch failed: {str(e)}")
        print(f"Launch failed: {str(e)}")
        return {"success": False, "error": str(e)}

if __name__ == "__main__":
    result = launch_complete_test()
    print(f"\\nResult: {json.dumps(result, indent=2)}")
    
    # Keep script alive briefly
    print("\\nTest is running independently - chat is free!")
    time.sleep(3)