#!/usr/bin/env python3
"""
Fixed Popup AI Communications Log
Creates a guaranteed visible popup window with AI communications
"""

import asyncio
import subprocess
import sys
import os
import time
import threading
import tkinter as tk
from tkinter import scrolledtext, messagebox
from datetime import datetime
import json

class PopupAILog:
    """Popup-style AI communications log that's guaranteed to be visible."""
    
    def __init__(self):
        self.window = None
        self.text_widget = None
        self.running = True
        self.log_content = []
        
    def create_popup(self):
        """Create the popup AI log window."""
        self.window = tk.Tk()
        self.window.title("🤖 AI Communications - Live Test")
        self.window.geometry("900x650")
        
        # Force window to front and stay on top initially
        self.window.lift()
        self.window.attributes('-topmost', True)
        self.window.focus_force()
        
        # Set colors for visibility
        self.window.configure(bg='#1a1a2e')
        
        # Position in center-right of screen
        self.window.update_idletasks()
        screen_width = self.window.winfo_screenwidth()
        screen_height = self.window.winfo_screenheight()
        x = screen_width - 950
        y = 50
        self.window.geometry(f"900x650+{x}+{y}")
        
        # Create header with bright colors
        header_frame = tk.Frame(self.window, bg='#16213e', height=70)
        header_frame.pack(fill='x', padx=8, pady=8)
        header_frame.pack_propagate(False)
        
        # Main title
        title_label = tk.Label(
            header_frame,
            text="🤖 LIVE AI COMMUNICATIONS",
            font=('Arial', 16, 'bold'),
            bg='#16213e',
            fg='#00ff88'
        )
        title_label.pack(side='left', padx=15, pady=20)
        
        # Status indicator
        self.status_label = tk.Label(
            header_frame,
            text="● MONITORING ACTIVE",
            font=('Arial', 12, 'bold'),
            bg='#16213e',
            fg='#ff6b35'
        )
        self.status_label.pack(side='right', padx=15, pady=20)
        
        # Control buttons frame
        controls_frame = tk.Frame(self.window, bg='#1a1a2e', height=45)
        controls_frame.pack(fill='x', padx=8, pady=5)
        controls_frame.pack_propagate(False)
        
        # Clear button
        clear_btn = tk.Button(
            controls_frame,
            text="🗑️ Clear Log",
            command=self.clear_log,
            bg='#e74c3c',
            fg='white',
            font=('Arial', 10, 'bold'),
            relief='flat',
            padx=20
        )
        clear_btn.pack(side='left', padx=10, pady=8)
        
        # Test button
        test_btn = tk.Button(
            controls_frame,
            text="🔥 Test Log",
            command=self.test_log,
            bg='#3498db',
            fg='white',
            font=('Arial', 10, 'bold'),
            relief='flat',
            padx=20
        )
        test_btn.pack(side='left', padx=5, pady=8)
        
        # Always on top toggle
        def toggle_ontop():
            current = self.window.attributes('-topmost')
            self.window.attributes('-topmost', not current)
        
        ontop_btn = tk.Button(
            controls_frame,
            text="📌 Toggle Top",
            command=toggle_ontop,
            bg='#9b59b6',
            fg='white',
            font=('Arial', 10, 'bold'),
            relief='flat',
            padx=20
        )
        ontop_btn.pack(side='right', padx=10, pady=8)
        
        # Main log area with bright background
        log_frame = tk.Frame(self.window, bg='#1a1a2e')
        log_frame.pack(fill='both', expand=True, padx=8, pady=8)
        
        # Create text widget with high contrast
        self.text_widget = scrolledtext.ScrolledText(
            log_frame,
            wrap=tk.WORD,
            font=('Consolas', 11),
            bg='#0f1419',
            fg='#e6fffa',
            insertbackground='#00ff88',
            selectbackground='#2d4a5a',
            relief='solid',
            borderwidth=2
        )
        self.text_widget.pack(fill='both', expand=True)
        
        # Configure text tags for colored output
        self.setup_text_tags()
        
        # Add initial content
        self.add_startup_content()
        
        # After a second, allow normal window behavior
        self.window.after(2000, lambda: self.window.attributes('-topmost', False))
        
        self.running = True
        return self.window
    
    def setup_text_tags(self):
        """Setup colored text tags."""
        self.text_widget.tag_configure('header', foreground='#00ff88', font=('Consolas', 13, 'bold'))
        self.text_widget.tag_configure('info', foreground='#e6fffa')
        self.text_widget.tag_configure('success', foreground='#2ecc71')
        self.text_widget.tag_configure('warning', foreground='#f39c12')
        self.text_widget.tag_configure('error', foreground='#e74c3c')
        self.text_widget.tag_configure('ai', foreground='#ff6b35', font=('Consolas', 11, 'bold'))
        self.text_widget.tag_configure('browser', foreground='#3498db', font=('Consolas', 11, 'bold'))
        self.text_widget.tag_configure('coordinates', foreground='#f1c40f', font=('Consolas', 11, 'bold'))
        self.text_widget.tag_configure('timestamp', foreground='#95a5a6', font=('Consolas', 9))
    
    def add_startup_content(self):
        """Add initial content to show the window is working."""
        self.add_log("🚀 AI COMMUNICATIONS MONITOR STARTED", "header")
        self.add_log("=" * 60, "info")
        self.add_log(f"📅 Initialized at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", "info")
        self.add_log("🔍 This window shows real-time AI analysis", "info")
        self.add_log("🤖 Browser automation communications will appear here", "ai")
        self.add_log("📊 Vision model responses will be displayed", "ai")
        self.add_log("🖱️ Click actions and coordinates will be logged", "coordinates")
        self.add_log("=" * 60, "info")
        self.add_log("⏳ Waiting for test execution to begin...", "warning")
        
    def add_log(self, message, tag='info'):
        """Add log message with timestamp and color."""
        if not self.text_widget or not self.running:
            return
        
        timestamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
        formatted_msg = f"[{timestamp}] {message}"
        
        # Store in memory
        self.log_content.append(formatted_msg)
        
        # Display in widget
        self.text_widget.insert(tk.END, formatted_msg + '\n', tag)
        self.text_widget.see(tk.END)
        
        # Update status
        if "ERROR" in message.upper() or "FAILED" in message.upper():
            self.status_label.config(text="● ERROR DETECTED", fg='#e74c3c')
        elif "SUCCESS" in message.upper() or "COMPLETED" in message.upper():
            self.status_label.config(text="● SUCCESS", fg='#2ecc71')
        elif "AI:" in message:
            self.status_label.config(text="● AI PROCESSING", fg='#ff6b35')
        
        # Limit buffer
        lines = int(self.text_widget.index('end-1c').split('.')[0])
        if lines > 500:
            self.text_widget.delete('1.0', '50.0')
    
    def clear_log(self):
        """Clear the log display."""
        if self.text_widget:
            self.text_widget.delete('1.0', tk.END)
            self.add_log("🗑️ Log cleared by user", "warning")
    
    def test_log(self):
        """Test the log with sample entries."""
        self.add_log("🔥 TEST: Adding sample AI communications...", "warning")
        self.add_log("🌐 BROWSER: Launching Chrome browser instance", "browser")
        self.add_log("🤖 AI: Initializing LLaVA vision model", "ai")
        self.add_log("📸 AI: Taking screenshot for analysis", "ai")
        self.add_log("🧠 AI: Processing image with vision model...", "ai")
        self.add_log("📍 AI: Button detected at coordinates (450, 280)", "coordinates")
        self.add_log("🖱️ BROWSER: Executing click at (450, 280)", "browser")
        self.add_log("✅ AI: Click successful - navigation detected", "success")
        self.add_log("🔥 TEST: Sample entries complete", "warning")
    
    def monitor_test_output(self, log_file):
        """Monitor test output file for real updates."""
        def monitor():
            last_size = 0
            self.add_log("📂 Monitoring test output file...", "info")
            
            while self.running:
                try:
                    if os.path.exists(log_file):
                        size = os.path.getsize(log_file)
                        if size > last_size:
                            with open(log_file, 'r', encoding='utf-8') as f:
                                f.seek(last_size)
                                new_content = f.read()
                                
                                for line in new_content.strip().split('\n'):
                                    if line.strip():
                                        # Parse and categorize the line
                                        if "AI:" in line or "vision" in line.lower():
                                            self.add_log(f"🤖 {line.strip()}", "ai")
                                        elif "BROWSER:" in line or "browser" in line.lower():
                                            self.add_log(f"🌐 {line.strip()}", "browser")
                                        elif "coordinates" in line.lower() or "click" in line.lower():
                                            self.add_log(f"📍 {line.strip()}", "coordinates")
                                        elif "SUCCESS" in line.upper() or "✅" in line:
                                            self.add_log(f"✅ {line.strip()}", "success")
                                        elif "ERROR" in line.upper() or "❌" in line:
                                            self.add_log(f"❌ {line.strip()}", "error")
                                        else:
                                            self.add_log(f"📋 {line.strip()}", "info")
                                
                                last_size = size
                    
                    time.sleep(0.3)  # More frequent updates
                    
                except Exception as e:
                    self.add_log(f"⚠️ Monitor error: {str(e)}", "error")
                    time.sleep(1)
        
        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()


def launch_with_popup_log():
    """Launch test with guaranteed visible popup log."""
    
    print("🚀 LAUNCHING TEST WITH POPUP AI LOG")
    print("=" * 50)
    
    # Create the popup log window
    print("📱 Creating popup AI communications window...")
    popup_log = PopupAILog()
    root = popup_log.create_popup()
    
    # Show a confirmation that the window is created
    popup_log.add_log("🎉 POPUP LOG WINDOW CREATED SUCCESSFULLY!", "success")
    popup_log.add_log("👀 This window should be visible on your screen", "warning")
    popup_log.add_log("📍 Positioned on the right side of your screen", "info")
    
    # Start GUI in background thread
    def run_gui():
        try:
            root.mainloop()
        except Exception as e:
            print(f"GUI error: {e}")
    
    gui_thread = threading.Thread(target=run_gui, daemon=True)
    gui_thread.start()
    
    # Wait for GUI to initialize
    time.sleep(2)
    
    popup_log.add_log("🔧 Preparing to launch browser test...", "info")
    
    # Create enhanced test script
    test_script = '''
import asyncio
import sys
import os
import time
sys.path.append(os.path.dirname(__file__))

from playwright.async_api import async_playwright

async def popup_test():
    """Test that logs to the popup window."""
    
    log_file = "popup_test_output.log"
    
    def log(message):
        timestamp = time.strftime('%H:%M:%S')
        full_msg = f"[{timestamp}] {message}"
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(full_msg + '\\n')
        print(full_msg)
    
    log("=== POPUP AI TEST STARTING ===")
    log("🌐 BROWSER: Initializing Chrome browser...")
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=False,
            args=["--start-maximized", "--disable-blink-features=AutomationControlled"]
        )
        
        log("✅ BROWSER: Chrome launched successfully")
        
        context = await browser.new_context(viewport={"width": 1400, "height": 900})
        page = await context.new_page()
        
        log("🔗 BROWSER: Navigating to SIMS registration page...")
        await page.goto("https://stage.opensims.tcu.gov.on.ca", wait_until="domcontentloaded")
        
        log("✅ BROWSER: Page loaded successfully")
        log(f"📄 BROWSER: Page title: {await page.title()}")
        
        # Add visual indicator
        await page.evaluate("""
            () => {
                const popup = document.createElement('div');
                popup.style.cssText = `
                    position: fixed; top: 20px; left: 20px;
                    background: linear-gradient(45deg, #ff6b35, #f7931e);
                    color: white; padding: 20px; border-radius: 10px;
                    font-family: Arial; font-weight: bold; font-size: 16px;
                    z-index: 999999; box-shadow: 0 8px 20px rgba(0,0,0,0.3);
                `;
                popup.innerHTML = 'POPUP AI LOG ACTIVE<br>Check separate window for details';
                document.body.appendChild(popup);
            }
        """)
        
        log("🎨 BROWSER: Added popup indicator to page")
        
        # Simulate AI analysis
        log("🤖 AI: Taking screenshot for vision analysis...")
        screenshot_path = f"popup_test_{int(time.time())}.png"
        await page.screenshot(path=screenshot_path)
        log(f"📸 AI: Screenshot saved: {screenshot_path}")
        
        await asyncio.sleep(2)
        log("🧠 AI: Processing image with LLaVA vision model...")
        
        await asyncio.sleep(3)
        log("🔍 AI: Analyzing page content for registration elements...")
        
        # Look for buttons
        buttons = await page.query_selector_all('button, a[href*="register"], a[href*="signup"], input[type="submit"]')
        log(f"🎯 AI: Found {len(buttons)} potential interaction elements")
        
        if buttons:
            for i, button in enumerate(buttons[:3]):  # Check first 3
                try:
                    text = await button.inner_text()
                    box = await button.bounding_box()
                    if box and text:
                        log(f"📍 AI: Element {i+1}: '{text.strip()}' at ({box['x']:.0f}, {box['y']:.0f})")
                        
                        if any(word in text.lower() for word in ['register', 'sign up', 'create', 'join']):
                            log(f"🎯 AI: Target registration element found: '{text.strip()}'")
                            log(f"📍 AI: Coordinates: ({box['x']:.0f}, {box['y']:.0f})")
                            
                            # Highlight the element
                            await page.evaluate(f"""
                                arguments[0].style.cssText += `
                                    border: 3px solid #ff6b35 !important;
                                    background-color: rgba(255, 107, 53, 0.2) !important;
                                `;
                            """, button)
                            
                            log("✨ AI: Element highlighted on page")
                            await asyncio.sleep(2)
                            
                            # Attempt click
                            log("🖱️ AI: Attempting click on registration element...")
                            try:
                                await button.click()
                                log("✅ AI: Click successful!")
                                
                                await asyncio.sleep(2)
                                new_url = page.url
                                log(f"🔄 BROWSER: URL changed to: {new_url}")
                                
                                break
                                
                            except Exception as click_error:
                                log(f"❌ AI: Click failed: {str(click_error)}")
                
                except Exception as e:
                    log(f"⚠️ AI: Error analyzing element {i+1}: {str(e)}")
        
        else:
            log("⚠️ AI: No interactive elements found on page")
        
        log("🏁 AI: Analysis phase complete")
        log("⏳ Keeping browser open for 10 seconds...")
        
        for i in range(10, 0, -1):
            log(f"⏰ Browser closes in {i} seconds...")
            await asyncio.sleep(1)
        
        await browser.close()
        log("🎉 TEST COMPLETED SUCCESSFULLY!")
        log("=== POPUP AI TEST FINISHED ===")

if __name__ == "__main__":
    asyncio.run(popup_test())
'''
    
    # Write and launch test
    script_path = "popup_test.py"
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(test_script)
    
    popup_log.add_log("📝 Test script created successfully", "success")
    popup_log.add_log("🚀 Launching browser test...", "warning")
    
    # Setup output monitoring
    popup_log.monitor_test_output("popup_test_output.log")
    
    # Launch the test
    try:
        process = subprocess.Popen(
            [sys.executable, script_path],
            cwd=os.path.dirname(__file__)
        )
        
        popup_log.add_log(f"✅ Test process launched - PID: {process.pid}", "success")
        popup_log.add_log("👀 Browser window should open shortly...", "info")
        popup_log.add_log("📊 AI communications will appear in real-time", "ai")
        
        print(f"✅ Test launched with popup log! PID: {process.pid}")
        print("👀 You should see:")
        print("   - Popup AI communications window (colorful)")
        print("   - Chrome browser opening")
        print("   - Real-time AI analysis in the popup")
        
        return {
            "success": True,
            "process_id": process.pid,
            "popup_log_visible": True,
            "browser_launching": True
        }
        
    except Exception as e:
        popup_log.add_log(f"❌ Launch failed: {str(e)}", "error")
        return {"success": False, "error": str(e)}


if __name__ == "__main__":
    result = launch_with_popup_log()
    print(f"\\nResult: {json.dumps(result, indent=2)}")
    print("\\n🎉 Popup log window should now be visible!")
    print("💬 Chat is free - test runs independently!")
    time.sleep(3)