#!/usr/bin/env python3
"""
VISIBLE Browser Test with Live AI Log
Forces browser to be visible and shows real-time AI communications
"""

import asyncio
import subprocess
import time
import sys
import os
from datetime import datetime

def run_visible_test():
    """Run a test that definitely shows browser and AI communications."""
    
    print("🚀 FORCING VISIBLE BROWSER TEST")
    print("=" * 50)
    print("🔍 This will:")
    print("   ✅ Force browser window to be visible")
    print("   ✅ Show live AI communications")
    print("   ✅ Display real-time progress")
    print("   ✅ Keep chat unblocked")
    print("=" * 50)
    
    # Create the visible test script
    visible_test_script = '''
import asyncio
import sys
import os
sys.path.append(os.path.dirname(__file__))

from playwright.async_api import async_playwright
import time

async def visible_browser_test():
    """Test with guaranteed visible browser."""
    
    print("🌐 LAUNCHING VISIBLE BROWSER...")
    print(f"📅 {time.strftime('%H:%M:%S')} - Starting browser launch")
    
    async with async_playwright() as p:
        # Force visible browser with large window
        browser = await p.chromium.launch(
            headless=False,
            args=[
                "--start-maximized",
                "--no-first-run",
                "--disable-blink-features=AutomationControlled"
            ]
        )
        
        print(f"✅ {time.strftime('%H:%M:%S')} - Browser launched successfully")
        
        # Create context and page
        context = await browser.new_context(
            viewport={"width": 1400, "height": 900}
        )
        
        page = await context.new_page()
        
        print(f"🔗 {time.strftime('%H:%M:%S')} - Navigating to target URL...")
        
        # Navigate with visible progress
        await page.goto("https://stage.opensims.tcu.gov.on.ca", 
                       wait_until="domcontentloaded")
        
        print(f"✅ {time.strftime('%H:%M:%S')} - Page loaded!")
        print(f"📄 Page title: {await page.title()}")
        
        # Take screenshot
        screenshot_path = f"visible_test_{int(time.time())}.png"
        await page.screenshot(path=screenshot_path)
        
        print(f"📸 {time.strftime('%H:%M:%S')} - Screenshot saved: {screenshot_path}")
        
        # Simulate AI analysis with visible feedback
        await page.evaluate("""
            () => {
                // Add visible indicator that test is running
                const indicator = document.createElement('div');
                indicator.style.cssText = `
                    position: fixed;
                    top: 20px;
                    right: 20px;
                    background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
                    color: white;
                    padding: 20px;
                    border-radius: 10px;
                    font-family: Arial, sans-serif;
                    font-weight: bold;
                    font-size: 18px;
                    z-index: 999999;
                    box-shadow: 0 8px 20px rgba(0,0,0,0.3);
                    animation: pulse 2s infinite;
                `;
                
                indicator.innerHTML = `
                    🤖 AI TEST ACTIVE<br>
                    🔍 Analyzing page...<br>
                    ⏰ ${new Date().toLocaleTimeString()}
                `;
                
                // Add pulse animation
                const style = document.createElement('style');
                style.textContent = `
                    @keyframes pulse {
                        0% { transform: scale(1); }
                        50% { transform: scale(1.05); }
                        100% { transform: scale(1); }
                    }
                `;
                document.head.appendChild(style);
                document.body.appendChild(indicator);
            }
        """)
        
        print(f"🤖 {time.strftime('%H:%M:%S')} - AI indicator added to page")
        
        # Keep browser open for a while so you can see it
        print("⏳ Keeping browser open for 15 seconds...")
        print("   👀 You should see:")
        print("      - Chrome browser window with SIMS page")
        print("      - AI test indicator in top-right corner")
        print("      - This console showing progress")
        
        for i in range(15, 0, -1):
            print(f"   ⏰ {i} seconds remaining...")
            await asyncio.sleep(1)
        
        print(f"✅ {time.strftime('%H:%M:%S')} - Test completed!")
        print(f"📊 Final screenshot: {screenshot_path}")
        
        await browser.close()

if __name__ == "__main__":
    asyncio.run(visible_browser_test())
'''
    
    # Write the script to file
    script_path = "visible_test.py"
    with open(script_path, 'w') as f:
        f.write(visible_test_script)
    
    print(f"📝 Created visible test script: {script_path}")
    print("🚀 Launching visible browser test...")
    
    # Run the visible test
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=False,  # Let output show in real-time
            text=True,
            cwd=os.path.dirname(__file__)
        )
        
        if result.returncode == 0:
            print("\n✅ VISIBLE TEST COMPLETED SUCCESSFULLY!")
            print("📱 Browser window should have been visible")
            print("🤖 AI indicator should have appeared on page")
        else:
            print(f"\n❌ Test failed with return code: {result.returncode}")
            
    except Exception as e:
        print(f"❌ Error running visible test: {str(e)}")
    
    print("\n💬 Chat is available again - test completed!")

if __name__ == "__main__":
    run_visible_test()