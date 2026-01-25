#!/usr/bin/env python3
"""
Simple Visible Browser Test
"""

import asyncio
import sys
import os
sys.path.append(os.path.dirname(__file__))

from playwright.async_api import async_playwright
import time

async def visible_browser_test():
    """Test with guaranteed visible browser."""
    
    print("LAUNCHING VISIBLE BROWSER...")
    print("Starting browser launch at", time.strftime('%H:%M:%S'))
    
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
        
        print("Browser launched successfully at", time.strftime('%H:%M:%S'))
        
        # Create context and page
        context = await browser.new_context(
            viewport={"width": 1400, "height": 900}
        )
        
        page = await context.new_page()
        
        print("Navigating to target URL at", time.strftime('%H:%M:%S'))
        
        # Navigate with visible progress
        await page.goto("https://stage.opensims.tcu.gov.on.ca", 
                       wait_until="domcontentloaded")
        
        print("Page loaded at", time.strftime('%H:%M:%S'))
        print("Page title:", await page.title())
        
        # Take screenshot
        screenshot_path = f"visible_test_{int(time.time())}.png"
        await page.screenshot(path=screenshot_path)
        
        print("Screenshot saved:", screenshot_path, "at", time.strftime('%H:%M:%S'))
        
        # Add visible indicator that test is running
        await page.evaluate("""
            () => {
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
                    AI TEST ACTIVE<br>
                    Analyzing page...<br>
                    Time: ${new Date().toLocaleTimeString()}
                `;
                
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
        
        print("AI indicator added to page at", time.strftime('%H:%M:%S'))
        
        # Keep browser open for a while so you can see it
        print("Keeping browser open for 15 seconds...")
        print("You should see:")
        print("  - Chrome browser window with SIMS page")
        print("  - AI test indicator in top-right corner")
        print("  - This console showing progress")
        
        for i in range(15, 0, -1):
            print(f"  {i} seconds remaining...")
            await asyncio.sleep(1)
        
        print("Test completed at", time.strftime('%H:%M:%S'))
        print("Final screenshot:", screenshot_path)
        
        await browser.close()

if __name__ == "__main__":
    asyncio.run(visible_browser_test())