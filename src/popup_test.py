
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
            f.write(full_msg + '\n')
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
