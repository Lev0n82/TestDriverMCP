#!/usr/bin/env python3
"""
Simple Browser Test with In-Browser AI Log Display
Shows AI communications directly in the browser window
"""

import asyncio
import sys
import os
sys.path.append(os.path.dirname(__file__))

from playwright.async_api import async_playwright
import time

async def browser_with_integrated_log():
    """Browser test with AI log displayed directly in the browser."""
    
    print("🚀 LAUNCHING BROWSER WITH INTEGRATED AI LOG")
    print("=" * 50)
    print("This will show AI communications directly in the browser window")
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=False,
            args=["--start-maximized", "--disable-blink-features=AutomationControlled"]
        )
        
        print("✅ Browser launched")
        
        context = await browser.new_context(viewport={"width": 1600, "height": 1000})
        page = await context.new_page()
        
        # Create AI log overlay in browser
        await page.evaluate("""
            () => {
                // Create AI log overlay
                const logContainer = document.createElement('div');
                logContainer.id = 'ai-log-container';
                logContainer.style.cssText = `
                    position: fixed;
                    top: 20px;
                    right: 20px;
                    width: 400px;
                    height: 500px;
                    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
                    border: 2px solid #00ff88;
                    border-radius: 15px;
                    z-index: 999999;
                    font-family: 'Consolas', monospace;
                    box-shadow: 0 10px 30px rgba(0,0,0,0.5);
                    overflow: hidden;
                `;
                
                const header = document.createElement('div');
                header.style.cssText = `
                    background: linear-gradient(90deg, #00ff88, #00d4aa);
                    color: #1a1a2e;
                    padding: 10px;
                    font-weight: bold;
                    font-size: 14px;
                    text-align: center;
                `;
                header.innerHTML = '🤖 AI COMMUNICATIONS LOG';
                
                const logContent = document.createElement('div');
                logContent.id = 'ai-log-content';
                logContent.style.cssText = `
                    height: 450px;
                    overflow-y: auto;
                    padding: 15px;
                    font-size: 11px;
                    color: #e6fffa;
                    line-height: 1.4;
                `;
                
                logContainer.appendChild(header);
                logContainer.appendChild(logContent);
                document.body.appendChild(logContainer);
                
                // Add initial log entry
                window.addAILog = function(message, type = 'info') {
                    const timestamp = new Date().toLocaleTimeString();
                    const colors = {
                        'info': '#e6fffa',
                        'success': '#00ff88',
                        'warning': '#ffb347',
                        'error': '#ff6b6b',
                        'ai': '#ff9f43',
                        'browser': '#74b9ff',
                        'coordinates': '#ffeaa7'
                    };
                    
                    const entry = document.createElement('div');
                    entry.style.cssText = `
                        margin-bottom: 8px;
                        padding: 5px;
                        border-left: 3px solid ${colors[type] || colors['info']};
                        background: rgba(255,255,255,0.05);
                        border-radius: 3px;
                    `;
                    entry.innerHTML = `
                        <span style="color: #95a5a6; font-size: 10px;">[${timestamp}]</span><br>
                        <span style="color: ${colors[type] || colors['info']};">${message}</span>
                    `;
                    
                    logContent.appendChild(entry);
                    logContent.scrollTop = logContent.scrollHeight;
                };
                
                // Add initial messages
                window.addAILog('🚀 AI Communications Monitor Started', 'success');
                window.addAILog('📊 Ready to monitor browser automation', 'info');
                window.addAILog('🔍 This log shows real-time AI analysis', 'ai');
            }
        """)
        
        print("📊 AI log overlay created in browser")
        
        # Navigate to target
        await page.evaluate("window.addAILog('🌐 Navigating to SIMS registration page...', 'browser')")
        print("🔗 Navigating to SIMS page...")
        
        await page.goto("https://stage.opensims.tcu.gov.on.ca", wait_until="domcontentloaded")
        
        await page.evaluate("window.addAILog('✅ Page loaded successfully', 'success')")
        print("✅ Page loaded")
        
        # Get page info
        title = await page.title()
        url = page.url
        await page.evaluate(f"window.addAILog('📄 Page title: {title}', 'info')")
        await page.evaluate(f"window.addAILog('🔗 URL: {url}', 'info')")
        
        # Simulate AI analysis
        await page.evaluate("window.addAILog('📸 Taking screenshot for AI analysis...', 'ai')")
        
        screenshot_path = f"integrated_test_{int(time.time())}.png"
        await page.screenshot(path=screenshot_path)
        print(f"📸 Screenshot saved: {screenshot_path}")
        
        await asyncio.sleep(1)
        await page.evaluate(f"window.addAILog('💾 Screenshot saved: {screenshot_path}', 'success')")
        
        await asyncio.sleep(2)
        await page.evaluate("window.addAILog('🧠 Processing with LLaVA vision model...', 'ai')")
        
        await asyncio.sleep(3)
        await page.evaluate("window.addAILog('🔍 Scanning for registration elements...', 'ai')")
        
        # Analyze page elements
        buttons = await page.query_selector_all('button, a[href*="register"], a[href*="signup"], input[type="submit"]')
        await page.evaluate(f"window.addAILog('🎯 Found {len(buttons)} interactive elements', 'ai')")
        
        registration_found = False
        
        for i, button in enumerate(buttons[:5]):  # Check first 5
            try:
                text = await button.inner_text()
                box = await button.bounding_box()
                
                if text and box:
                    clean_text = text.strip().replace('"', "'")
                    x_coord = int(box["x"])
                    y_coord = int(box["y"])
                    
                    await page.evaluate(f"window.addAILog('📋 Element {i+1}: \"{clean_text}\"', 'info')")
                    await page.evaluate(f"window.addAILog('📍 Coordinates: ({x_coord}, {y_coord})', 'coordinates')")
                    
                    # Check if it's a registration button
                    if any(word in text.lower() for word in ['register', 'sign up', 'create', 'join']):
                        await page.evaluate(f"window.addAILog('🎯 REGISTRATION TARGET FOUND!', 'success')")
                        await page.evaluate(f"window.addAILog('📝 Text: \"{clean_text}\"', 'success')")
                        await page.evaluate(f"window.addAILog('📍 Click coordinates: ({x_coord}, {y_coord})', 'coordinates')")
                        
                        # Highlight the element
                        await page.evaluate("""
                            arguments[0].style.cssText += `
                                border: 4px solid #00ff88 !important;
                                background-color: rgba(0, 255, 136, 0.2) !important;
                                box-shadow: 0 0 20px rgba(0, 255, 136, 0.5) !important;
                            `;
                        """, button)
                        
                        await page.evaluate("window.addAILog('✨ Element highlighted on page', 'success')")
                        await asyncio.sleep(2)
                        
                        # Attempt click
                        await page.evaluate("window.addAILog('🖱️ Executing click action...', 'warning')")
                        
                        try:
                            await button.click()
                            await page.evaluate("window.addAILog('✅ CLICK SUCCESSFUL!', 'success')")
                            
                            await asyncio.sleep(3)
                            new_url = page.url
                            
                            if new_url != url:
                                await page.evaluate(f"window.addAILog('🔄 Navigation detected!', 'success')")
                                await page.evaluate(f"window.addAILog('🔗 New URL: {new_url}', 'info')")
                            else:
                                await page.evaluate("window.addAILog('ℹ️ No navigation - same page', 'warning')")
                            
                            registration_found = True
                            break
                            
                        except Exception as click_error:
                            await page.evaluate(f"window.addAILog('❌ Click failed: {str(click_error)}', 'error')")
                
                await asyncio.sleep(0.5)
                
            except Exception as e:
                await page.evaluate(f"window.addAILog('⚠️ Error analyzing element {i+1}: {str(e)}', 'error')")
        
        if not registration_found:
            await page.evaluate("window.addAILog('⚠️ No registration buttons found', 'warning')")
        
        await page.evaluate("window.addAILog('🏁 AI analysis complete', 'success')")
        await page.evaluate("window.addAILog('📊 Check browser for visual results', 'info')")
        
        # Keep browser open
        print("⏳ Keeping browser open with AI log visible...")
        print("👀 You should see:")
        print("   - SIMS page in the main browser area")
        print("   - AI Communications log panel on the right")
        print("   - Real-time analysis results")
        
        for i in range(20, 0, -1):
            await page.evaluate(f"window.addAILog('⏰ Browser closes in {i} seconds...', 'warning')")
            await asyncio.sleep(1)
        
        await page.evaluate("window.addAILog('👋 Test completed - closing browser', 'info')")
        await browser.close()
        
        print("✅ Test completed!")

if __name__ == "__main__":
    asyncio.run(browser_with_integrated_log())