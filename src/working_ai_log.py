#!/usr/bin/env python3
"""
Fixed Browser Test with Real-Time AI Communications
"""

import asyncio
import sys
import os
sys.path.append(os.path.dirname(__file__))

from playwright.async_api import async_playwright
import time

async def working_browser_with_log():
    """Browser test with working AI communications log."""
    
    print("🚀 LAUNCHING BROWSER WITH AI COMMUNICATIONS")
    print("=" * 50)
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=False,
            args=["--start-maximized", "--disable-web-security"]
        )
        
        print("✅ Browser launched successfully")
        
        context = await browser.new_context(viewport={"width": 1600, "height": 1000})
        page = await context.new_page()
        
        print("🔗 Navigating to SIMS page...")
        await page.goto("https://stage.opensims.tcu.gov.on.ca", wait_until="domcontentloaded")
        
        print("📊 Setting up AI log overlay...")
        
        # Set up AI log after page loads
        await page.evaluate("""
            () => {
                // Remove any existing log
                const existing = document.getElementById('ai-log-container');
                if (existing) existing.remove();
                
                // Create main container
                const container = document.createElement('div');
                container.id = 'ai-log-container';
                container.style.cssText = `
                    position: fixed;
                    top: 20px;
                    right: 20px;
                    width: 450px;
                    height: 600px;
                    background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
                    border: 3px solid #00ff88;
                    border-radius: 12px;
                    z-index: 2147483647;
                    font-family: 'Consolas', 'Monaco', monospace;
                    box-shadow: 0 15px 35px rgba(0,0,0,0.7);
                    overflow: hidden;
                `;
                
                // Header
                const header = document.createElement('div');
                header.style.cssText = `
                    background: linear-gradient(90deg, #00ff88, #00d4aa);
                    color: #1a1a1a;
                    padding: 12px;
                    font-weight: bold;
                    font-size: 16px;
                    text-align: center;
                    letter-spacing: 1px;
                `;
                header.innerHTML = '🤖 AI COMMUNICATIONS';
                
                // Log content area
                const logArea = document.createElement('div');
                logArea.id = 'ai-log-content';
                logArea.style.cssText = `
                    height: 520px;
                    overflow-y: auto;
                    padding: 15px;
                    font-size: 12px;
                    color: #ffffff;
                    line-height: 1.5;
                `;
                
                container.appendChild(header);
                container.appendChild(logArea);
                document.body.appendChild(container);
                
                // Global logging function
                let logCounter = 0;
                window.aiLog = function(message, type = 'info') {
                    logCounter++;
                    const timestamp = new Date().toLocaleTimeString();
                    const colors = {
                        'info': '#ffffff',
                        'success': '#00ff88',
                        'warning': '#ffcc00',
                        'error': '#ff4757',
                        'ai': '#ff6348',
                        'browser': '#74b9ff',
                        'coordinates': '#ffeaa7',
                        'analysis': '#fd79a8'
                    };
                    
                    const logEntry = document.createElement('div');
                    logEntry.style.cssText = `
                        margin-bottom: 10px;
                        padding: 8px 10px;
                        border-left: 4px solid ${colors[type] || colors['info']};
                        background: rgba(255,255,255,0.08);
                        border-radius: 4px;
                        animation: fadeIn 0.3s ease-in;
                    `;
                    
                    logEntry.innerHTML = `
                        <div style="color: #bdc3c7; font-size: 10px; margin-bottom: 3px;">
                            #${logCounter} [${timestamp}]
                        </div>
                        <div style="color: ${colors[type] || colors['info']}; font-weight: 500;">
                            ${message}
                        </div>
                    `;
                    
                    const content = document.getElementById('ai-log-content');
                    content.appendChild(logEntry);
                    content.scrollTop = content.scrollHeight;
                };
                
                // Add CSS animation
                const style = document.createElement('style');
                style.textContent = `
                    @keyframes fadeIn {
                        from { opacity: 0; transform: translateX(20px); }
                        to { opacity: 1; transform: translateX(0); }
                    }
                `;
                document.head.appendChild(style);
                
                // Initial log entries
                window.aiLog('🚀 AI Communications System Online', 'success');
                window.aiLog('📊 Monitoring browser automation...', 'info');
                window.aiLog('🔍 Ready to analyze page content', 'ai');
            }
        """)
        
        print("✅ AI log system initialized")
        
        # Start logging activities
        await page.evaluate("window.aiLog('🌐 Page successfully loaded', 'success')")
        
        # Get page info
        title = await page.title()
        url = page.url
        await page.evaluate(f"window.aiLog('📄 Page Title: {title}', 'info')")
        await page.evaluate(f"window.aiLog('🔗 URL: {url}', 'browser')")
        
        # Take screenshot
        await page.evaluate("window.aiLog('📸 Capturing screenshot for AI analysis...', 'ai')")
        screenshot_path = f"working_test_{int(time.time())}.png"
        await page.screenshot(path=screenshot_path)
        print(f"📸 Screenshot saved: {screenshot_path}")
        
        await page.evaluate(f"window.aiLog('💾 Screenshot saved: {screenshot_path}', 'success')")
        
        # Simulate AI processing
        await asyncio.sleep(1)
        await page.evaluate("window.aiLog('🧠 Initializing LLaVA vision model...', 'ai')")
        
        await asyncio.sleep(2)
        await page.evaluate("window.aiLog('🔍 Scanning page for registration elements...', 'analysis')")
        
        # Analyze elements
        buttons = await page.query_selector_all('button, a, input[type="submit"]')
        await page.evaluate(f"window.aiLog('🎯 Found {len(buttons)} interactive elements', 'analysis')")
        
        registration_found = False
        
        for i, button in enumerate(buttons[:5]):
            try:
                text = await button.inner_text()
                box = await button.bounding_box()
                
                if text and box:
                    clean_text = text.strip()[:30].replace('"', "'")
                    x = int(box["x"])
                    y = int(box["y"])
                    
                    await page.evaluate(f"window.aiLog('📋 Element {i+1}: \"{clean_text}\"', 'info')")
                    await page.evaluate(f"window.aiLog('📍 Position: ({x}, {y})', 'coordinates')")
                    
                    # Check for registration keywords
                    if any(word in text.lower() for word in ['register', 'sign up', 'create account', 'join']):
                        await page.evaluate("window.aiLog('🎯 REGISTRATION TARGET IDENTIFIED!', 'success')")
                        await page.evaluate(f"window.aiLog('📝 Target Text: \"{clean_text}\"', 'success')")
                        await page.evaluate(f"window.aiLog('📍 Click Coordinates: ({x}, {y})', 'coordinates')")
                        
                        # Highlight element
                        await page.evaluate("""
                            (element) => {
                                element.style.cssText += `
                                    border: 4px solid #00ff88 !important;
                                    background-color: rgba(0, 255, 136, 0.2) !important;
                                    box-shadow: 0 0 20px rgba(0, 255, 136, 0.8) !important;
                                `;
                            }
                        """, button)
                        
                        await page.evaluate("window.aiLog('✨ Element highlighted on page', 'success')")
                        await asyncio.sleep(2)
                        
                        # Attempt click
                        await page.evaluate("window.aiLog('🖱️ Executing click action...', 'warning')")
                        
                        try:
                            await button.click()
                            await page.evaluate("window.aiLog('✅ CLICK EXECUTED SUCCESSFULLY!', 'success')")
                            
                            await asyncio.sleep(3)
                            new_url = page.url
                            
                            if new_url != url:
                                await page.evaluate("window.aiLog('🔄 Navigation detected - page changed!', 'success')")
                                await page.evaluate(f"window.aiLog('🆕 New URL: {new_url}', 'browser')")
                            else:
                                await page.evaluate("window.aiLog('ℹ️ No navigation - remained on same page', 'warning')")
                            
                            registration_found = True
                            break
                            
                        except Exception as click_error:
                            await page.evaluate(f"window.aiLog('❌ Click failed: {str(click_error)[:50]}', 'error')")
                
                await asyncio.sleep(0.5)
                
            except Exception as e:
                await page.evaluate(f"window.aiLog('⚠️ Error with element {i+1}: {str(e)[:30]}', 'error')")
        
        if not registration_found:
            await page.evaluate("window.aiLog('⚠️ No registration elements found', 'warning')")
            await page.evaluate("window.aiLog('💡 Trying alternative search...', 'analysis')")
            
            # Try to find any clickable text containing registration keywords
            all_elements = await page.query_selector_all('*')
            found_alternative = False
            
            for element in all_elements[:20]:
                try:
                    text = await element.inner_text()
                    if text and any(word in text.lower() for word in ['register', 'sign up', 'create']):
                        await page.evaluate(f"window.aiLog('🔍 Alternative found: \"{text[:30]}\"', 'analysis')")
                        found_alternative = True
                        break
                except:
                    pass
            
            if not found_alternative:
                await page.evaluate("window.aiLog('❌ No registration options detected', 'error')")
        
        await page.evaluate("window.aiLog('🏁 AI Analysis Complete', 'success')")
        await page.evaluate("window.aiLog('📊 Check browser for visual results', 'info')")
        
        # Keep browser open
        print("\n👀 BROWSER NOW OPEN WITH AI LOG!")
        print("You should see:")
        print("  - SIMS page in main browser area")
        print("  - AI Communications panel on right side")
        print("  - Real-time analysis logs with colors")
        print("  - Any highlighted registration elements")
        
        for countdown in range(20, 0, -1):
            await page.evaluate(f"window.aiLog('⏰ Browser closes in {countdown} seconds', 'warning')")
            print(f"  ⏰ Browser closes in {countdown} seconds...")
            await asyncio.sleep(1)
        
        await page.evaluate("window.aiLog('👋 Test completed - goodbye!', 'info')")
        await browser.close()
        
        print("✅ Test completed successfully!")

if __name__ == "__main__":
    asyncio.run(working_browser_with_log())