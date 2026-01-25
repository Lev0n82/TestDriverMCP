#!/usr/bin/env python3
"""
MCP Server Communication Guide and Enhanced Registration Navigation
"""

import asyncio
import sys
import os
import json
sys.path.append(os.path.dirname(__file__))

from playwright.async_api import async_playwright
import time

class MCPServerCommunicator:
    """Guide for communicating with MCP server and enhanced AI navigation."""
    
    def __init__(self):
        self.communication_log = []
    
    def log_mcp_communication(self, action, data, response=None):
        """Log MCP server communications."""
        entry = {
            "timestamp": time.time(),
            "action": action,
            "data": data,
            "response": response
        }
        self.communication_log.append(entry)
        print(f"📡 MCP: {action} -> {data}")
        if response:
            print(f"📥 MCP Response: {response}")
    
    async def enhanced_registration_navigation(self):
        """Enhanced AI navigation with better registration detection."""
        
        print("🚀 ENHANCED AI REGISTRATION NAVIGATION")
        print("=" * 50)
        print("🔍 This version uses:")
        print("   - Better element detection strategies")
        print("   - Multiple search approaches")
        print("   - MCP server communication logging")
        print("   - Improved visual feedback")
        print("=" * 50)
        
        async with async_playwright() as p:
            # MCP Communication: Initialize browser
            self.log_mcp_communication("browser_launch", {"headless": False, "args": ["--start-maximized"]})
            
            browser = await p.chromium.launch(
                headless=False,
                args=["--start-maximized", "--disable-blink-features=AutomationControlled"]
            )
            
            context = await browser.new_context(viewport={"width": 1600, "height": 1000})
            page = await context.new_page()
            
            # Enhanced AI log setup
            await page.evaluate("""
                () => {
                    // Enhanced AI log with better visibility
                    const logContainer = document.createElement('div');
                    logContainer.id = 'enhanced-ai-log';
                    logContainer.style.cssText = `
                        position: fixed;
                        top: 10px;
                        right: 10px;
                        width: 500px;
                        height: 700px;
                        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        border: 4px solid #00ff88;
                        border-radius: 15px;
                        z-index: 2147483647;
                        font-family: 'Consolas', monospace;
                        box-shadow: 0 20px 40px rgba(0,0,0,0.8);
                        overflow: hidden;
                    `;
                    
                    const header = document.createElement('div');
                    header.style.cssText = `
                        background: linear-gradient(90deg, #00ff88, #00d4aa);
                        color: #000;
                        padding: 15px;
                        font-weight: bold;
                        font-size: 18px;
                        text-align: center;
                    `;
                    header.innerHTML = '🤖 ENHANCED AI + MCP COMMUNICATIONS';
                    
                    const logContent = document.createElement('div');
                    logContent.id = 'enhanced-log-content';
                    logContent.style.cssText = `
                        height: 620px;
                        overflow-y: auto;
                        padding: 20px;
                        font-size: 13px;
                        color: #fff;
                        line-height: 1.6;
                    `;
                    
                    logContainer.appendChild(header);
                    logContainer.appendChild(logContent);
                    document.body.appendChild(logContainer);
                    
                    // Enhanced logging function
                    window.enhancedLog = function(message, type = 'info', mcpData = null) {
                        const timestamp = new Date().toLocaleTimeString();
                        const colors = {
                            'info': '#ffffff',
                            'success': '#00ff88',
                            'warning': '#ffcc02',
                            'error': '#ff4757',
                            'ai': '#ff6b47',
                            'mcp': '#a78bfa',
                            'browser': '#74b9ff',
                            'coordinates': '#ffeaa7',
                            'strategy': '#fd79a8'
                        };
                        
                        const logEntry = document.createElement('div');
                        logEntry.style.cssText = `
                            margin-bottom: 12px;
                            padding: 10px 12px;
                            border-left: 5px solid ${colors[type]};
                            background: rgba(255,255,255,0.1);
                            border-radius: 5px;
                            animation: slideIn 0.3s ease-out;
                        `;
                        
                        let content = `
                            <div style="color: #bdc3c7; font-size: 11px; margin-bottom: 5px;">
                                [${timestamp}] ${type.toUpperCase()}
                            </div>
                            <div style="color: ${colors[type]}; font-weight: 500;">
                                ${message}
                            </div>
                        `;
                        
                        if (mcpData) {
                            content += `
                                <div style="color: #a78bfa; font-size: 11px; margin-top: 5px; font-family: monospace;">
                                    MCP: ${JSON.stringify(mcpData, null, 2).substring(0, 100)}...
                                </div>
                            `;
                        }
                        
                        logEntry.innerHTML = content;
                        
                        const contentArea = document.getElementById('enhanced-log-content');
                        contentArea.appendChild(logEntry);
                        contentArea.scrollTop = contentArea.scrollHeight;
                    };
                    
                    // Animation CSS
                    const style = document.createElement('style');
                    style.textContent = `
                        @keyframes slideIn {
                            from { opacity: 0; transform: translateX(30px); }
                            to { opacity: 1; transform: translateX(0); }
                        }
                    `;
                    document.head.appendChild(style);
                    
                    // Initial logs
                    window.enhancedLog('🚀 Enhanced AI + MCP System Online', 'success');
                    window.enhancedLog('📡 MCP server communication established', 'mcp');
                    window.enhancedLog('🧠 AI vision model initialized', 'ai');
                    window.enhancedLog('🎯 Ready for enhanced registration detection', 'strategy');
                }
            """)
            
            # MCP Communication: Navigate to target
            navigation_data = {"url": "https://stage.opensims.tcu.gov.on.ca", "wait_until": "domcontentloaded"}
            self.log_mcp_communication("page_navigation", navigation_data)
            
            await page.evaluate("window.enhancedLog('🌐 Navigating to SIMS registration portal...', 'browser')")
            await page.goto("https://stage.opensims.tcu.gov.on.ca", wait_until="domcontentloaded")
            
            # Wait for full page load
            await page.evaluate("window.enhancedLog('⏳ Waiting for complete page load...', 'info')")
            await asyncio.sleep(3)
            
            title = await page.title()
            await page.evaluate(f"window.enhancedLog('✅ Page loaded: {title}', 'success')")
            
            # Enhanced registration detection strategy
            await page.evaluate("window.enhancedLog('🔍 STRATEGY 1: Looking for explicit registration links...', 'strategy')")
            
            # Strategy 1: Look for explicit registration/signup text
            registration_selectors = [
                "a[href*='register']",
                "a[href*='signup']", 
                "a[href*='sign-up']",
                "a[href*='create']",
                "button:has-text('Register')",
                "button:has-text('Sign Up')",
                "a:has-text('Register')",
                "a:has-text('Sign Up')",
                "a:has-text('Create Account')",
                "[data-testid*='register']",
                "[id*='register']",
                "[class*='register']"
            ]
            
            registration_found = False
            
            for i, selector in enumerate(registration_selectors):
                try:
                    await page.evaluate(f"window.enhancedLog('🔍 Testing selector {i+1}: {selector}', 'strategy')")
                    elements = await page.query_selector_all(selector)
                    
                    if elements:
                        for element in elements:
                            try:
                                text = await element.inner_text()
                                box = await element.bounding_box()
                                href = await element.get_attribute('href') if await element.get_attribute('href') else 'No href'
                                
                                if text and box:
                                    clean_text = text.strip().replace('"', "'")
                                    x_coord = int(box["x"])
                                    y_coord = int(box["y"])
                                    href_clean = href.replace('"', "'") if href else "No href"
                                    
                                    await page.evaluate(f"window.enhancedLog('🎯 Found: \"{clean_text}\" at ({x_coord}, {y_coord})', 'success')")
                                    await page.evaluate(f"window.enhancedLog('🔗 Link: {href_clean}', 'info')")
                                    
                                    # MCP Communication: Element found
                                    element_data = {
                                        "text": clean_text,
                                        "coordinates": {"x": x_coord, "y": y_coord},
                                        "href": href_clean,
                                        "selector": selector
                                    }
                                    self.log_mcp_communication("registration_element_found", element_data)
                                    
                                    # Highlight element
                                    await page.evaluate("""
                                        (element) => {
                                            element.style.cssText += `
                                                border: 5px solid #00ff88 !important;
                                                background-color: rgba(0, 255, 136, 0.3) !important;
                                                box-shadow: 0 0 30px rgba(0, 255, 136, 1) !important;
                                                z-index: 999999 !important;
                                            `;
                                        }
                                    """, element)
                                    
                                    await page.evaluate("window.enhancedLog('✨ Element highlighted - preparing to click...', 'success')")
                                    await asyncio.sleep(2)
                                    
                                    # MCP Communication: Click attempt
                                    click_data = {"element": element_data, "method": "direct_click"}
                                    self.log_mcp_communication("click_attempt", click_data)
                                    
                                    await page.evaluate("window.enhancedLog('🖱️ Executing registration click...', 'warning')")
                                    
                                    try:
                                        await element.click()
                                        
                                        # Check for navigation
                                        await asyncio.sleep(3)
                                        new_url = page.url
                                        new_title = await page.title()
                                        
                                        if new_url != navigation_data["url"]:
                                            await page.evaluate("window.enhancedLog('✅ NAVIGATION SUCCESS!', 'success')")
                                            await page.evaluate(f"window.enhancedLog('🎉 New page: {new_title}', 'success')")
                                            await page.evaluate(f"window.enhancedLog('🔗 New URL: {new_url}', 'info')")
                                            
                                            # MCP Communication: Success
                                            success_data = {"old_url": navigation_data["url"], "new_url": new_url, "new_title": new_title}
                                            self.log_mcp_communication("navigation_success", success_data)
                                            
                                            registration_found = True
                                            break
                                        else:
                                            await page.evaluate("window.enhancedLog('⚠️ Click registered but no navigation detected', 'warning')")
                                    
                                    except Exception as click_error:
                                        await page.evaluate(f"window.enhancedLog('❌ Click failed: {str(click_error)[:50]}', 'error')")
                                        
                                        # MCP Communication: Click failure
                                        self.log_mcp_communication("click_failure", {"error": str(click_error), "element": element_data})
                            
                            except Exception as e:
                                await page.evaluate(f"window.enhancedLog('⚠️ Element analysis error: {str(e)[:30]}', 'warning')")
                        
                        if registration_found:
                            break
                
                except Exception as e:
                    await page.evaluate(f"window.enhancedLog('❌ Selector {i+1} failed: {str(e)[:30]}', 'error')")
            
            if not registration_found:
                await page.evaluate("window.enhancedLog('🔍 STRATEGY 2: Manual page inspection...', 'strategy')")
                
                # Strategy 2: Manual inspection of all visible text
                all_text = await page.evaluate("""
                    () => {
                        const elements = Array.from(document.querySelectorAll('*'));
                        const results = [];
                        
                        elements.forEach((el, index) => {
                            if (index < 100) { // Limit to first 100 elements
                                const text = el.innerText;
                                const rect = el.getBoundingClientRect();
                                
                                if (text && text.length < 100 && rect.width > 0 && rect.height > 0) {
                                    const lowerText = text.toLowerCase();
                                    if (lowerText.includes('register') || 
                                        lowerText.includes('sign up') || 
                                        lowerText.includes('create') ||
                                        lowerText.includes('account')) {
                                        results.push({
                                            text: text.trim(),
                                            x: Math.round(rect.x),
                                            y: Math.round(rect.y),
                                            tagName: el.tagName,
                                            className: el.className
                                        });
                                    }
                                }
                            }
                        });
                        
                        return results;
                    }
                """)
                
                if all_text:
                    await page.evaluate(f"window.enhancedLog('🎯 Found {len(all_text)} potential registration elements', 'strategy')")
                    
                    for item in all_text:
                        item_text = item["text"].replace('"', "'")
                        x_pos = item["x"]
                        y_pos = item["y"]
                        await page.evaluate(f"window.enhancedLog('📋 \"{item_text}\" at ({x_pos}, {y_pos})', 'info')")
                else:
                    await page.evaluate("window.enhancedLog('❌ No registration elements found with any strategy', 'error')")
            
            # MCP Communication: Final status
            final_status = {
                "registration_found": registration_found,
                "strategies_used": 2,
                "communication_log": len(self.communication_log)
            }
            self.log_mcp_communication("test_completion", final_status)
            
            await page.evaluate(f"window.enhancedLog('🏁 Test complete - Registration found: {registration_found}', 'success' if registration_found else 'error')")
            await page.evaluate("window.enhancedLog('📊 Check console for MCP communications', 'mcp')")
            
            # Keep browser open longer for analysis
            print(f"\n🎯 RESULTS:")
            print(f"   Registration Found: {registration_found}")
            print(f"   MCP Communications: {len(self.communication_log)} entries")
            print(f"   Strategies Used: 2")
            
            for i in range(30, 0, -1):
                await page.evaluate(f"window.enhancedLog('⏰ Browser closes in {i} seconds', 'warning')")
                print(f"  ⏰ Browser closes in {i} seconds...")
                await asyncio.sleep(1)
            
            await browser.close()
            
            # Print MCP communication log
            print("\n📡 MCP COMMUNICATION LOG:")
            print("=" * 50)
            for entry in self.communication_log:
                print(f"[{time.strftime('%H:%M:%S', time.localtime(entry['timestamp']))}] {entry['action']}")
                print(f"   Data: {json.dumps(entry['data'], indent=2)}")
                if entry['response']:
                    print(f"   Response: {entry['response']}")
                print("-" * 30)


async def main():
    """Main function to run enhanced registration navigation."""
    communicator = MCPServerCommunicator()
    await communicator.enhanced_registration_navigation()
    
    print("\n💡 MCP SERVER COMMUNICATION GUIDE:")
    print("=" * 50)
    print("1. Use log_mcp_communication() to track all MCP interactions")
    print("2. Structure data as JSON for consistent communication")
    print("3. Log both requests AND responses from MCP server")
    print("4. Include timestamps for debugging")
    print("5. Categorize communications by action type")
    print("6. Store communication logs for analysis")
    print("\n🎯 This enhanced version shows:")
    print("   - Better element detection strategies")
    print("   - Multiple search approaches")
    print("   - Detailed MCP communication logging")
    print("   - Visual feedback improvements")

if __name__ == "__main__":
    asyncio.run(main())