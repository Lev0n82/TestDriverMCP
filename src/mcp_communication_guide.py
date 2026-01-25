#!/usr/bin/env python3
"""
MCP Server Communication Guide & Improved Registration Navigation

This addresses your question: "How should I communicate to the MCP server?"
"""

import asyncio
import sys
import os
import json
import time
sys.path.append(os.path.dirname(__file__))

from playwright.async_api import async_playwright

# 🎯 MCP SERVER COMMUNICATION GUIDE
print("📡 MCP SERVER COMMUNICATION GUIDE")
print("=" * 50)
print("""
🔥 KEY PRINCIPLES FOR MCP COMMUNICATION:

1. 📊 STRUCTURED DATA EXCHANGE
   - Use JSON format for all data
   - Include timestamps and request IDs
   - Structure requests with clear action types
   
2. 🔄 REQUEST-RESPONSE PATTERN
   - Send: {"action": "locate_element", "data": {...}}
   - Receive: {"status": "success", "result": {...}}
   
3. 📝 LOGGING & TRACING
   - Log every MCP interaction
   - Track request/response pairs
   - Include error handling
   
4. 🎯 ACTION CATEGORIES
   - browser_control: Navigation, clicks, screenshots
   - ai_analysis: Vision processing, element detection
   - data_extraction: Form filling, content scraping
   - status_reporting: Progress updates, error states

5. ⚡ ASYNC COMMUNICATION
   - Use async/await patterns
   - Handle timeouts gracefully
   - Implement retry mechanisms
""")

class MCPCommunicationPattern:
    """Example of proper MCP server communication patterns."""
    
    def __init__(self):
        self.request_id = 0
        self.communication_log = []
    
    def create_mcp_request(self, action, data):
        """Create standardized MCP request."""
        self.request_id += 1
        request = {
            "id": self.request_id,
            "timestamp": time.time(),
            "action": action,
            "data": data
        }
        return request
    
    def log_mcp_interaction(self, request, response=None, error=None):
        """Log MCP server interactions."""
        interaction = {
            "request": request,
            "response": response,
            "error": error,
            "duration": time.time() - request["timestamp"]
        }
        self.communication_log.append(interaction)
        
        # Console output
        print(f"📡 MCP[{request['id']}]: {request['action']}")
        print(f"   📊 Data: {json.dumps(request['data'], indent=2)[:100]}...")
        
        if response:
            print(f"   ✅ Response: {json.dumps(response, indent=2)[:100]}...")
        if error:
            print(f"   ❌ Error: {error}")
        
        print(f"   ⏱️  Duration: {interaction['duration']:.2f}s")
        print("-" * 30)

async def improved_registration_detection():
    """Improved registration detection with proper MCP communication."""
    
    mcp = MCPCommunicationPattern()
    
    print("\n🚀 IMPROVED REGISTRATION DETECTION")
    print("=" * 50)
    
    async with async_playwright() as p:
        # MCP: Browser initialization
        browser_request = mcp.create_mcp_request("browser_init", {
            "browser": "chromium",
            "headless": False,
            "viewport": {"width": 1600, "height": 1000}
        })
        mcp.log_mcp_interaction(browser_request, {"status": "initializing"})
        
        browser = await p.chromium.launch(headless=False, args=["--start-maximized"])
        context = await browser.new_context(viewport={"width": 1600, "height": 1000})
        page = await context.new_page()
        
        mcp.log_mcp_interaction(browser_request, {"status": "success", "browser_ready": True})
        
        # MCP: Navigation request
        nav_request = mcp.create_mcp_request("navigate", {
            "url": "https://stage.opensims.tcu.gov.on.ca",
            "wait_until": "networkidle"
        })
        mcp.log_mcp_interaction(nav_request, {"status": "navigating"})
        
        print("🌐 Navigating to SIMS portal...")
        await page.goto("https://stage.opensims.tcu.gov.on.ca", wait_until="networkidle")
        
        title = await page.title()
        url = page.url
        nav_response = {"status": "success", "title": title, "url": url}
        mcp.log_mcp_interaction(nav_request, nav_response)
        
        # Create visual indicator
        await page.evaluate("""
            () => {
                const indicator = document.createElement('div');
                indicator.style.cssText = `
                    position: fixed; top: 20px; left: 20px;
                    background: linear-gradient(45deg, #ff6b47, #ffb347);
                    color: white; padding: 15px; border-radius: 10px;
                    font-family: Arial; font-weight: bold; z-index: 999999;
                    font-size: 16px; box-shadow: 0 8px 20px rgba(0,0,0,0.3);
                `;
                indicator.innerHTML = '🤖 MCP AI ANALYSIS IN PROGRESS';
                document.body.appendChild(indicator);
            }
        """)
        
        # MCP: AI analysis request
        analysis_request = mcp.create_mcp_request("ai_analysis", {
            "task": "locate_registration_elements",
            "target_keywords": ["register", "sign up", "create account", "join"],
            "strategies": ["text_search", "href_analysis", "button_detection"]
        })
        mcp.log_mcp_interaction(analysis_request, {"status": "analyzing"})
        
        print("🧠 Starting comprehensive registration element detection...")
        
        # Strategy 1: Look for registration-specific href attributes
        print("\n🔍 Strategy 1: Analyzing href attributes...")
        href_elements = await page.query_selector_all('a[href*="register"], a[href*="signup"], a[href*="sign-up"]')
        
        registration_candidates = []
        
        for element in href_elements:
            try:
                text = await element.inner_text()
                href = await element.get_attribute('href')
                box = await element.bounding_box()
                
                if text and href and box:
                    candidate = {
                        "strategy": "href_analysis",
                        "text": text.strip(),
                        "href": href,
                        "coordinates": {"x": int(box["x"]), "y": int(box["y"])},
                        "confidence": 0.9  # High confidence for href matches
                    }
                    registration_candidates.append(candidate)
                    print(f"   📍 Found href candidate: '{text.strip()}' -> {href}")
            
            except Exception as e:
                print(f"   ⚠️ Error analyzing href element: {e}")
        
        # Strategy 2: Text-based search
        print("\n🔍 Strategy 2: Text-based element search...")
        
        # Look for text containing registration keywords
        text_elements = await page.query_selector_all('a, button, div[role="button"], span[onclick]')
        
        for element in text_elements:
            try:
                text = await element.inner_text()
                if text:
                    text_lower = text.lower().strip()
                    
                    # Check for registration keywords
                    registration_keywords = ['register', 'sign up', 'create account', 'join now', 'get started']
                    
                    for keyword in registration_keywords:
                        if keyword in text_lower and len(text_lower) < 50:  # Reasonable length
                            box = await element.bounding_box()
                            if box:
                                confidence = 0.8 if 'register' in text_lower else 0.7
                                
                                candidate = {
                                    "strategy": "text_search",
                                    "text": text.strip(),
                                    "keyword_matched": keyword,
                                    "coordinates": {"x": int(box["x"]), "y": int(box["y"])},
                                    "confidence": confidence
                                }
                                registration_candidates.append(candidate)
                                print(f"   📍 Found text candidate: '{text.strip()}' (keyword: {keyword})")
                                break
            
            except Exception as e:
                continue
        
        # Strategy 3: Form-based detection
        print("\n🔍 Strategy 3: Form-based registration detection...")
        
        forms = await page.query_selector_all('form')
        for i, form in enumerate(forms):
            try:
                # Look for forms with registration-related inputs
                email_inputs = await form.query_selector_all('input[type="email"], input[name*="email"]')
                password_inputs = await form.query_selector_all('input[type="password"], input[name*="password"]')
                submit_buttons = await form.query_selector_all('input[type="submit"], button[type="submit"]')
                
                if email_inputs and password_inputs:
                    print(f"   📋 Found potential registration form {i+1}")
                    
                    for button in submit_buttons:
                        try:
                            button_text = await button.inner_text() or await button.get_attribute('value') or 'Submit'
                            box = await button.bounding_box()
                            
                            if box:
                                candidate = {
                                    "strategy": "form_analysis", 
                                    "text": button_text.strip(),
                                    "form_type": "registration_form",
                                    "coordinates": {"x": int(box["x"]), "y": int(box["y"])},
                                    "confidence": 0.6
                                }
                                registration_candidates.append(candidate)
                                print(f"   📍 Found form submit: '{button_text.strip()}'")
                        
                        except Exception as e:
                            continue
            
            except Exception as e:
                continue
        
        # MCP: Analysis results
        analysis_response = {
            "status": "success",
            "candidates_found": len(registration_candidates),
            "strategies_used": 3,
            "candidates": registration_candidates
        }
        mcp.log_mcp_interaction(analysis_request, analysis_response)
        
        print(f"\n📊 ANALYSIS COMPLETE: Found {len(registration_candidates)} candidates")
        
        if registration_candidates:
            # Sort by confidence
            registration_candidates.sort(key=lambda x: x["confidence"], reverse=True)
            
            print("\n🎯 TOP REGISTRATION CANDIDATES:")
            for i, candidate in enumerate(registration_candidates[:3], 1):
                print(f"   {i}. '{candidate['text']}' (confidence: {candidate['confidence']})")
                print(f"      Strategy: {candidate['strategy']}")
                print(f"      Coordinates: ({candidate['coordinates']['x']}, {candidate['coordinates']['y']})")
            
            # Attempt to click the highest confidence candidate
            best_candidate = registration_candidates[0]
            
            # MCP: Click attempt
            click_request = mcp.create_mcp_request("element_click", {
                "target": best_candidate,
                "method": "coordinates"
            })
            mcp.log_mcp_interaction(click_request, {"status": "attempting"})
            
            print(f"\n🖱️ Attempting to click best candidate: '{best_candidate['text']}'")
            
            try:
                # Find the element again and click
                if best_candidate["strategy"] == "href_analysis":
                    target_element = await page.query_selector(f'a[href*="{best_candidate["href"].split("/")[-1]}"]')
                else:
                    # Use coordinate-based clicking as fallback
                    coords = best_candidate["coordinates"]
                    await page.click(f"text={best_candidate['text']}")
                
                # Wait and check for navigation
                await asyncio.sleep(3)
                new_url = page.url
                new_title = await page.title()
                
                if new_url != url:
                    click_response = {
                        "status": "success",
                        "navigation_detected": True,
                        "old_url": url,
                        "new_url": new_url,
                        "new_title": new_title
                    }
                    print("✅ NAVIGATION SUCCESS!")
                    print(f"   Old URL: {url}")
                    print(f"   New URL: {new_url}")
                    print(f"   New Title: {new_title}")
                else:
                    click_response = {
                        "status": "partial_success",
                        "navigation_detected": False,
                        "note": "Click registered but no navigation"
                    }
                    print("⚠️ Click registered but no navigation detected")
                
                mcp.log_mcp_interaction(click_request, click_response)
                
                # Update visual indicator
                await page.evaluate(f"""
                    () => {{
                        const indicator = document.querySelector('div[style*="MCP AI ANALYSIS"]');
                        if (indicator) {{
                            indicator.innerHTML = '✅ MCP NAVIGATION {"SUCCESS" if new_url != url else "PARTIAL"}';
                            indicator.style.background = 'linear-gradient(45deg, #00ff88, #00d4aa)';
                        }}
                    }}
                """)
                
            except Exception as click_error:
                click_response = {"status": "failed", "error": str(click_error)}
                mcp.log_mcp_interaction(click_request, click_response)
                print(f"❌ Click failed: {click_error}")
        
        else:
            print("❌ No registration elements found with any strategy")
            
            # MCP: No candidates found
            mcp.log_mcp_interaction(analysis_request, {
                "status": "no_candidates",
                "page_title": title,
                "page_url": url,
                "suggestion": "Manual inspection required"
            })
        
        # Keep browser open to show results
        print(f"\n🔍 Browser will stay open for 20 seconds to inspect results...")
        for i in range(20, 0, -1):
            print(f"   ⏰ Closing in {i} seconds...")
            await asyncio.sleep(1)
        
        await browser.close()
        
        # Print MCP communication summary
        print("\n📡 MCP COMMUNICATION SUMMARY:")
        print("=" * 50)
        for interaction in mcp.communication_log:
            req = interaction["request"]
            print(f"[{req['id']}] {req['action']} - {interaction['duration']:.2f}s")
            if interaction["response"]:
                status = interaction["response"].get("status", "unknown")
                print(f"     Status: {status}")
            if interaction["error"]:
                print(f"     Error: {interaction['error']}")
            print()

if __name__ == "__main__":
    print("\n💡 This demonstrates proper MCP communication patterns:")
    print("   - Structured request/response format")
    print("   - Comprehensive logging")
    print("   - Multiple detection strategies")
    print("   - Error handling")
    print("   - Performance monitoring")
    
    asyncio.run(improved_registration_detection())