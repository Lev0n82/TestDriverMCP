#!/usr/bin/env python3
"""
Interactive Browser Session for Ontario SIMS Registration
Uses TestDriver MCP Framework with Ollama integration
"""

import asyncio
import sys
import os
from typing import Optional

# Add src to path for imports
sys.path.append(os.path.dirname(__file__))

from execution.playwright_driver import PlaywrightDriver
from vision.local_vlm_adapter import OllamaVLMAdapter
from PIL import Image
from io import BytesIO


async def interactive_registration_session():
    """Launch interactive browser for Ontario SIMS registration."""
    
    print("🚀 TestDriver MCP Framework - Interactive Registration Session")
    print("📍 Target: https://stage.opensims.tcu.gov.on.ca")
    print("🧠 AI Vision: Ollama + LLaVA")
    print("-" * 60)
    
    # Configure browser for interactive mode
    browser_config = {
        'browser': 'chromium',
        'headless': False,      # Show browser window
        'slow_mo': 500,         # Half-second delays
        'timeout': 30000,       # 30-second timeout
        'viewport': {'width': 1920, 'height': 1080}
    }
    
    # Configure Ollama vision adapter
    vision_config = {
        'host': 'http://localhost:11434',
        'model': 'llava',
        'timeout': 60
    }
    
    driver = None
    vision_adapter = None
    
    try:
        # Initialize components
        print("🔧 Initializing browser driver...")
        driver = PlaywrightDriver(browser_config)
        await driver.initialize()
        
        print("🧠 Initializing Ollama vision adapter...")
        vision_adapter = OllamaVLMAdapter(vision_config)
        
        print("✅ Components initialized successfully")
        print()
        
        # Navigate to Ontario SIMS
        print("🌐 Navigating to Ontario SIMS staging site...")
        await driver.navigate('https://stage.opensims.tcu.gov.on.ca', wait_until='networkidle')
        print("✅ Page loaded successfully")
        
        # Take initial screenshot and analyze
        print("📸 Taking screenshot for AI analysis...")
        screenshot_bytes = await driver.take_screenshot()
        
        # Convert bytes to PIL Image for vision adapter
        screenshot_image = Image.open(BytesIO(screenshot_bytes))
        
        # Use Ollama to analyze the page
        print("🧠 Analyzing page with Ollama LLaVA...")
        analysis_result = await vision_adapter.locate_element(
            screenshot_image, 
            "registration link or sign up button"
        )
        
        print(f"🔍 AI Analysis Result:")
        print(f"   Found: {analysis_result.get('found', False)}")
        print(f"   Confidence: {analysis_result.get('confidence', 0):.2f}")
        print(f"   Description: {analysis_result.get('characteristics', 'N/A')}")
        print()
        
        # Interactive mode instructions
        print("👆 INTERACTIVE MODE ACTIVE")
        print("=" * 40)
        print("Browser is now open and ready for manual interaction.")
        print()
        print("REGISTRATION STEPS:")
        print("1. Look for 'Register', 'Sign Up', or 'Create Account' link")
        print("2. Click on the registration/signup link")
        print("3. Fill out the registration form with:")
        print("   - Username/Email")
        print("   - Password (meet requirements)")
        print("   - Personal information as required")
        print("   - Accept terms and conditions")
        print("4. Complete any verification steps")
        print("5. Verify successful registration")
        print()
        print("Current page analysis suggests:")
        if analysis_result.get('found'):
            print(f"✅ Registration element detected with {analysis_result.get('confidence', 0):.1%} confidence")
            coords = analysis_result.get('coordinates', {})
            if coords:
                print(f"   Location: x={coords.get('x', 0):.1%}, y={coords.get('y', 0):.1%}")
        else:
            print("⚠️  Registration element not immediately visible")
            print("   Look around the page or try different terms")
        print()
        print("Press Enter when registration is complete to analyze results...")
        
        # Wait for user to complete registration
        input()
        
        # Final analysis
        print()
        print("📸 Taking final screenshot for analysis...")
        final_screenshot_bytes = await driver.take_screenshot()
        final_screenshot_image = Image.open(BytesIO(final_screenshot_bytes))
        
        # Analyze final state
        success_analysis = await vision_adapter.locate_element(
            final_screenshot_image,
            "success message, welcome message, or confirmation"
        )
        
        print("🧠 Final Page Analysis:")
        print(f"   Success indicators found: {success_analysis.get('found', False)}")
        print(f"   Confidence: {success_analysis.get('confidence', 0):.2f}")
        print(f"   Page status: {success_analysis.get('characteristics', 'Unknown')}")
        
        if success_analysis.get('found') and success_analysis.get('confidence', 0) > 0.7:
            print("🎉 Registration appears to have been successful!")
        else:
            print("⚠️  Registration status unclear - manual verification recommended")
        
    except Exception as e:
        print(f"❌ Error occurred: {str(e)}")
        print("Check that:")
        print("- Ollama is running (http://localhost:11434)")
        print("- LLaVA model is available")
        print("- Internet connection is working")
        
    finally:
        if driver:
            print()
            print("🛑 Shutting down browser...")
            await driver.shutdown()
        print("✅ Session ended")


if __name__ == "__main__":
    # Run the interactive session
    asyncio.run(interactive_registration_session())