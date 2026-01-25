#!/usr/bin/env python3
"""
Ollama-Integrated Chat Interface for TestDriver MCP
Enables natural language interaction with the TestDriver framework using local AI.
"""

import json
import sys
import os
import asyncio
import requests
from typing import Dict, Any, List, Optional
from datetime import datetime

# Add the src directory to path
sys.path.append(os.path.dirname(__file__))

from mcp_server.server import MCPServer
from config import config

class OllamaClient:
    """Client for interacting with local Ollama instance."""
    
    def __init__(self, host: str = "http://localhost:11434", model: str = "llava"):
        self.host = host
        self.model = model
        self.api_url = f"{host}/api/generate"
        
    def check_connection(self) -> bool:
        """Check if Ollama is accessible."""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=2)
            return response.status_code == 200
        except:
            return False

    def generate_response(self, prompt: str, system_prompt: str = None) -> Dict[str, Any]:
        """Generate response from Ollama."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.7
            }
        }
        
        if system_prompt:
            payload["system"] = system_prompt
            
        try:
            response = requests.post(self.api_url, json=payload, timeout=300)
            if response.status_code == 200:
                return response.json()
            else:
                return {"error": f"Ollama API error: {response.status_code}"}
        except Exception as e:
            return {"error": f"Connection error: {str(e)}"}

class MCPChatInterface:
    """Chat interface for TestDriver MCP."""
    
    def __init__(self):
        self.config = {
            "mcp": {},
            "vision": {"host": "http://localhost:11434", "model": "llava"}
        }
        self.server = MCPServer(self.config)
        self.ollama = OllamaClient()
        
    def _get_system_prompt(self) -> str:
        """Construct system prompt with tool definitions."""
        tools_info = json.dumps(self.server.tools, indent=2)
        
        return f"""You are the TestDriver MCP Assistant, an AI expert in automated software testing.
Your goal is to help users generate test plans, execute tests, and analyze results using the TestDriver framework.

KNOWLEDGE BASE:
1. FRAMEWORKS:
   - Playwright (Default): Fast, reliable, auto-waiting, multi-context support. Best for modern web apps (React, Vue, etc.).
   - Selenium: Industry standard, widely compatible. Good for legacy applications or specific browser requirements.

2. CAPABILITIES:
   - Navigation: Go to URLs, handle redirects.
   - Interaction: Click, Type, Hover, Drag-and-Drop.
   - Validation: Check element visibility, text content, attributes.
   - Vision: AI-powered element location and verification using screenshots.

3. LOCATORS:
   - CSS Selectors (Preferred): e.g., "button.submit", "#username".
   - XPath: Powerful but brittle. Use when CSS is insufficient.
   - Text: "text=Submit".
   - ID: "#myId".

AVAILABLE TOOLS:
{tools_info}

INSTRUCTIONS:
1. Analyze the user's request.
2. **ONLY use tools listed in the AVAILABLE TOOLS section.**
3. **NEVER invent new tools (like 'TestDriver').**
4. If the user asks to "crawl" or "list pages", use 'crawl_site'.
5. To use a tool, output ONLY a JSON object with the following structure:
   {{
     "tool": "tool_name",
     "args": {{ "arg_name": "value" }}
   }}
6. **If you use a tool, output ONLY the raw JSON string.**
7. **If NO tool is needed, respond conversationally in plain text.**
8. If the user asks to "test" a URL, use 'generate_test_plan' first.

IMPORTANT: If using a tool, start with {{ and end with }}. If conversing, do NOT use {{ or }}.
"""

    async def process_tool_call(self, tool_name: str, args: Dict[str, Any]) -> str:
        """Execute a tool call via MCP server."""
        print(f"\\n⚙️  Executing tool: {tool_name}...")
        try:
            # Construct a JSON-RPC request to reuse the server's routing logic
            request = {
                "jsonrpc": "2.0",
                "id": "chat-action",
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": args
                }
            }
            
            response = await self.server.handle_request(request)
            
            if "error" in response:
                return f"❌ Tool execution failed: {response['error']['message']}"
            
            result = response.get("result", {})
            content = result.get("content", [{"text": "No output"}])[0]["text"]
            return f"✅ Tool Output:\n{content}"
            
        except Exception as e:
            return f"❌ Error executing tool: {str(e)}"

    async def start(self):
        """Start the chat loop."""
        print("🤖 TESTDRIVER MCP CHAT INTERFACE (Ollama Integrated)")
        print("=" * 60)
        
        # Check Ollama connection
        print(f"📡 Connecting to Ollama ({self.ollama.host})... ", end="", flush=True)
        if self.ollama.check_connection():
            print("✅ Connected")
            print(f"🧠 Model: {self.ollama.model}")
        else:
            print("❌ Failed")
            print("⚠️  Warning: Ensure Ollama is running at http://localhost:11434")
            print("   You can still chat, but AI responses will fail.")
            
        print("\nType 'quit' to exit.")
        print("=" * 60)
        
        system_prompt = self._get_system_prompt()
        
        while True:
            try:
                user_input = input("\n💬 You: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                # Special commands
                if user_input.lower() == 'tools':
                    print("\n🔧 Available Tools:")
                    for name, tool in self.server.tools.items():
                        print(f"  • {name}: {tool['description']}")
                    continue
                
                print("🤔 Thinking...", end="", flush=True)
                
                # Get response from Ollama
                response_data = self.ollama.generate_response(user_input, system_prompt)
                
                # Clear "Thinking..." line
                print("\r" + " " * 20 + "\r", end="", flush=True)
                
                if "error" in response_data:
                    print(f"❌ AI Error: {response_data['error']}")
                    continue
                
                response_text = response_data.get("response", "").strip()
                
                # Check for tool call (JSON)
                tool_call = None
                try:
                    # Attempt to find JSON object in response
                    if "{" in response_text and "}" in response_text:
                        # Extract potential JSON
                        start = response_text.find("{")
                        end = response_text.rfind("}") + 1
                        json_str = response_text[start:end]
                        data = json.loads(json_str)
                        
                        if "tool" in data and "args" in data:
                            tool_call = data
                except:
                    pass # Not a valid JSON tool call
                
                if tool_call:
                    print(f"🤖 AI suggests action: {tool_call['tool']}")
                    print(f"   Args: {json.dumps(tool_call['args'], indent=2)}")
                    
                    confirm = input("   Execute this action? (Y/n): ").strip().lower()
                    if confirm in ['', 'y', 'yes']:
                        result_text = await self.process_tool_call(tool_call['tool'], tool_call['args'])
                        print(result_text)
                        
                        # Optional: Feed result back to AI (not implemented in this simple loop)
                    else:
                        print("   Action cancelled.")
                else:
                    print(f"🤖 AI: {response_text}")
                    
            except KeyboardInterrupt:
                print("\n\n👋 Chat interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}")

if __name__ == "__main__":
    chat = MCPChatInterface()
    asyncio.run(chat.start())