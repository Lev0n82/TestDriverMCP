import os
import sys
import json
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Dict, Any, Optional

# Add src to path
sys.path.append(os.path.dirname(__file__))

from mcp_chat_interface import OllamaClient, MCPChatInterface

app = FastAPI(title="TestDriver MCP Chat")

# Initialize Chat Interface components
chat_interface = MCPChatInterface()
ollama = chat_interface.ollama
server = chat_interface.server
system_prompt = chat_interface._get_system_prompt()

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str
    tool_call: Optional[Dict[str, Any]] = None
    tool_result: Optional[str] = None

# Serve static files
app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")

@app.get("/")
async def read_root():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        # 1. Check if USER input is a direct tool call
        user_tool_call = None
        try:
            cleaned_input = request.message.strip()
            if cleaned_input.startswith("{") and cleaned_input.endswith("}"):
                data = json.loads(cleaned_input)
                if "tool" in data and "args" in data:
                    user_tool_call = data
        except:
            pass

        if user_tool_call:
            # Execute user's direct tool call
            result_text = await chat_interface.process_tool_call(user_tool_call['tool'], user_tool_call['args'])
            return ChatResponse(
                response=f"Executing user-requested tool: {user_tool_call['tool']}",
                tool_call=user_tool_call,
                tool_result=result_text
            )

        # 2. Get response from Ollama
        response_data = ollama.generate_response(request.message, system_prompt)
        
        if "error" in response_data:
            raise HTTPException(status_code=500, detail=response_data["error"])
            
        response_text = response_data.get("response", "").strip()
        
        # 3. Check for tool call in AI response (Robust extraction)
        tool_call = None
        try:
            # Find the first valid JSON object that looks like a tool call
            import re
            # Look for { ... } blocks, non-greedy
            matches = re.finditer(r'\{.*?\}', response_text, re.DOTALL)
            for match in matches:
                try:
                    json_str = match.group()
                    data = json.loads(json_str)
                    if "tool" in data and "args" in data:
                        tool_call = data
                        break # Use the first valid tool call found
                except:
                    continue
            
            # Fallback: Try the old method if regex fails (e.g. nested braces)
            if not tool_call and "{" in response_text and "}" in response_text:
                start = response_text.find("{")
                end = response_text.rfind("}") + 1
                json_str = response_text[start:end]
                data = json.loads(json_str)
                if "tool" in data and "args" in data:
                    tool_call = data
        except:
            pass
            
        if tool_call:
            # Execute tool
            result_text = await chat_interface.process_tool_call(tool_call['tool'], tool_call['args'])
            return ChatResponse(
                response=response_text, # Keep original text so user sees context
                tool_call=tool_call,
                tool_result=result_text
            )
        else:
            return ChatResponse(response=response_text)
            
    except Exception as e:
        print(f"Error processing request: {e}") # Log to console
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    print("🚀 Starting Web Interface at http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
