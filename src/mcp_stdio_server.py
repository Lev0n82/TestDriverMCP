#!/usr/bin/env python3
"""
MCP Server Stdio Wrapper
Provides stdio interface for VS Code MCP integration
"""

import sys
import json
import asyncio
import logging
from typing import Dict, Any

# Configure logging to stderr to avoid interfering with stdio
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stderr
)

logger = logging.getLogger(__name__)

try:
    from mcp_server.server import MCPServer
except ImportError:
    logger.error("Failed to import MCPServer. Make sure you're in the correct directory.")
    sys.exit(1)

class StdioMCPServer:
    """Wrapper to provide stdio interface for MCP server."""
    
    def __init__(self):
        self.server = MCPServer({})
        logger.info("MCP Server stdio wrapper initialized")
    
    async def handle_stdio(self):
        """Handle stdio communication loop."""
        logger.info("Starting stdio communication loop")
        
        while True:
            try:
                # Read line from stdin
                line = sys.stdin.readline()
                if not line:
                    break
                
                line = line.strip()
                if not line:
                    continue
                
                logger.info(f"Received: {line}")
                
                # Parse JSON request
                try:
                    request = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON: {e}")
                    continue
                
                # Handle request
                response = await self.server.handle_request(request)
                
                # Send response to stdout
                response_line = json.dumps(response)
                print(response_line, flush=True)
                logger.info(f"Sent: {response_line}")
                
            except EOFError:
                logger.info("EOF received, stopping")
                break
            except Exception as e:
                logger.error(f"Error in stdio loop: {e}")
                error_response = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32603,
                        "message": str(e)
                    }
                }
                print(json.dumps(error_response), flush=True)

async def main():
    """Main entry point for stdio MCP server."""
    logger.info("Starting TestDriver MCP Server stdio interface")
    
    stdio_server = StdioMCPServer()
    await stdio_server.handle_stdio()
    
    logger.info("TestDriver MCP Server stdio interface stopped")

if __name__ == "__main__":
    asyncio.run(main())