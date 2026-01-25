"""MCP Server implementation for TestDriver."""

import asyncio
import json
import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import structlog
from pydantic import BaseModel
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from .executor import TestExecutor
from test_data_manager import data_manager
from security_scanner import scanner
from performance_tester import perf_tester
from cross_layer_validator import validator
from drift_detector import drift_detector
from replay_engine import replay_engine

from models import TestPlan, TestExecution, TestReport

logger = structlog.get_logger()


class MCPRequest(BaseModel):
    """MCP protocol request."""
    jsonrpc: str = "2.0"
    id: Optional[str] = None
    method: str
    params: Optional[Dict[str, Any]] = None


class MCPResponse(BaseModel):
    """MCP protocol response."""
    jsonrpc: str = "2.0"
    id: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None


class MCPServer:
    """
    Model Context Protocol server for TestDriver.
    
    Implements MCP specification for AI model integration,
    providing tools for autonomous test generation and execution.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.server_info = {
            "name": "testdriver-mcp",
            "version": "2.0.0",
            "protocol_version": "2025-06-18"
        }
        self.tools = self._register_tools()
        self.resources = {}
        self._initialized = False
        self.execution_history = {} # Store execution results
        
        logger.info("MCP Server initialized", server_info=self.server_info)

    def _generate_ai_plan(self, requirements: str, target_url: str) -> Dict[str, Any]:
        """Generate a test plan using Ollama."""
        prompt = f"""
        Create a test plan for the following requirement: "{requirements}"
        Target URL: {target_url}
        
        Return a JSON object with this EXACT structure:
        {{
            "steps": [
                {{
                    "step_id": "step-1",
                    "action": "navigate",
                    "input_data": "{target_url}",
                    "description": "Navigate to the site"
                }},
                {{
                    "step_id": "step-2",
                    "action": "click" or "type" or "check",
                    "target_element": "css selector",
                    "input_data": "text to type (optional)",
                    "description": "Description of step"
                }}
            ]
        }}
        
        IMPORTANT:
        1. **DO NOT use CSS selectors.**
        2. For 'target_element', provide a **visual description** of the element (e.g., "the blue 'Sign Up' button in the top right", "the search bar").
        3. 'action' must be one of: navigate, click, type, check, wait.
        4. Return ONLY the JSON.
        """
        
        try:
            response = requests.post(
                f"{self.config.ollama_host}/api/generate",
                json={
                    "model": self.config.ollama_vision_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": self.config.ollama_temperature}
                },
                timeout=self.config.ollama_timeout
            )
            
            if response.status_code == 200:
                response_text = response.json().get("response", "")
                # Extract JSON
                import re
                match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if match:
                    return json.loads(match.group())
        except requests.RequestException as e:
            logger.error("AI Plan Generation Network Error", error=str(e), url=self.config.ollama_host)
        except Exception as e:
            logger.exception("AI Plan Generation Unexpected Error")
            
        # Fallback if AI fails
        return {
            "steps": [
                {
                    "step_id": "step-1",
                    "action": "navigate",
                    "input_data": target_url,
                    "description": f"Navigate to {target_url}"
                }
            ]
        }
    
    def _register_tools(self) -> Dict[str, Dict[str, Any]]:
        """Register available MCP tools."""
        return {
            "generate_test_plan": {
                "description": "Generate a comprehensive test plan from requirements",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "requirements": {
                            "type": "string",
                            "description": "Natural language test requirements"
                        },
                        "target_url": {
                            "type": "string",
                            "description": "URL of the application to test"
                        },
                        "test_type": {
                            "type": "string",
                            "enum": ["functional", "accessibility", "security", "performance"],
                            "description": "Type of testing to perform"
                        }
                    },
                    "required": ["requirements", "target_url"]
                }
            },
            "execute_test": {
                "description": "Execute a test plan with autonomous healing",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "test_plan": {
                            "type": "object",
                            "description": "Test plan to execute"
                        },
                        "environment": {
                            "type": "object",
                            "description": "Environment configuration"
                        }
                    },
                    "required": ["test_plan"]
                }
            },
            "get_test_report": {
                "description": "Get comprehensive test execution report",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "execution_id": {
                            "type": "string",
                            "description": "Test execution ID"
                        }
                    },
                    "required": ["execution_id"]
                }
            },
            "analyze_test_stability": {
                "description": "Analyze test stability and recommend improvements",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "test_id": {
                            "type": "string",
                            "description": "Test ID to analyze"
                        },
                        "days": {
                            "type": "integer",
                            "description": "Number of days of history to analyze"
                        }
                    },
                    "required": ["test_id"]
                }
            },
            "crawl_site": {
                "description": "Crawl a website to discover all accessible pages",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Base URL to crawl"
                        },
                        "max_pages": {
                            "type": "integer",
                            "description": "Maximum number of pages to return"
                        }
                    },
                    "required": ["url"]
                }
            },
            "get_config": {
                "description": "Retrieve the current TestDriver configuration",
                "inputSchema": {
                    "type": "object",
                    "properties": {}
                }
            },
            "generate_test_data": {
                "description": "Generate synthetic test data",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "data_type": {
                            "type": "string",
                            "enum": ["user", "product"],
                            "description": "Type of data to generate"
                        },
                        "count": {
                            "type": "integer",
                            "description": "Number of items to generate"
                        }
                    },
                    "required": ["data_type"]
                }
            },
            "run_security_scan": {
                "description": "Run basic security checks on a URL",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Target URL to scan"
                        }
                    },
                    "required": ["url"]
                }
            },
            "run_load_test": {
                "description": "Run performance load test",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Target URL"
                        },
                        "users": {
                            "type": "integer",
                            "description": "Number of concurrent users"
                        },
                        "duration": {
                            "type": "string",
                            "description": "Test duration (e.g. 30s)"
                        }
                    },
                    "required": ["url"]
                }
            },
            "validate_cross_layer": {
                "description": "Validate consistency across layers",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "entity_id": {
                            "type": "string",
                            "description": "Entity ID to check"
                        },
                        "layers": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Layers to check"
                        }
                    },
                    "required": ["entity_id"]
                }
            },
            "detect_drift": {
                "description": "Detect environment drift",
                "inputSchema": {
                    "type": "object",
                    "properties": {}
                }
            },
            "replay_session": {
                "description": "Replay a recorded test session",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "description": "Session ID to replay"
                        }
                    },
                    "required": ["session_id"]
                }
            },
            "inject_fault": {
                "description": "Inject chaos faults into the environment",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "fault_type": {
                            "type": "string",
                            "enum": ["latency", "network_error", "ui_mutation"],
                            "description": "Type of fault to inject"
                        },
                        "parameters": {
                            "type": "object",
                            "description": "Fault parameters (e.g. delay, selector)"
                        }
                    },
                    "required": ["fault_type"]
                }
            }
        }
    
    async def handle_request(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle incoming MCP request.
        
        Args:
            request_data: Raw request data
            
        Returns:
            Response data
        """
        try:
            request = MCPRequest(**request_data)
            logger.info("Handling MCP request", method=request.method, id=request.id)
            
            # Route to appropriate handler
            if request.method == "initialize":
                result = await self._handle_initialize(request.params or {})
            elif request.method == "tools/list":
                result = await self._handle_tools_list()
            elif request.method == "tools/call":
                result = await self._handle_tools_call(request.params or {})
            elif request.method == "resources/list":
                result = await self._handle_resources_list()
            else:
                raise ValueError(f"Unknown method: {request.method}")
            
            response = MCPResponse(id=request.id, result=result)
            return response.model_dump(exclude_none=True)
            
        except ValueError as e:
            logger.warning("Invalid request format", error=str(e))
            response = MCPResponse(
                id=request_data.get("id"),
                error={
                    "code": -32600, # Invalid Request
                    "message": str(e)
                }
            )
            return response.model_dump(exclude_none=True)
        except Exception as e:
            logger.exception("Internal Server Error handling request")
            response = MCPResponse(
                id=request_data.get("id"),
                error={
                    "code": -32603, # Internal Error
                    "message": "Internal Server Error"
                }
            )
            return response.model_dump(exclude_none=True)
    
    async def _handle_initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle initialization request."""
        self._initialized = True
        logger.info("MCP Server initialized", client_info=params.get("clientInfo"))
        
        return {
            "protocolVersion": self.server_info["protocol_version"],
            "serverInfo": {
                "name": self.server_info["name"],
                "version": self.server_info["version"]
            },
            "capabilities": {
                "tools": {},
                "resources": {}
            }
        }
    
    async def _handle_tools_list(self) -> Dict[str, Any]:
        """Handle tools list request."""
        tools_list = [
            {
                "name": name,
                "description": tool["description"],
                "inputSchema": tool["inputSchema"]
            }
            for name, tool in self.tools.items()
        ]
        
        return {"tools": tools_list}
    
    async def _handle_tools_call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle tool call request."""
        tool_name = params.get("name")
        arguments = params.get("arguments", {})
        
        if tool_name not in self.tools:
            raise ValueError(f"Unknown tool: {tool_name}")
        
        logger.info("Executing tool", tool=tool_name, arguments=arguments)
        
        # Route to tool implementation
        if tool_name == "generate_test_plan":
            result = await self._tool_generate_test_plan(arguments)
        elif tool_name == "execute_test":
            result = await self._tool_execute_test(arguments)
        elif tool_name == "get_test_report":
            result = await self._tool_get_test_report(arguments)
        elif tool_name == "analyze_test_stability":
            result = await self._tool_analyze_test_stability(arguments)
        elif tool_name == "crawl_site":
            result = await self._tool_crawl_site(arguments)
        elif tool_name == "get_config":
            result = await self._tool_get_config(arguments)
        elif tool_name == "generate_test_data":
            result = await self._tool_generate_test_data(arguments)
        elif tool_name == "run_security_scan":
            result = await self._tool_run_security_scan(arguments)
        elif tool_name == "run_load_test":
            result = await self._tool_run_load_test(arguments)
        elif tool_name == "validate_cross_layer":
            result = await self._tool_validate_cross_layer(arguments)
        elif tool_name == "detect_drift":
            result = await self._tool_detect_drift(arguments)
        elif tool_name == "replay_session":
            result = await self._tool_replay_session(arguments)
        elif tool_name == "inject_fault":
            result = await self._tool_inject_fault(arguments)
        else:
            raise ValueError(f"Tool not implemented: {tool_name}")
        
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(result, indent=2)
                }
            ]
        }
    
    async def _handle_resources_list(self) -> Dict[str, Any]:
        """Handle resources list request."""
        return {"resources": list(self.resources.values())}
    
    async def _tool_generate_test_plan(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate test plan from requirements.
        
        This is a simplified implementation. Full implementation would use
        AI vision model to analyze the target application and generate
        comprehensive test steps.
        """
        requirements = args["requirements"]
        target_url = args["target_url"]
        test_type = args.get("test_type", "functional")
        
        # Generate test plan using AI
        ai_plan = self._generate_ai_plan(requirements, target_url)
        
        test_plan = {
            "test_id": f"test-{uuid.uuid4().hex[:8]}",
            "test_name": f"{test_type.title()} Test - {target_url}",
            "description": requirements,
            "target_url": target_url,
            "steps": ai_plan.get("steps", []),
            "tags": [test_type],
            "created_at": datetime.utcnow().isoformat(),
            "created_by": "testdriver-ai"
        }
        
        logger.info("Generated test plan", test_id=test_plan["test_id"])
        
        return {
            "success": True,
            "test_plan": test_plan,
            "message": f"Generated {len(test_plan['steps'])} test steps"
        }
    
    async def _tool_execute_test(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute test plan.
        
        This is a simplified implementation. Full implementation would
        integrate with execution framework and self-healing engine.
        """
        test_plan = args["test_plan"]
        environment = args.get("environment", {})
        
        execution_id = f"exec-{uuid.uuid4().hex[:8]}"
        
        logger.info("Executing test", test_id=test_plan["test_id"], execution_id=execution_id)
        
        # Execute using Real Executor
        executor = TestExecutor()
        results = await executor.execute_plan(test_plan)
        
        # Enrich results
        results["execution_id"] = execution_id
        results["start_time"] = datetime.utcnow().isoformat() # Approx
        results["environment"] = environment
        
        # Store in history
        self.execution_history[execution_id] = results
        
        return {
            "success": True,
            "execution_id": execution_id,
            "status": results["status"],
            "message": f"Test finished: {results['status']}",
            "results": results
        }
    
    async def _tool_get_test_report(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Get test execution report."""
        execution_id = args["execution_id"]
        
        if execution_id in self.execution_history:
            return {
                "success": True,
                "report": self.execution_history[execution_id]
            }
        else:
            return {
                "success": False,
                "message": "Execution ID not found"
            }
    
    async def _tool_analyze_test_stability(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze test stability."""
        test_id = args["test_id"]
        days = args.get("days", 30)
        
        # Simplified analysis
        # Use real predictive analytics
        from analytics.predictive import get_analyzer
        from storage.persistent_store import PersistentMemoryStore
        
        # Initialize store and analyzer (in a real app, these would be injected)
        store = PersistentMemoryStore(self.config)
        analyzer = get_analyzer(store)
        
        analysis = await analyzer.analyze_stability(test_id, days)
        
        return {
            "success": True,
            "analysis": analysis
        }

    async def _tool_crawl_site(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Crawl website to discover pages."""
        url = args["url"]
        max_pages = args.get("max_pages", 10)
        
        logger.info("Crawling site", url=url)
        
        try:
            # Basic crawler implementation
            visited = set()
            to_visit = [url]
            pages = []
            
            base_domain = urlparse(url).netloc
            
            while to_visit and len(pages) < max_pages:
                current_url = to_visit.pop(0)
                if current_url in visited:
                    continue
                    
                visited.add(current_url)
                
                try:
                    response = requests.get(current_url, timeout=10)
                    if response.status_code == 200:
                        pages.append(current_url)
                        
                        soup = BeautifulSoup(response.text, 'html.parser')
                        for link in soup.find_all('a', href=True):
                            href = link['href']
                            full_url = urljoin(current_url, href)
                            parsed_url = urlparse(full_url)
                            
                            # Only follow internal links
                            if parsed_url.netloc == base_domain and full_url not in visited:
                                to_visit.append(full_url)
                except Exception as e:
                    logger.warning(f"Failed to crawl {current_url}: {e}")
                    
            return {
                "success": True,
                "base_url": url,
                "pages_found": len(pages),
                "pages": pages
            }
        except Exception as e:
             return {
                "success": False,
                "error": str(e),
                "base_url": url
            }

    async def _tool_generate_test_data(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Generate synthetic test data."""
        data_type = args["data_type"]
        count = args.get("count", 1)
        
        try:
            data = data_manager.generate_data(data_type, count)
            return {
                "success": True,
                "data": data,
                "count": len(data)
            }
        except ValueError as e:
             return {
                "success": False,
                "error": str(e)
            }

    async def _tool_run_security_scan(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Run security scan."""
        url = args["url"]
        
        try:
            # Run header scan
            header_results = scanner.scan_headers(url)
            
            # Run ZAP scan (if configured)
            zap_results = scanner.run_zap_scan(url)
            
            return {
                "success": True,
                "url": url,
                "header_scan": header_results,
                "zap_scan": zap_results
            }
        except Exception as e:
             return {
                "success": False,
                "error": str(e)
            }

    async def _tool_run_load_test(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Run load test."""
        url = args["url"]
        users = args.get("users", 10)
        duration = args.get("duration", "30s")
        
        return await perf_tester.run_load_test(url, users, duration)

    async def _tool_validate_cross_layer(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Validate cross-layer consistency."""
        entity_id = args["entity_id"]
        layers = args.get("layers", ["ui", "api", "db"])
        
        # In a real scenario, we'd pass the current UI driver here
        return await validator.validate_consistency(entity_id, layers)

    async def _tool_detect_drift(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Detect environment drift."""
        return drift_detector.detect_drift()

    async def _tool_replay_session(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Replay a recorded session."""
        session_id = args["session_id"]
        # This requires an active execution framework
        from execution import ExecutionFramework
        # In a real scenario, we'd reuse the existing framework instance
        framework = ExecutionFramework(self.config.get("execution", {}))
        await framework.initialize()
        try:
            return await replay_engine.replay_session(session_id, framework)
        finally:
            await framework.cleanup()

    async def _tool_inject_fault(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Inject chaos fault."""
        from chaos.engine import chaos_engine
        
        fault_type = args["fault_type"]
        params = args.get("parameters", {})
        
        if fault_type == "latency":
            return await chaos_engine.inject_network_latency(
                delay_seconds=params.get("delay", 2.0),
                probability=params.get("probability", 1.0)
            )
        elif fault_type == "network_error":
            return await chaos_engine.simulate_network_error(
                error_rate=params.get("error_rate", 1.0)
            )
        elif fault_type == "ui_mutation":
            # This requires an active driver, which we don't have direct access to here
            # In a real scenario, this would be injected into the active execution context
            return {
                "success": False,
                "message": "UI mutation requires active execution context"
            }
            
        return {"success": False, "message": f"Unknown fault type: {fault_type}"}
