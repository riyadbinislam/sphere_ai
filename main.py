"""
Production-Grade Free AI Chat Interface API

Features:
- Tool calling / Function calling support
- Multiple free inference backends (Groq, Together AI, Ollama, HuggingFace TGI)
- Streaming responses
- Rate limiting & retry logic
- Extensible tool system for database queries, file operations, web searches
- OpenAI-compatible API
"""

import os
import json
import asyncio
import hashlib
from datetime import datetime
from typing import List, Optional, Dict, Any, Callable, Union, AsyncGenerator
from enum import Enum
import httpx
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(
    title="Production Free AI Chat API",
    description="Production-grade free AI chat interface with tool calling, multiple backends, and streaming",
    version="2.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("ALLOWED_ORIGINS", "*")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Models ====================

class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: Dict[str, Any]


class Message(BaseModel):
    role: MessageRole
    content: Optional[str] = None
    name: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: Dict[str, Any]


class ToolDefinition(BaseModel):
    type: str = "function"
    function: FunctionDefinition


class ChatRequest(BaseModel):
    messages: List[Message]
    model: Optional[str] = "llama-3.1-8b-instant"
    max_tokens: Optional[int] = 1024
    temperature: Optional[float] = 0.7
    stream: Optional[bool] = False
    tools: Optional[List[ToolDefinition]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None


class ToolResult(BaseModel):
    tool_call_id: str
    name: str
    content: str
    success: bool
    error: Optional[str] = None


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Dict[str, Any]]
    usage: Optional[Dict[str, int]] = None


# ==================== Configuration ====================

class ProviderType(str, Enum):
    GROQ = "groq"
    TOGETHER = "together"
    OLLAMA = "ollama"
    HUGGINGFACE_TGI = "huggingface_tgi"
    MOCK = "mock"


PROVIDER = ProviderType(os.getenv("AI_PROVIDER", ProviderType.GROQ.value))
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
HF_TGI_BASE_URL = os.getenv("HF_TGI_BASE_URL", "")
HF_TGI_API_TOKEN = os.getenv("HF_TGI_API_TOKEN", "")

# Rate limiting
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "60"))
RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", "60"))  # seconds

# Retry configuration
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
RETRY_DELAY = float(os.getenv("RETRY_DELAY", "1.0"))


# ==================== Rate Limiting ====================

request_counts: Dict[str, List[float]] = {}


async def check_rate_limit(client_ip: str) -> bool:
    """Check if client has exceeded rate limit"""
    now = datetime.now().timestamp()
    window_start = now - RATE_LIMIT_WINDOW
    
    if client_ip not in request_counts:
        request_counts[client_ip] = []
    
    # Clean old requests
    request_counts[client_ip] = [t for t in request_counts[client_ip] if t > window_start]
    
    if len(request_counts[client_ip]) >= RATE_LIMIT_REQUESTS:
        return False
    
    request_counts[client_ip].append(now)
    return True


# ==================== Tool System ====================

class ToolRegistry:
    """Registry for available tools/functions"""
    
    def __init__(self):
        self.tools: Dict[str, Callable] = {}
        self.tool_definitions: Dict[str, FunctionDefinition] = {}
    
    def register(self, name: str, description: str, parameters: Dict[str, Any]):
        """Decorator to register a tool"""
        def decorator(func: Callable):
            self.tools[name] = func
            self.tool_definitions[name] = FunctionDefinition(
                name=name,
                description=description,
                parameters=parameters
            )
            return func
        return decorator
    
    def get_tool(self, name: str) -> Optional[Callable]:
        return self.tools.get(name)
    
    def get_all_definitions(self) -> List[ToolDefinition]:
        return [
            ToolDefinition(type="function", function=defn)
            for defn in self.tool_definitions.values()
        ]


tool_registry = ToolRegistry()


# ==================== Built-in Tools ====================

@tool_registry.register(
    name="read_file",
    description="Read contents of a file from the filesystem",
    parameters={
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Absolute or relative path to the file"
            }
        },
        "required": ["file_path"]
    }
)
async def read_file(file_path: str) -> Dict[str, Any]:
    """Read a file's contents"""
    try:
        # Security: prevent directory traversal
        abs_path = os.path.abspath(file_path)
        if not abs_path.startswith("/workspace"):
            return {
                "success": False,
                "error": "Access denied: File must be within /workspace directory",
                "content": ""
            }
        
        if not os.path.exists(abs_path):
            return {
                "success": False,
                "error": f"File not found: {file_path}",
                "content": ""
            }
        
        with open(abs_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return {
            "success": True,
            "content": content[:10000],  # Limit to 10KB
            "error": None
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "content": ""
        }


@tool_registry.register(
    name="list_directory",
    description="List files and directories in a specified path",
    parameters={
        "type": "object",
        "properties": {
            "dir_path": {
                "type": "string",
                "description": "Directory path to list"
            },
            "include_hidden": {
                "type": "boolean",
                "description": "Include hidden files (starting with .)"
            }
        },
        "required": ["dir_path"]
    }
)
async def list_directory(dir_path: str, include_hidden: bool = False) -> Dict[str, Any]:
    """List directory contents"""
    try:
        abs_path = os.path.abspath(dir_path)
        if not abs_path.startswith("/workspace"):
            return {
                "success": False,
                "error": "Access denied: Directory must be within /workspace",
                "files": []
            }
        
        if not os.path.isdir(abs_path):
            return {
                "success": False,
                "error": f"Not a directory: {dir_path}",
                "files": []
            }
        
        items = os.listdir(abs_path)
        if not include_hidden:
            items = [i for i in items if not i.startswith('.')]
        
        files = []
        for item in sorted(items):
            item_path = os.path.join(abs_path, item)
            files.append({
                "name": item,
                "type": "directory" if os.path.isdir(item_path) else "file",
                "size": os.path.getsize(item_path) if os.path.isfile(item_path) else None
            })
        
        return {
            "success": True,
            "files": files,
            "error": None
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "files": []
        }


@tool_registry.register(
    name="execute_sql_query",
    description="Execute a SQL query against a SQLite database file",
    parameters={
        "type": "object",
        "properties": {
            "database_path": {
                "type": "string",
                "description": "Path to SQLite database file"
            },
            "query": {
                "type": "string",
                "description": "SQL query to execute (SELECT only for safety)"
            }
        },
        "required": ["database_path", "query"]
    }
)
async def execute_sql_query(database_path: str, query: str) -> Dict[str, Any]:
    """Execute SQL query on SQLite database"""
    import sqlite3
    
    try:
        abs_path = os.path.abspath(database_path)
        if not abs_path.startswith("/workspace"):
            return {
                "success": False,
                "error": "Access denied: Database must be within /workspace",
                "results": []
            }
        
        if not os.path.exists(abs_path):
            return {
                "success": False,
                "error": f"Database not found: {database_path}",
                "results": []
            }
        
        # Only allow SELECT queries for safety
        if not query.strip().upper().startswith("SELECT"):
            return {
                "success": False,
                "error": "Only SELECT queries are allowed for safety",
                "results": []
            }
        
        conn = sqlite3.connect(abs_path)
        cursor = conn.cursor()
        cursor.execute(query)
        
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
        conn.close()
        
        results = [dict(zip(columns, row)) for row in rows]
        
        return {
            "success": True,
            "results": results[:100],  # Limit to 100 rows
            "row_count": len(results),
            "error": None
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "results": []
        }


@tool_registry.register(
    name="web_search",
    description="Search the web using DuckDuckGo (no API key required)",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query"
            },
            "num_results": {
                "type": "integer",
                "description": "Number of results to return (max 10)"
            }
        },
        "required": ["query"]
    }
)
async def web_search(query: str, num_results: int = 5) -> Dict[str, Any]:
    """Perform web search using DuckDuckGo HTML interface"""
    try:
        num_results = min(num_results, 10)
        
        async with httpx.AsyncClient(timeout=10.0) as client:
            # Use DuckDuckGo HTML search
            search_url = "https://html.duckduckgo.com/html/"
            params = {"q": query}
            
            response = await client.post(search_url, data=params)
            response.raise_for_status()
            
            # Simple parsing of results
            results = []
            html_content = response.text
            
            # Extract result URLs and titles (simplified parsing)
            import re
            result_pattern = r'<a class="result__url" href="([^"]+)">([^<]+)</a>'
            matches = re.findall(result_pattern, html_content)
            
            for url, title in matches[:num_results]:
                results.append({
                    "title": title,
                    "url": url
                })
            
            return {
                "success": True,
                "results": results,
                "query": query,
                "error": None
            }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "results": []
        }


@tool_registry.register(
    name="calculate",
    description="Perform mathematical calculations safely",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Mathematical expression to evaluate"
            }
        },
        "required": ["expression"]
    }
)
async def calculate(expression: str) -> Dict[str, Any]:
    """Safe mathematical calculation"""
    try:
        # Only allow safe characters
        allowed_chars = set("0123456789+-*/(). ")
        if not all(c in allowed_chars for c in expression):
            return {
                "success": False,
                "error": "Invalid characters in expression",
                "result": None
            }
        
        result = eval(expression, {"__builtins__": {}}, {})
        
        return {
            "success": True,
            "result": result,
            "expression": expression,
            "error": None
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "result": None
        }


# ==================== Provider Implementations ====================

async def query_groq(messages: List[Dict], model: str, max_tokens: int, 
                     temperature: float, tools: Optional[List] = None,
                     stream: bool = False) -> AsyncGenerator:
    """Query Groq API (free tier, very fast)"""
    if not GROQ_API_KEY:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY not configured")
    
    api_url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    
    if tools:
        payload["tools"] = tools
    
    if stream:
        payload["stream"] = True
        
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", api_url, headers=headers, json=payload) as response:
                if response.status_code != 200:
                    error_text = await response.aread()
                    raise HTTPException(status_code=response.status_code, detail=error_text.decode())
                
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        yield line[6:]
    else:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(api_url, headers=headers, json=payload)
            if response.status_code != 200:
                raise HTTPException(status_code=response.status_code, detail=response.text)
            
            result = response.json()
            yield result


async def query_together(messages: List[Dict], model: str, max_tokens: int,
                         temperature: float, tools: Optional[List] = None,
                         stream: bool = False) -> AsyncGenerator:
    """Query Together AI API (free tier available)"""
    if not TOGETHER_API_KEY:
        raise HTTPException(status_code=503, detail="TOGETHER_API_KEY not configured")
    
    api_url = "https://api.together.xyz/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {TOGETHER_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    
    if tools:
        payload["tools"] = tools
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        if stream:
            payload["stream"] = True
            async with client.stream("POST", api_url, headers=headers, json=payload) as response:
                if response.status_code != 200:
                    error_text = await response.aread()
                    raise HTTPException(status_code=response.status_code, detail=error_text.decode())
                
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        yield line[6:]
        else:
            response = await client.post(api_url, headers=headers, json=payload)
            if response.status_code != 200:
                raise HTTPException(status_code=response.status_code, detail=response.text)
            
            result = response.json()
            yield result


async def query_ollama(messages: List[Dict], model: str, max_tokens: int,
                       temperature: float, stream: bool = False) -> AsyncGenerator:
    """Query local Ollama instance"""
    api_url = f"{OLLAMA_BASE_URL}/v1/chat/completions"
    
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream
    }
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        if stream:
            async with client.stream("POST", api_url, json=payload) as response:
                if response.status_code != 200:
                    error_text = await response.aread()
                    raise HTTPException(status_code=response.status_code, detail=error_text.decode())
                
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        yield line[6:]
        else:
            response = await client.post(api_url, json=payload)
            if response.status_code != 200:
                raise HTTPException(status_code=response.status_code, detail=response.text)
            
            result = response.json()
            yield result


async def query_hf_tgi(messages: List[Dict], model: str, max_tokens: int,
                       temperature: float, stream: bool = False) -> AsyncGenerator:
    """Query HuggingFace TGI endpoint"""
    if not HF_TGI_BASE_URL or not HF_TGI_API_TOKEN:
        raise HTTPException(status_code=503, detail="HF_TGI_BASE_URL and HF_TGI_API_TOKEN not configured")
    
    api_url = f"{HF_TGI_BASE_URL}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {HF_TGI_API_TOKEN}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(api_url, headers=headers, json=payload)
        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, detail=response.text)
        
        result = response.json()
        yield result


async def generate_mock_response(messages: List[Message], tools: Optional[List] = None) -> Dict:
    """Generate mock response for testing"""
    last_message = messages[-1] if messages else {"content": ""}
    
    response = {
        "id": f"chatcmpl-mock-{hashlib.md5(str(datetime.now()).encode()).hexdigest()[:8]}",
        "object": "chat.completion",
        "created": int(datetime.now().timestamp()),
        "model": "mock-model",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": f"This is a mock response. Configure GROQ_API_KEY or TOGETHER_API_KEY for real AI.\n\nYour message: {last_message.content[:200] if last_message.content else 'No content'}"
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": sum(len(m.content or "") for m in messages) // 4,
            "completion_tokens": 50,
            "total_tokens": sum(len(m.content or "") for m in messages) // 4 + 50
        }
    }
    
    return response


# ==================== Tool Execution ====================

async def execute_tool(tool_call: ToolCall) -> ToolResult:
    """Execute a tool call"""
    tool_name = tool_call.function.get("name", "")
    arguments = tool_call.function.get("arguments", "{}")
    
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
    except json.JSONDecodeError:
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_name,
            content="",
            success=False,
            error="Invalid JSON arguments"
        )
    
    tool_func = tool_registry.get_tool(tool_name)
    if not tool_func:
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_name,
            content="",
            success=False,
            error=f"Tool '{tool_name}' not found"
        )
    
    try:
        result = await tool_func(**args)
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_name,
            content=json.dumps(result),
            success=result.get("success", False),
            error=result.get("error")
        )
    except Exception as e:
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_name,
            content="",
            success=False,
            error=str(e)
        )


# ==================== Chat Loop with Tool Support ====================

async def chat_with_tools(messages: List[Message], model: str, max_tokens: int,
                          temperature: float, tools: Optional[List[ToolDefinition]] = None,
                          max_iterations: int = 5) -> Dict:
    """Main chat loop with tool calling support"""
    
    current_messages = [m.model_dump(exclude_none=True) for m in messages]
    
    for iteration in range(max_iterations):
        # Get provider-specific model mapping
        provider_model = get_provider_model(model)
        
        # Query the AI
        if PROVIDER == ProviderType.GROQ:
            response_gen = query_groq(current_messages, provider_model, max_tokens, temperature, 
                                     tools=[t.model_dump() for t in tools] if tools else None)
        elif PROVIDER == ProviderType.TOGETHER:
            response_gen = query_together(current_messages, provider_model, max_tokens, temperature,
                                         tools=[t.model_dump() for t in tools] if tools else None)
        elif PROVIDER == ProviderType.OLLAMA:
            response_gen = query_ollama(current_messages, provider_model, max_tokens, temperature)
        elif PROVIDER == ProviderType.HUGGINGFACE_TGI:
            response_gen = query_hf_tgi(current_messages, provider_model, max_tokens, temperature)
        else:
            return await generate_mock_response(messages, tools)
        
        response = await response_gen.__anext__()
        
        # Check for tool calls
        choice = response.get("choices", [{}])[0]
        message = choice.get("message", {})
        
        if "tool_calls" in message and message["tool_calls"]:
            # Execute tools
            tool_results = []
            for tool_call_data in message["tool_calls"]:
                tool_call = ToolCall(**tool_call_data)
                result = await execute_tool(tool_call)
                
                # Add tool result to messages
                current_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_call.function["name"],
                    "content": result.content
                })
                
                tool_results.append(result)
            
            # Continue conversation with tool results
            continue
        else:
            # No tool calls, return final response
            return response
    
    # Max iterations reached
    return response


def get_provider_model(model: str) -> str:
    """Map model names to provider-specific model IDs"""
    if PROVIDER == ProviderType.GROQ:
        model_mapping = {
            "llama-3.1-8b-instant": "llama-3.1-8b-instant",
            "llama-3.1-70b-versatile": "llama-3.1-70b-versatile",
            "mixtral-8x7b": "mixtral-8x7b-32768",
            "gemma2-9b": "gemma2-9b-it",
            "default": "llama-3.1-8b-instant"
        }
    elif PROVIDER == ProviderType.TOGETHER:
        model_mapping = {
            "llama-3.1-8b": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            "llama-3.1-70b": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
            "mixtral-8x7b": "mistralai/Mixtral-8x7B-Instruct-v0.1",
            "default": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
        }
    elif PROVIDER == ProviderType.OLLAMA:
        model_mapping = {
            "llama3.1": "llama3.1",
            "mistral": "mistral",
            "phi3": "phi3",
            "default": "llama3.1"
        }
    else:
        model_mapping = {"default": model}
    
    return model_mapping.get(model, model_mapping.get("default", model))


# ==================== API Endpoints ====================

@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Rate limiting middleware"""
    client_ip = request.client.host
    
    if not await check_rate_limit(client_ip):
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Maximum {RATE_LIMIT_REQUESTS} requests per {RATE_LIMIT_WINDOW} seconds."
        )
    
    response = await call_next(request)
    return response


@app.get("/")
async def root():
    """API info"""
    return {
        "message": "Production Free AI Chat API",
        "version": "2.0.0",
        "features": [
            "Tool calling / Function calling",
            "Multiple providers (Groq, Together AI, Ollama, HF TGI)",
            "Streaming responses",
            "Rate limiting",
            "Built-in tools: read_file, list_directory, execute_sql_query, web_search, calculate"
        ],
        "endpoints": {
            "chat": "/v1/chat/completions (POST)",
            "streaming_chat": "/v1/chat/completions (POST, stream=true)",
            "tools": "/tools (GET)",
            "health": "/health (GET)",
            "models": "/models (GET)"
        },
        "provider": PROVIDER.value,
        "configured": bool(GROQ_API_KEY or TOGETHER_API_KEY or OLLAMA_BASE_URL)
    }


@app.get("/health")
async def health_check():
    """Health check"""
    return {
        "status": "healthy",
        "provider": PROVIDER.value,
        "groq_configured": bool(GROQ_API_KEY),
        "together_configured": bool(TOGETHER_API_KEY),
        "ollama_configured": bool(OLLAMA_BASE_URL),
        "hf_tgi_configured": bool(HF_TGI_BASE_URL and HF_TGI_API_TOKEN)
    }


@app.get("/models")
async def list_models():
    """List available models by provider"""
    models = {
        "groq": [
            {"id": "llama-3.1-8b-instant", "name": "Llama 3.1 8B", "context": "128K"},
            {"id": "llama-3.1-70b-versatile", "name": "Llama 3.1 70B", "context": "128K"},
            {"id": "mixtral-8x7b-32768", "name": "Mixtral 8x7B", "context": "32K"},
            {"id": "gemma2-9b-it", "name": "Gemma 2 9B", "context": "8K"}
        ],
        "together": [
            {"id": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", "name": "Llama 3.1 8B", "context": "128K"},
            {"id": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo", "name": "Llama 3.1 70B", "context": "128K"},
            {"id": "mistralai/Mixtral-8x7B-Instruct-v0.1", "name": "Mixtral 8x7B", "context": "32K"}
        ],
        "ollama": [
            {"id": "llama3.1", "name": "Llama 3.1"},
            {"id": "mistral", "name": "Mistral"},
            {"id": "phi3", "name": "Phi-3"}
        ]
    }
    
    return {
        "current_provider": PROVIDER.value,
        "models": models.get(PROVIDER.value, [])
    }


@app.get("/tools")
async def list_tools():
    """List available built-in tools"""
    tools = tool_registry.get_all_definitions()
    return {
        "tools": [t.model_dump() for t in tools],
        "count": len(tools)
    }


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(request: ChatRequest):
    """
    OpenAI-compatible chat completions endpoint with tool calling support
    
    Features:
    - Tool/function calling for database queries, file operations, web searches
    - Automatic tool execution loop
    - Streaming support
    - Multiple AI providers
    """
    if not request.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty")
    
    # Mock mode if no provider configured
    if PROVIDER == ProviderType.MOCK or not (GROQ_API_KEY or TOGETHER_API_KEY):
        response = await generate_mock_response(request.messages, request.tools)
        return ChatResponse(**response)
    
    try:
        # Chat with tool support
        response = await chat_with_tools(
            messages=request.messages,
            model=request.model,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            tools=request.tools
        )
        
        return ChatResponse(**response)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")


@app.post("/v1/chat/completions/stream")
async def chat_completions_stream(request: ChatRequest):
    """Streaming chat completions with Server-Sent Events"""
    
    if not request.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty")
    
    async def generate():
        try:
            provider_model = get_provider_model(request.model)
            
            if PROVIDER == ProviderType.GROQ:
                response_gen = query_groq(
                    [m.model_dump(exclude_none=True) for m in request.messages],
                    provider_model,
                    request.max_tokens,
                    request.temperature,
                    tools=[t.model_dump() for t in request.tools] if request.tools else None,
                    stream=True
                )
            elif PROVIDER == ProviderType.TOGETHER:
                response_gen = query_together(
                    [m.model_dump(exclude_none=True) for m in request.messages],
                    provider_model,
                    request.max_tokens,
                    request.temperature,
                    tools=[t.model_dump() for t in request.tools] if request.tools else None,
                    stream=True
                )
            else:
                # Fall back to non-streaming for other providers
                response = await chat_with_tools(
                    messages=request.messages,
                    model=request.model,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    tools=request.tools
                )
                yield f"data: {json.dumps(response)}\n\n"
                yield "data: [DONE]\n\n"
                return
            
            async for chunk in response_gen:
                if chunk.strip() == "[DONE]":
                    yield "data: [DONE]\n\n"
                else:
                    yield f"data: {chunk}\n\n"
        
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
