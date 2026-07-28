"""
Free AI Chat Interface API

A simple FastAPI-based chat interface that connects to free AI providers.
Supports multiple backends including Hugging Face Inference API and other free options.
"""

import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(
    title="Free AI Chat API",
    description="A free AI chat interface API supporting multiple providers",
    version="1.0.0"
)

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: str  # "user", "assistant", or "system"
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]
    model: Optional[str] = "default"
    max_tokens: Optional[int] = 150
    temperature: Optional[float] = 0.7


class ChatResponse(BaseModel):
    response: str
    model: str
    usage: Optional[dict] = None


# Configuration for free AI providers
HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")
PROVIDER = os.getenv("AI_PROVIDER", "huggingface")  # Options: huggingface, mock


def get_hf_model(model_name: str) -> str:
    """Map model names to Hugging Face model IDs"""
    model_mapping = {
        "default": "mistralai/Mistral-7B-Instruct-v0.3",
        "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
        "llama": "meta-llama/Llama-2-7b-chat-hf",
        "phi": "microsoft/Phi-3-mini-4k-instruct",
        "gemma": "google/gemma-2b-it",
    }
    return model_mapping.get(model_name, model_mapping["default"])


def format_messages_for_hf(messages: List[Message]) -> str:
    """Format conversation history for Hugging Face models"""
    formatted = ""
    for msg in messages:
        if msg.role == "user":
            formatted += f"[INST] {msg.content} [/INST]"
        elif msg.role == "assistant":
            formatted += f" {msg.content}"
        elif msg.role == "system":
            formatted += f"<<SYS>> {msg.content} <</SYS>>\n"
    return formatted


async def query_huggingface(prompt: str, model_id: str, max_tokens: int, temperature: float) -> str:
    """Query Hugging Face Inference API"""
    if not HF_API_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="Hugging Face API token not configured. Set HF_API_TOKEN environment variable."
        )
    
    api_url = f"https://api-inference.huggingface.co/models/{model_id}"
    headers = {
        "Authorization": f"Bearer {HF_API_TOKEN}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "return_full_text": False
        }
    }
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            response = await client.post(api_url, headers=headers, json=payload)
            response.raise_for_status()
            result = response.json()
            
            # Handle different response formats
            if isinstance(result, list) and len(result) > 0:
                return result[0].get("generated_text", "No response generated")
            elif isinstance(result, dict):
                return result.get("generated_text", "No response generated")
            else:
                return str(result)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 503:
                raise HTTPException(
                    status_code=503,
                    detail="Model is loading. Please try again in a few seconds."
                )
            raise HTTPException(status_code=e.response.status_code, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error querying AI: {str(e)}")


def generate_mock_response(messages: List[Message]) -> str:
    """Generate a mock response for testing without API key"""
    last_user_message = ""
    for msg in reversed(messages):
        if msg.role == "user":
            last_user_message = msg.content
            break
    
    return f"This is a mock response. I received your message: '{last_user_message[:100]}'. To get real AI responses, please set the HF_API_TOKEN environment variable with your Hugging Face API token (free at https://huggingface.co/settings/tokens)."


@app.get("/")
async def root():
    """API health check and info"""
    return {
        "message": "Welcome to Free AI Chat API",
        "version": "1.0.0",
        "endpoints": {
            "chat": "/chat (POST)",
            "models": "/models (GET)",
            "health": "/health (GET)"
        },
        "configured_provider": PROVIDER,
        "hf_token_configured": bool(HF_API_TOKEN)
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "provider": PROVIDER,
        "api_token_set": bool(HF_API_TOKEN)
    }


@app.get("/models")
async def list_models():
    """List available AI models"""
    return {
        "models": [
            {
                "id": "default",
                "name": "Mistral 7B Instruct",
                "description": "Default model - Good general purpose chatbot"
            },
            {
                "id": "mistral",
                "name": "Mistral 7B Instruct v0.3",
                "description": "Mistral AI's instruction-tuned model"
            },
            {
                "id": "phi",
                "name": "Phi-3 Mini",
                "description": "Microsoft's compact but capable model"
            },
            {
                "id": "gemma",
                "name": "Gemma 2B",
                "description": "Google's lightweight open model"
            }
        ],
        "note": "Models are served via Hugging Face Inference API"
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a chat message and get AI response
    
    - **messages**: Array of conversation messages with role and content
    - **model**: Model to use (default, mistral, phi, gemma)
    - **max_tokens**: Maximum tokens in response (default: 150)
    - **temperature**: Response creativity (0.0-1.0, default: 0.7)
    """
    if not request.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty")
    
    # Get the last user message for context
    user_messages = [m for m in request.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="At least one user message is required")
    
    if PROVIDER == "mock" or not HF_API_TOKEN:
        # Return mock response if no API token
        response_text = generate_mock_response(request.messages)
        return ChatResponse(
            response=response_text,
            model=request.model,
            usage={"note": "Mock response - configure HF_API_TOKEN for real AI"}
        )
    
    # Format messages for the model
    model_id = get_hf_model(request.model)
    prompt = format_messages_for_hf(request.messages)
    
    # Query the AI
    response_text = await query_huggingface(
        prompt=prompt,
        model_id=model_id,
        max_tokens=request.max_tokens,
        temperature=request.temperature
    )
    
    return ChatResponse(
        response=response_text.strip(),
        model=model_id,
        usage={
            "prompt_length": len(prompt),
            "response_length": len(response_text)
        }
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    """
    OpenAI-compatible chat completions endpoint
    
    This allows using this API as a drop-in replacement for OpenAI's API
    """
    chat_response = await chat(request)
    
    return {
        "id": "chatcmpl-free-ai",
        "object": "chat.completion",
        "created": int(os.getenv("CURRENT_TIMESTAMP", "0")),
        "model": chat_response.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": chat_response.response
                },
                "finish_reason": "stop"
            }
        ],
        "usage": chat_response.usage
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
