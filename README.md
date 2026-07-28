# Free AI Chat API

A free AI chat interface API built with FastAPI that connects to free AI providers like Hugging Face.

## Features

- **Free to use** - Works with Hugging Face's free Inference API
- **Multiple models** - Support for Mistral, Phi-3, Gemma, and more
- **OpenAI-compatible** - Includes `/v1/chat/completions` endpoint
- **Conversation history** - Maintains context across multiple messages
- **CORS enabled** - Ready for frontend integration
- **Mock mode** - Test without API key

## Quick Start

### 1. Get a Free Hugging Face Token

1. Visit [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Create a free account
3. Generate a new token (read access is sufficient)

### 2. Configure Environment

Create a `.env` file in the project directory:

```bash
HF_API_TOKEN=your_huggingface_token_here
AI_PROVIDER=huggingface
```

Or set environment variables directly:

```bash
export HF_API_TOKEN=your_huggingface_token_here
export AI_PROVIDER=huggingface
```

### 3. Install Dependencies

```bash
pip install fastapi uvicorn httpx python-dotenv requests
```

### 4. Run the Server

```bash
python main.py
```

Or with uvicorn directly:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

## API Endpoints

### GET `/`
Health check and API information

### GET `/health`
Health status check

### GET `/models`
List available AI models

### POST `/chat`
Send a chat message and get AI response

**Request Body:**
```json
{
  "messages": [
    {"role": "user", "content": "Hello, how are you?"}
  ],
  "model": "default",
  "max_tokens": 150,
  "temperature": 0.7
}
```

**Response:**
```json
{
  "response": "Hello! I'm doing well, thank you for asking. How can I help you today?",
  "model": "mistralai/Mistral-7B-Instruct-v0.3",
  "usage": {
    "prompt_length": 45,
    "response_length": 67
  }
}
```

### POST `/v1/chat/completions`
OpenAI-compatible endpoint for drop-in replacement

## Available Models

| Model ID | Name | Description |
|----------|------|-------------|
| `default` | Mistral 7B Instruct | Good general purpose chatbot |
| `mistral` | Mistral 7B Instruct v0.3 | Mistral AI's instruction-tuned model |
| `phi` | Phi-3 Mini | Microsoft's compact but capable model |
| `gemma` | Gemma 2B | Google's lightweight open model |

## Example Usage

### Using curl

```bash
# Basic chat
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is AI?"}],
    "model": "default"
  }'

# With conversation history
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Hello"},
      {"role": "assistant", "content": "Hi there!"},
      {"role": "user", "content": "How are you?"}
    ]
  }'
```

### Using Python

```python
import requests

response = requests.post(
    "http://localhost:8000/chat",
    json={
        "messages": [
            {"role": "user", "content": "Explain quantum computing"}
        ],
        "model": "default",
        "max_tokens": 200
    }
)

print(response.json()["response"])
```

### Using JavaScript/Fetch

```javascript
const response = await fetch('http://localhost:8000/chat', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    messages: [
      { role: 'user', content: 'Hello!' }
    ],
    model: 'default'
  }),
});

const data = await response.json();
console.log(data.response);
```

## Testing Without API Key

If you don't set `HF_API_TOKEN`, the API will run in mock mode and return sample responses. This is useful for testing your integration before getting an API key.

## Configuration Options

| Variable | Description | Default |
|----------|-------------|---------|
| `HF_API_TOKEN` | Hugging Face API token | `""` (mock mode) |
| `AI_PROVIDER` | AI provider (`huggingface` or `mock`) | `huggingface` |

## Interactive Documentation

Once running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## License

MIT License - Free to use and modify
