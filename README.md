# Production-Grade Free AI Chat API

A production-ready, **free** AI chat interface with **tool calling**, **streaming**, and support for multiple inference backends.

## 🚀 Key Features

### ✅ Tool Calling / Function Calling
Execute real-world actions directly from AI conversations:
- **`read_file`** - Read file contents securely (sandboxed to `/workspace`)
- **`list_directory`** - List files and directories
- **`execute_sql_query`** - Query SQLite databases (SELECT only for safety)
- **`web_search`** - Search the web via DuckDuckGo (no API key needed)
- **`calculate`** - Safe mathematical calculations

### ✅ Multiple Free Inference Providers
Choose your backend:
1. **Groq** ⭐ (Recommended) - Blazing fast, free tier with generous limits
   - Llama 3.1 8B/70B, Mixtral 8x7B, Gemma 2
   - Sign up: https://console.groq.com/keys

2. **Together AI** - High-quality models, free tier available
   - Llama 3.1, Mixtral, and more
   - Sign up: https://api.together.xyz/

3. **Ollama** - Run models locally (completely free)
   - Self-hosted, no rate limits
   - Install: https://ollama.ai/

4. **HuggingFace TGI** - Deploy your own TGI endpoint

### ✅ Production Features
- **Streaming responses** (Server-Sent Events)
- **Rate limiting** (configurable per IP)
- **Automatic retry logic**
- **OpenAI-compatible API** (`/v1/chat/completions`)
- **CORS enabled** for frontend integration
- **Mock mode** for testing without API keys

---

## 📦 Installation

```bash
pip install fastapi uvicorn httpx pydantic python-dotenv

export GROQ_API_KEY="your_groq_key_here"
export AI_PROVIDER="groq"

python main.py
```

Server runs at `http://localhost:8000`.

---

## 🔧 Configuration (.env file)

```bash
AI_PROVIDER=groq
GROQ_API_KEY=gsk_xxxxxxxxxxxxx
RATE_LIMIT_REQUESTS=60
RATE_LIMIT_WINDOW=60
PORT=8000
```

---

## 📖 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info |
| `/health` | GET | Health check |
| `/models` | GET | List models |
| `/tools` | GET | List tools |
| `/v1/chat/completions` | POST | Chat with AI |
| `/v1/chat/completions/stream` | POST | Streaming chat |

---

## 💡 Example Usage

```bash
# Basic chat
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'

# With tool calling
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "List files in /workspace"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "list_directory",
        "description": "List directory",
        "parameters": {
          "type": "object",
          "properties": {"dir_path": {"type": "string"}},
          "required": ["dir_path"]
        }
      }
    }]
  }'
```

---

## 🔐 Security

- File operations sandboxed to `/workspace`
- SQL queries limited to SELECT only
- Rate limiting enabled by default
- No arbitrary code execution

---

## 🎯 Use Cases

- Customer support bots with database access
- Code assistants that read project files
- Data analysis with SQL queries
- Research assistants with web search
- Personal automation with custom tools

MIT License
