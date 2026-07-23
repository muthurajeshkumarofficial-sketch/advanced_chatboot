# ReAct Chatbot with LangGraph - Implementation Guide

## Overview

This is a production-ready general-purpose chatbot built with:
- **LangGraph** for ReAct agent pattern with tool calling
- **Gemini** (via LangChain) as the LLM
- **MongoDB** for short-term (session) and long-term (user) memory
- **FastAPI** for the REST API
- **Guardrails** for input/output validation

## Architecture

### Components

1. **State Management** (`src/state/agent_state.py`)
   - AgentState TypedDict with messages, session_id, user_id, system_prompt
   - DEFAULT_SYSTEM_PROMPT with code formatting and tool usage instructions

2. **LLM Service** (`src/services/llm_service.py`)
   - Initializes Gemini model via LangChain
   - Manages system prompt configuration

3. **Memory** (`src/memory/mongo_memory.py`)
   - MongoDBSaver: Short-term memory (checkpointer) per session
   - MongoDBStore: Long-term memory for user facts/preferences
   - Namespace logic: ("users", user_id) or ("sessions", session_id)

4. **Guardrails** (`src/guardrails/guardrails.py`)
   - Input validation: length checks, prompt injection detection
   - Output validation: empty response checks, code fence verification
   - Fallback responses for failed guardrails

5. **Agent Graph** (`src/graph/agent_graph.py`)
   - StateGraph with agent node and tool node
   - Conditional routing: agent → tools (if tool_calls) → agent | END
   - Tool binding: weather_tool, web_search_tool

6. **API** (`src/api/main.py`)
   - POST /chat endpoint with guardrails
   - GET / and /health endpoints
   - Startup validation and MongoDB connection
   - Global exception handling

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Ensure your `.env` file has:
```
GEMINI_API_KEY=your_gemini_key
MONGO_URI=mongodb://localhost:27017/
TAVILY_API_KEY=your_tavily_key
OPENWEATHER_API_KEY=your_openweather_key
```

### 3. Start MongoDB

Ensure MongoDB is running on localhost:27017 (or update MONGO_URI).

### 4. Run the Application

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

## API Usage

### POST /chat

**Request:**
```json
{
  "user_input": "What's the weather in Chennai, India?",
  "session_id": "user123_session1",
  "user_id": "user123",
  "system_prompt": null
}
```

**Response:**
```json
{
  "response": "Based on the current weather data...",
  "session_id": "user123_session1",
  "user_id": "user123"
}
```

### GET /health

**Response:**
```json
{
  "status": "healthy",
  "mongodb": "connected"
}
```

## Memory System

### Short-term Memory (Session-scoped)
- Persists full conversation state per session
- Keyed by `session_id` as `thread_id`
- Enables multi-turn conversations with context

### Long-term Memory (User-scoped)
- Ready for future user facts/preferences
- Namespace: ("users", user_id) when authenticated
- Falls back to ("sessions", session_id) without auth

## Guardrails

### Input Guardrails
- Reject empty input
- Enforce length limits (1-10,000 chars)
- Detect prompt injection patterns

### Output Guardrails
- Ensure non-empty responses
- Enforce max output length (20,000 chars)
- Verify code responses use fenced blocks
- Provide fallback responses on failure

## Tools

1. **weather_tool**: Get current weather for a location
2. **web_search_tool**: Search web for current information
3. **markdown_converter_tool**: Convert documents to markdown (not yet integrated in graph)

## System Prompt

The default system prompt instructs the model to:
- Use tools when lacking current information
- Format code with proper fencing (```language)
- Be accurate and concise
- Integrate tool results naturally

Custom system prompts can be provided per request.

## Logging

All modules use structured logging:
- Agent node invocations with session_id
- Tool invocations and results
- Guardrail pass/fail events
- Memory operations
- Errors with full context

## Error Handling

- Input validation errors → 400 Bad Request
- Agent errors → 500 Internal Server Error with logging
- Global exception handler for unhandled errors
- Graceful fallbacks for guardrail failures

## Future Enhancements

1. **Auth Integration**: Populate user_id from JWT/session
2. **Memory Tools**: Add explicit memory_read/memory_write tools
3. **Markdown Tool Integration**: Bind markdown_converter_tool to graph
4. **Streaming**: Add streaming support for long responses
5. **Rate Limiting**: Add per-user rate limits
6. **Metrics**: Add Prometheus/monitoring hooks

## Testing

Test the chat endpoint:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_input": "What is the weather in Chennai, India?",
    "session_id": "test_session_1"
  }'
```

Test multi-turn conversation (same session_id):

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_input": "What about Mumbai?",
    "session_id": "test_session_1"
  }'
```

## Project Structure

```
src/
├── api/
│   └── main.py              # FastAPI application
├── config/
│   ├── config.py            # Hardcoded configuration
│   └── env_config.py        # Environment variables
├── db/
│   └── mongo_db.py          # (Existing, not used in this implementation)
├── graph/
│   └── agent_graph.py       # LangGraph StateGraph
├── guardrails/
│   └── guardrails.py        # Input/output validation
├── memory/
│   └── mongo_memory.py      # MongoDB checkpointer & store
├── services/
│   └── llm_service.py       # LLM initialization
├── state/
│   └── agent_state.py       # AgentState and system prompt
└── tools/
    ├── weather_tool.py      # Weather API tool
    ├── web_serach.py        # Web search tool
    └── markdown_converter.py # Markdown conversion
```

## Notes

- System messages are reconstructed fresh each turn (not stored in state)
- Guardrails are separate, testable modules (not inline in graph)
- All existing tools are integrated as-is (no redefinition)
- Code responses must use fenced blocks per system prompt
- MongoDB connection is validated on startup




# Quick Start Guide

## Prerequisites
- Python 3.8+
- MongoDB running on localhost:27017
- API keys configured in `.env` file

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Verify environment variables:**
Check that your `.env` file contains:
- GEMINI_API_KEY
- MONGO_URI
- TAVILY_API_KEY
- OPENWEATHER_API_KEY

3. **Start MongoDB:**
```bash
# Make sure MongoDB is running
# Default: mongodb://localhost:27017/
```

## Running the Application

### Method 1: Using the convenience script
```bash
python run_server.py
```

### Method 2: Using uvicorn directly
```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

The server will start at: http://localhost:8000

## API Documentation

Once running, visit:
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

## Testing

Run the test suite (server must be running):
```bash
python test_chatbot.py
```

## Example Usage

### Using curl:
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_input": "What is the weather in Chennai, India?",
    "session_id": "my_session_1"
  }'
```

### Using Python:
```python
import requests

response = requests.post(
    "http://localhost:8000/chat",
    json={
        "user_input": "Hello! How are you?",
        "session_id": "session_123",
        "user_id": "user_456"
    }
)

print(response.json()["response"])
```

## Key Features

✅ **ReAct Agent Pattern** with LangGraph  
✅ **Tool Integration** (weather, web search)  
✅ **Memory** (session and user-scoped via MongoDB)  
✅ **Guardrails** (input/output validation)  
✅ **Code Formatting** (automatic code fence enforcement)  
✅ **Multi-turn Conversations** (context preserved per session)  
✅ **Structured Logging** (full operation visibility)  

## Troubleshooting

**Error: MongoDB connection failed**
- Ensure MongoDB is running
- Check MONGO_URI in .env file

**Error: GEMINI_API_KEY not found**
- Verify .env file exists and contains valid API key
- Check that python-dotenv is installed

**Error: Module not found**
- Run: `pip install -r requirements.txt`
- Ensure you're in the project root directory

## Next Steps

See `README_IMPLEMENTATION.md` for detailed architecture and implementation notes.
