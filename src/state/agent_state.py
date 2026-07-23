"""
agent_state.py

Defines the AgentState TypedDict that flows through the LangGraph StateGraph.
This state carries conversation messages, session/user IDs, and system prompt configuration.
"""

import logging
from typing import TypedDict, Annotated, Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from src.config.config import setup_logging

# Logger
setup_logging()
logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """
    State schema for the ReAct agent graph.
    
    Attributes:
        messages: List of conversation messages (system, human, AI, tool).
                  Annotated with add_messages reducer to append new messages.
        session_id: Unique identifier for the conversation session (required).
                    Used as thread_id for short-term memory checkpointing.
        user_id: Optional user identifier for long-term memory and personalization.
                 When auth is integrated, this will be populated from JWT/session.
        system_prompt: Optional custom system prompt for this session.
                       If not provided, DEFAULT_SYSTEM_PROMPT is used.
    """
    messages: Annotated[list[BaseMessage], add_messages]
    session_id: str
    user_id: Optional[str]
    system_prompt: Optional[str]


# Default system prompt for the general-purpose chatbot
DEFAULT_SYSTEM_PROMPT = """You are a helpful, accurate, and knowledgeable AI assistant with access to specialized tools.

**Guidelines:**
1. **Use tools when needed**: If you lack current information or need real-time data (weather, web search, etc.), use the available tools rather than guessing or relying on potentially outdated knowledge.

2. **Code formatting**: When responding to code-related questions or providing code examples, ALWAYS use properly fenced code blocks with language specification:
   ```python
   # Your code here
   ```
   Never provide code as plain text.

3. **Accuracy**: Provide accurate, helpful responses. If you're uncertain, say so and suggest using a tool or asking for clarification.

4. **Conciseness**: Be clear and concise while ensuring completeness.

5. **Tool results**: When you receive tool results, integrate them naturally into your response to answer the user's question.

**Available Tools:**
- weather_tool: Get current weather conditions for a location
- web_search_tool: Search the web for current/recent information
- markdown_converter_tool: Convert documents to markdown format

Use these tools proactively when the user's question requires current data or information beyond your training."""


logger.info("AgentState and DEFAULT_SYSTEM_PROMPT defined successfully")
