"""
llm_service.py

Provides the LLM service layer for the chatbot.
Initializes the Gemini model via LangChain and manages system prompt configuration.
"""

import logging
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage
from src.config.config import setup_logging, config
from src.config.env_config import env_config
from src.state.agent_state import DEFAULT_SYSTEM_PROMPT

# Logger
setup_logging()
logger = logging.getLogger(__name__)


def get_llm() -> ChatGoogleGenerativeAI:
    """
    Initialize and return the Gemini LLM instance.
    
    Returns:
        ChatGoogleGenerativeAI instance configured with API key and model.
    
    Raises:
        ValueError: If GEMINI_API_KEY is not configured.
    """
    if not env_config.GEMINI_API_KEY:
        logger.error("GEMINI_API_KEY not found in environment")
        raise ValueError("GEMINI_API_KEY must be configured")
    
    logger.info(f"Initializing Gemini model: {config.GEMINI_MODEL}")
    
    llm = ChatGoogleGenerativeAI(
        model=config.GEMINI_MODEL,
        google_api_key=env_config.GEMINI_API_KEY,
        temperature=0.7,
        max_output_tokens=2048,
    )
    
    logger.info("Gemini LLM initialized successfully")
    return llm


def get_system_prompt(custom_prompt: str = None) -> str:
    """
    Get the system prompt to use for the agent.
    
    Args:
        custom_prompt: Optional custom system prompt from state.
    
    Returns:
        System prompt string (custom if provided, otherwise default).
    """
    if custom_prompt:
        logger.info("Using custom system prompt from state")
        return custom_prompt
    
    logger.info("Using DEFAULT_SYSTEM_PROMPT")
    return DEFAULT_SYSTEM_PROMPT


def create_system_message(system_prompt: str = None) -> SystemMessage:
    """
    Create a SystemMessage for the conversation.
    
    Note: We create a fresh SystemMessage on each invocation rather than
    storing it in state because:
    1. System messages don't need to be persisted across turns
    2. Keeps state focused on user/AI conversation history
    3. Allows dynamic system prompt changes per turn if needed
    
    Args:
        system_prompt: Optional custom system prompt.
    
    Returns:
        SystemMessage instance with the configured prompt.
    """
    prompt = get_system_prompt(system_prompt)
    return SystemMessage(content=prompt)


logger.info("LLM service module loaded successfully")
