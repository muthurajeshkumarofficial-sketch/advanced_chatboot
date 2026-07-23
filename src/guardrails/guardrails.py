"""
guardrails.py

Implements input and output validation guardrails to ensure safe, quality interactions.

Input guardrails: Validate user input before it reaches the LLM
Output guardrails: Validate model responses before returning to user
"""

import logging
import re
from typing import Dict, Any
from src.config.config import setup_logging

# Logger
setup_logging()
logger = logging.getLogger(__name__)

# Guardrail configuration
MAX_INPUT_LENGTH = 10000  # characters
MIN_INPUT_LENGTH = 1
MAX_OUTPUT_LENGTH = 20000  # characters

# Patterns that might indicate prompt injection attempts
PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(previous|all|above|prior)\s+(instructions?|prompts?|rules?)",
    r"disregard\s+(previous|all|above)\s+(instructions?|prompts?)",
    r"forget\s+(everything|all|previous)",
    r"you\s+are\s+now\s+a",
    r"new\s+(role|instruction|prompt)",
    r"system\s*:\s*",  # Attempting to inject system messages
]


class GuardrailViolation(Exception):
    """Raised when a guardrail check fails."""
    pass


def validate_input(user_input: str) -> Dict[str, Any]:
    """
    Validate user input before sending to the LLM.
    
    Checks:
    - Input is not empty
    - Input length is within bounds
    - Input doesn't contain obvious prompt injection patterns
    
    Args:
        user_input: Raw user input string.
    
    Returns:
        Dict with 'valid' (bool) and 'reason' (str) if invalid, or 'sanitized_input' if valid.
    
    Raises:
        GuardrailViolation: If validation fails.
    """
    logger.info("Running input guardrail validation")
    
    # Check for empty input
    if not user_input or not user_input.strip():
        logger.warning("Input guardrail failed: empty input")
        return {
            "valid": False,
            "reason": "Input cannot be empty."
        }
    
    # Check input length
    input_length = len(user_input)
    if input_length < MIN_INPUT_LENGTH:
        logger.warning(f"Input guardrail failed: too short ({input_length} chars)")
        return {
            "valid": False,
            "reason": f"Input too short (minimum {MIN_INPUT_LENGTH} character)."
        }
    
    if input_length > MAX_INPUT_LENGTH:
        logger.warning(f"Input guardrail failed: too long ({input_length} chars)")
        return {
            "valid": False,
            "reason": f"Input too long (maximum {MAX_INPUT_LENGTH} characters)."
        }
    
    # Check for prompt injection patterns
    # Note: This is a basic check; sophisticated attacks may bypass it
    user_input_lower = user_input.lower()
    for pattern in PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, user_input_lower, re.IGNORECASE):
            logger.warning(f"Input guardrail failed: potential prompt injection detected (pattern: {pattern})")
            return {
                "valid": False,
                "reason": "Input contains potentially unsafe patterns."
            }
    
    # Input passed all checks
    logger.info(f"Input guardrail passed ({input_length} chars)")
    return {
        "valid": True,
        "sanitized_input": user_input.strip()  # Basic sanitization: strip whitespace
    }


def validate_output(model_output: str, user_input: str) -> Dict[str, Any]:
    """
    Validate model output before returning to user.
    
    Checks:
    - Output is not empty
    - Output length is within bounds
    - Code-related responses contain properly fenced code blocks
    
    Args:
        model_output: The LLM's generated response.
        user_input: The original user input (for context).
    
    Returns:
        Dict with 'valid' (bool), 'reason' (str) if invalid, or 'sanitized_output' if valid.
    """
    logger.info("Running output guardrail validation")
    
    # Check for empty output
    if not model_output or not model_output.strip():
        logger.error("Output guardrail failed: empty response from model")
        return {
            "valid": False,
            "reason": "Model generated empty response.",
            "fallback": "I apologize, but I wasn't able to generate a proper response. Please try rephrasing your question."
        }
    
    # Check output length
    output_length = len(model_output)
    if output_length > MAX_OUTPUT_LENGTH:
        logger.warning(f"Output guardrail warning: response very long ({output_length} chars)")
        # Truncate rather than reject
        truncated = model_output[:MAX_OUTPUT_LENGTH] + "\n\n[Response truncated due to length]"
        return {
            "valid": True,
            "sanitized_output": truncated,
            "truncated": True
        }
    
    # Check code formatting if the input or output suggests code content
    # Look for code-related keywords in input or code-like patterns in output without fences
    code_keywords = ["code", "function", "class", "method", "script", "program", "snippet", 
                     "algorithm", "implement", "write", "create", "def ", "import ", "const ", 
                     "let ", "var ", "public ", "private ", "void ", "return "]
    
    contains_code_request = any(keyword in user_input.lower() for keyword in code_keywords)
    
    # Check if output contains code-like patterns without proper fencing
    has_code_fence = "```" in model_output
    potential_code_patterns = [
        r'\bdef\s+\w+\s*\(',
        r'\bclass\s+\w+',
        r'\bimport\s+\w+',
        r'\bfunction\s+\w+\s*\(',
        r'\bconst\s+\w+\s*=',
        r'\blet\s+\w+\s*=',
        r'\bpublic\s+\w+',
    ]
    
    has_code_patterns = any(re.search(pattern, model_output) for pattern in potential_code_patterns)
    
    if (contains_code_request or has_code_patterns) and not has_code_fence:
        logger.warning("Output guardrail warning: code-related response missing proper fencing")
        # Don't reject, but log the warning for monitoring
        # In production, you might want to auto-wrap detected code or reject
        logger.warning("Model may have violated code fencing requirement in system prompt")
    
    # Output passed validation
    logger.info(f"Output guardrail passed ({output_length} chars)")
    return {
        "valid": True,
        "sanitized_output": model_output.strip()
    }


def get_fallback_response(error_type: str = "general") -> str:
    """
    Get a safe fallback response when guardrails fail.
    
    Args:
        error_type: Type of error ("input", "output", "general").
    
    Returns:
        Safe fallback message string.
    """
    fallbacks = {
        "input": "I'm sorry, but I couldn't process your input. Please try rephrasing your question.",
        "output": "I apologize, but I encountered an issue generating a response. Please try again.",
        "general": "I'm sorry, but something went wrong. Please try again or contact support if the issue persists."
    }
    
    return fallbacks.get(error_type, fallbacks["general"])


logger.info("Guardrails module loaded successfully")
