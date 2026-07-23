"""
agent_graph.py

Assembles the LangGraph ReAct agent using StateGraph.
Implements the agent-tool loop with conditional edges and tool calling.
"""

import logging
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import SystemMessage, AIMessage
from src.config.config import setup_logging
from src.state.agent_state import AgentState
from src.services.llm_service import get_llm, create_system_message
from src.tools.weather_tool import weather_tool
from src.tools.web_serach import web_search_tool
from src.memory.mongo_memory import mongo_memory

# Logger
setup_logging()
logger = logging.getLogger(__name__)

# Import existing tools (do not redefine them)
TOOLS = [weather_tool, web_search_tool]

# Initialize LLM with tool binding
llm = get_llm()
llm_with_tools = llm.bind_tools(TOOLS)

logger.info(f"LLM bound with {len(TOOLS)} tools: {[tool.name for tool in TOOLS]}")


def agent_node(state: AgentState) -> dict:
    """
    Main agent node that invokes the LLM with tools.
    
    This node:
    1. Retrieves the system prompt from state (or uses default)
    2. Constructs the message list with SystemMessage + conversation history
    3. Invokes the LLM with tool bindings
    4. Returns the updated messages
    
    Note: We reconstruct the SystemMessage fresh each turn rather than storing it
    in state because system messages are not part of the conversational history
    and don't need persistence. This keeps state lean and focused on actual
    user/assistant exchanges.
    
    Args:
        state: Current AgentState with messages and configuration.
    
    Returns:
        Dict with updated messages list including the AI response.
    """
    session_id = state.get("session_id", "unknown")
    logger.info(f"Agent node invoked for session_id={session_id}")
    
    # Get system prompt from state or use default
    system_prompt = state.get("system_prompt")
    system_message = create_system_message(system_prompt)
    
    # Construct full message list: system + conversation history
    # System message is prepended fresh each time (not stored in state)
    messages = [system_message] + state["messages"]
    
    logger.info(f"Invoking LLM with {len(state['messages'])} conversation messages")
    
    try:
        # Invoke LLM with tools
        response = llm_with_tools.invoke(messages)
        
        # Log tool calls if present
        if isinstance(response, AIMessage) and response.tool_calls:
            logger.info(f"LLM requested {len(response.tool_calls)} tool calls: "
                       f"{[tc['name'] for tc in response.tool_calls]}")
        else:
            logger.info("LLM generated direct response (no tool calls)")
        
        return {"messages": [response]}
    
    except Exception as e:
        logger.error(f"Error in agent node: {e}", exc_info=True)
        # Return error message as AI response
        error_msg = AIMessage(content=f"I encountered an error processing your request: {str(e)}")
        return {"messages": [error_msg]}


# Create ToolNode for executing tools
tool_node = ToolNode(TOOLS)
logger.info("ToolNode created with bound tools")


def build_graph():
    """
    Build and compile the ReAct agent StateGraph.
    
    Graph structure:
        START → agent → conditional:
                         - if tool_calls: → tools → agent (loop)
                         - else: → END
    
    Returns:
        Compiled StateGraph with checkpointer and store attached.
    """
    logger.info("Building agent StateGraph")
    
    # Initialize StateGraph with AgentState schema
    graph = StateGraph(AgentState)
    
    # Add nodes
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    
    # Add edges
    # START → agent
    graph.add_edge(START, "agent")
    
    # agent → conditional routing
    # Uses tools_condition: routes to "tools" if last AIMessage has tool_calls, else END
    graph.add_conditional_edges(
        "agent",
        tools_condition,
        # tools_condition returns "tools" or END
    )
    
    # tools → agent (loop back so LLM can process tool results)
    graph.add_edge("tools", "agent")
    
    logger.info("Graph structure defined: START → agent → [tools | END], tools → agent")
    
    # Compile graph with checkpointer and store
    checkpointer = mongo_memory.get_checkpointer()
    store = mongo_memory.get_store()
    
    compiled_graph = graph.compile(
        checkpointer=checkpointer,
        store=store
    )
    
    logger.info("Graph compiled with MongoDB checkpointer and store")
    return compiled_graph


# Singleton compiled graph instance (initialized on import)
# Will be set after memory is initialized in main.py
compiled_graph = None


def initialize_graph():
    """
    Initialize the compiled graph after memory is ready.
    Should be called from main.py after mongo_memory.connect().
    """
    global compiled_graph
    compiled_graph = build_graph()
    logger.info("Agent graph initialized and ready")
    return compiled_graph


def get_compiled_graph():
    """
    Get the compiled graph instance.
    
    Returns:
        Compiled StateGraph.
    
    Raises:
        RuntimeError: If graph not initialized.
    """
    if compiled_graph is None:
        raise RuntimeError("Graph not initialized. Call initialize_graph() first.")
    return compiled_graph


logger.info("Agent graph module loaded successfully")
