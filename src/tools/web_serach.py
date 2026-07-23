"""
Web Search Tool - Tavily integration

Use this tool whenever the user asks for information that is
time-sensitive, current, or beyond the model's training knowledge —
e.g. latest news, recent events, current prices, live scores,
today's date-dependent facts, or anything the model can't be
expected to know reliably from static/internal knowledge.
"""


import logging
from langchain.tools import tool
from tavily import TavilyClient
from src.config.env_config import env_config
from src.config.config import setup_logging



# Logger
setup_logging()
logger = logging.getLogger(__name__)

# validation
env_config.validate()

# Tavily API Key
tavily_key = env_config.TAVILY_API_KEY

# Tavily client
tavily_client = TavilyClient(api_key=tavily_key)


@tool
def web_search_tool(query: str) -> str:
    """
    Search the web for current, real-time, or recent information —
    such as latest news, current events, live data, or anything
    time-sensitive that requires up-to-date sources rather than
    static knowledge.

    Args:
        query: The search query describing what current information is needed.

    Returns:
        A formatted string summarizing the top search results,
        or an error message if the search fails.
    """
    if not query:
        return "Error: 'query' is required."

    logger.info(f"Web search tool called with query: '{query}'")

    try:
        results = tavily_client.search(
            query=query,
            search_depth="advanced",
            topic="news",
            max_results=5,
            include_answer=True,
        )

        answer = results.get("answer")
        sources = results.get("results", [])

        if not sources and not answer:
            logger.warning(f"No search results found for query: '{query}'")
            return f"No relevant results found for '{query}'."

        formatted_sources = "\n\n".join(
            f"Source: {item.get('title', 'Untitled')}\n"
            f"URL: {item.get('url', 'N/A')}\n"
            f"Published: {item.get('published_date', 'N/A')}\n"
            f"Content: {item.get('content', '')[:500]}"
            for item in sources
        )

        summary = f"Latest Web Search Results for: '{query}'\n\n"
        if answer:
            summary += f"Quick Answer: {answer}\n\n"
        summary += formatted_sources

        logger.info(f"Web search completed with {len(sources)} results")
        return summary

    except Exception as e:
        logger.error(f"Tavily API error: {e}")
        return f"Error fetching web search results: {e}"


if __name__ == "__main__":
    resp = web_search_tool.invoke({"query": "latest AI news today"})
    print(resp)