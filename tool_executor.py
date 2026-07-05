from dotenv import load_dotenv

load_dotenv()

from langchain_tavily import TavilySearch
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import ToolNode
from schemas import ReflectedPost, RevisedPost

tavily_tool = TavilySearch(max_results=3)

def run_queries(search_queries:list[str], **kwargs):
    """Run the generated concerns"""
    return tavily_tool.batch([{"query": query} for query in search_queries])


execute_queries = ToolNode(
    tools=[
        StructuredTool.from_function(run_queries, name=ReflectedPost.__name__),
        StructuredTool.from_function(run_queries, name=RevisedPost.__name__),
    ]
)


if __name__ == "__main__":
    # Call the underlying function directly - simpler test
    results = run_queries(
        search_queries=["LangGraph conditional edges documentation"]
    )
    print("Direct search results:")
    print(results)