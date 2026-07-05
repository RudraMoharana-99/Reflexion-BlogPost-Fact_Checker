from typing import Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import START, END, StateGraph, MessagesState

from chains import revisor, first_responder
from tool_executor import execute_queries

MAX_ITERATIONS = 3

def draft_node(state: MessagesState):
    """Draft initial tecnical blog post from given topic."""
    response = first_responder.invoke({"messages": state["messages"]})
    return {"messages": [response]}

def revise(state: MessagesState):
    """Revise the answer based on the results."""
    response = revisor.invoke({"messages": state["messages"]})
    return {"messages": [response]}

def should_continue(state: MessagesState) -> Literal["execute_queries", END]: # type: ignore
    """Determine whether to continue or end based on iteration count."""
    count_tool_visits = sum(
        isinstance(item, ToolMessage) for item in state["messages"]
    )
    num_iterations = count_tool_visits

    if num_iterations >= MAX_ITERATIONS:
        return END
    return "execute_queries"

builder = StateGraph(MessagesState)

builder.add_node("draft", draft_node)
builder.add_node("execute_queries", execute_queries)
builder.add_node("revise", revise)

builder.add_edge(START, "draft")
builder.add_edge("draft", "execute_queries")
builder.add_edge("execute_queries", "revise")

builder.add_conditional_edges("revise", should_continue, path_map={"execute_queries": "execute_queries", END: END})

graph = builder.compile()

graph.get_graph().draw_mermaid_png(output_file_path="blog.png")

    

if __name__ == "__main__":
    from langchain_core.messages import HumanMessage
    
    topic = "Write about how LangGraph enables Reflection agents for agentic AI workflows."
    
    result = graph.invoke({"messages": [HumanMessage(content=topic)]})
    
    # Extract the final revised post
    last_ai_msg = next(
        (m for m in reversed(result["messages"])
         if isinstance(m, AIMessage) and m.tool_calls),
        None
    )
    
    if last_ai_msg:
        args = last_ai_msg.tool_calls[0]["args"]
        print("=" * 60)
        print("FINAL POST")
        print("=" * 60)
        print(args.get("post"))
        print("\n" + "=" * 60)
        print("REFERENCES")
        print("=" * 60)
        for ref in args.get("references", []):
            print(f"- {ref}")
        print("\n" + "=" * 60)
        print(f"Total iterations: {sum(1 for m in result['messages'] if isinstance(m, ToolMessage))}")
