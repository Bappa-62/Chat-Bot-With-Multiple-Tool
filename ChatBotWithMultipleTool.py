from langchain_community.tools import WikipediaQueryRun,ArxivQueryRun
from langchain_community.utilities import WikipediaAPIWrapper,ArxivAPIWrapper
from langchain_community.tools.tavily_search import TavilySearchResults
from pprint import  pprint
from langchain_core.messages import  AIMessage,HumanMessage
from langchain_core.messages import AnyMessage
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages ## Reducers
from IPython.display import Image,display
from langgraph.graph import StateGraph,START,END
from langgraph.prebuilt import ToolNode,tools_condition
from dotenv import load_dotenv

import os
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

## Wikipedia Tool
api_wrapper = WikipediaAPIWrapper(top_k_results=3,doc_content_chars_max=200)
Wiki = WikipediaQueryRun(api_wrapper=api_wrapper)

## Tavily Tool
tavily = TavilySearchResults()

## Arxiv Tool
api_wrapper = ArxivAPIWrapper(top_k_results=3,doc_content_chars_max=200)
Arxiv = ArxivQueryRun(api_wrapper=api_wrapper)

tools=[Wiki,tavily,Arxiv]

## LLM with binding with Tool
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools(tools)

## State Class Definition
class State(TypedDict):
    messages:Annotated[list[AnyMessage],add_messages]

## Tool defined as State
def llm_tool(state:State):
    return {"messages":[llm_with_tools.invoke(state["messages"])]}

Graph = StateGraph(State)

## Add Node
Graph.add_node("llm",llm_tool)
Graph.add_node("tools",ToolNode(tools))
## Add Edge
Graph.add_edge(START,"llm")
Graph.add_conditional_edges(
    "llm",
    tools_condition
)
Graph.add_edge("tools",END)
## Build and Display the graph
Builder = Graph.compile()
display(Image(Builder.get_graph().draw_mermaid_png()))

## Invocation with First Tool calling
messages = Builder.invoke({"messages":[HumanMessage(content="What is Machine Learning?")]})
for message in messages["messages"]:
    message.pretty_print()

## Invocation with Second Tool calling 
messages = Builder.invoke({"messages":[HumanMessage(content="What is the recent news about The Odyssey Movie?")]})
for message in messages["messages"]:
    message.pretty_print()