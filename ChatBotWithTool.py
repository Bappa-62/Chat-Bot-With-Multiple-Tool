from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages ## Reducers
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pprint import pprint
from typing import Annotated
from IPython.display import Image,display
from langgraph.graph import StateGraph,START,END
from dotenv import load_dotenv
from langgraph.prebuilt import ToolNode,tools_condition
load_dotenv()
import os
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

## Tool Function Definition
def mutiply(a:int, b:int) -> int:
    """ Add a and b
    Args:
         a (int): _description_
         b (int): _description_

    Returns:
         int: _description_
    """
    return a*b

## Chat Model
llm = ChatOpenAI(model="gpt-4o")

## Binding the Tools
llm_with_tools = llm.bind_tools([mutiply])
llm_with_tools

from langchain_core.messages import AnyMessage

## Using Messages as State
class State(TypedDict):
    messages:Annotated[list[AnyMessage],add_messages]

## Tool Calling
def llm_tool(state:State):
    return {"messages":[llm_with_tools.invoke(state["messages"])]}


initial_message = [AIMessage(content=f"Hey! what's up?",name="LLM")]
initial_message.append(HumanMessage(content=f"I want to learn AI and Cloud",name="Bappa"))
initial_message

### Reducers add_messages is to append instead of override
add_messages = (initial_message,[AIMessage(content=f"Which Cloud platform you want to master?",name="LLM")])
add_messages

## ........  This is to check the Reducer functionality... 

tools=[mutiply]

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
Builder = Graph.compile()
display(Image(Builder.get_graph().draw_mermaid_png()))

## Invocation with Tool calling
messages = Builder.invoke({"messages":[HumanMessage(content="What is 10 multiply by 10?")]})
for message in messages["messages"]:
    message.pretty_print()

## Invocation without Tool calling

messages = Builder.invoke({"messages":[HumanMessage(content="What are the AWS AI Services?")]})
for message in messages["messages"]:
    message.pretty_print()