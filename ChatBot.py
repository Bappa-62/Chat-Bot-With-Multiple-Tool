from typing import TypedDict
from langgraph.graph import StateGraph, START, END

## Reducers.
from typing import Annotated
from langgraph.graph.message import add_messages ## Reducers.

class State(TypedDict):
    messages:Annotated[list,add_messages]
    

import os
from dotenv import load_dotenv
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o")
llm.invoke("Hello")

from langchain_groq import ChatGroq
llm_groq = ChatGroq(model="llama-3.1-8b-instant")
llm_groq.invoke("Hi, I am Bappa. I am watching FIFA nowadays.")

def chatbot(state:State):
    return {"messages":[llm_groq.invoke("messages")]}

graph = StateGraph(State)
graph.add_node("ChatBot",chatbot) ## Node -> ChatBot , Function Name -> chatbot
graph.add_edge(START,"ChatBot")
graph.add_edge("ChatBot",END)
Compiled_graph = graph.compile()

## Display the Graph.
from IPython.display import Image,display
display(Image(Compiled_graph.get_graph().draw_mermaid_png()))

Compiled_graph.invoke({"messages":"Hi, I am Bappa, I am supporting Argentina in FIFA26."})

## Streaming The Response.
for event in Compiled_graph.stream({"messages":"Hi, I am Bappa"},stream_mode="updates"): ## values
    print(event)
