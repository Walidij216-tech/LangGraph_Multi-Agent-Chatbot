# In this first step, we will build a simple LangGraph workflow
# with a single chatbot node connected between the START and END nodes.
# The user message will be passed to the LLM, and the generated
# response will be returned as the final output.


from dotenv import load_dotenv
from typing import Annotated, Literal #will be used in LangGraph
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
#from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langchain_ollama import ChatOllama


load_dotenv

llm=ChatOllama(
model="mistral",
    temperature=0
    
)

#setting up the state of our graph
class State (TypedDict):#the type/the inheritance of our class
    messages: Annotated[list,add_messages] #the messages will be with list type using the add_messages function: provided by the langgraph to add new messages 
    
#define a graph builder
graph_builder=StateGraph(State)     
#first of all,we will be build a simple graph with one node: chatbot
def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}
#add the assistant messages from the LLM of this function to the graph builder as a node

graph_builder.add_node("chatbot", chatbot)

#each graph have a Start and an end,so we going to link the chatbot node to the START using an edge.
graph_builder.add_edge(START, "chatbot")
#same for the END
graph_builder.add_edge("chatbot", END)
#compile the graph
graph=graph_builder.compile()

# Show workflow
png_data = graph.get_graph().draw_mermaid_png()

with open("graph1.png", "wb") as f:
    f.write(png_data)

print("Graph saved to graph.png")


user_input= input("Enter a message: ")
#invoking the graph:passing the state that we want the graph to start with
state= graph.invoke({"messages": [{"role":"user",  # Message sender
                                   "content":user_input}]})


#print the list of last messages from the LLM's responses
#[-2]:HumanMessage
#[-1]:AIMessage
print (state["messages"][-1].content)