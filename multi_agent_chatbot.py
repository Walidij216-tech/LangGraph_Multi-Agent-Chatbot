# Build a conditional LangGraph workflow with two specialized AI agents:
# a logical agent and an emotional/therapeutic agent.
#
# An LLM-based classifier determines the type of the user's request,
# while the router uses this classification to route the request
# to the appropriate agent.
#
# Workflow:
# START → Classifier → Router → {Therapist | Logical} → END


from dotenv import load_dotenv
from typing import Annotated, Literal #will be used in LangGraph
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
#from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langchain_ollama import ChatOllama
from IPython.display import Image, display


load_dotenv

llm=ChatOllama(
    model="mistral:latest",
    base_url="http://localhost:11434",
    temperature=0
    
)

#class considered as a message/classifier type: structured output parser
class MessageClassifier(BaseModel):#pydantic type using field function
    message_type: Literal["emotional", "logical"] = Field(
        ..., #employed to insert the description:means the field is required
        description="Classify if the message requires an emotional(therapist) or logical response."
    )

#setting up the state:memory/structure of our graph
class State (TypedDict):#the type/the inheritance of our class
    messages: Annotated[list,add_messages] #the messages will be with list type using the add_messages function: provided by the langgraph to add new messages 
    #add the message type:emotional or logical
    message_type: str | None
    #add the next type for the router 
    #next: str | None
    

#message classification fucntion
def classify_messages(state: State):
    last_message=state["messages"][-1]
    classifier_llm= llm.with_structured_output(MessageClassifier)     #contains the same pydantic output of MessageClassifier class#Convert the LLM into a classifier
    #invoke the LLM classifier
    result=classifier_llm.invoke([
        {
        "role": "system", #message coming from the system:defines the LLM task
        "content": """Classify the user message as either:
        -'emotional': if it asks for emotional support,therapy,deals with feelings, or personal problems
        -'logical': if it asks for facts,information,logical analysis, or practical solutions
        """
        },

        {"role": "user",
         "content": last_message.content}
    ])

    return {"message_type": result.message_type}#output type of MessageClassifier



#define the router

def router(state: State):
    message_type=state.get("message_type","logical"#by default
                           )

    if message_type=="emotional":
        return {"next": "therapist"}
    return {"next": "logical"}


  
#define therapist messages function
def therapist_agent(state: State):
    last_message=state["messages"][-1]

    messages=[
            {
            "role": "system", #message coming from the system
            "content": """You are a compassionate therapist.Focus on the emotional aspects of the user's message.
                          Show empathy, validate their feelings, and help them process their emotions.
                          Ask throughtful questions to help them explore their feelings more deeply.
                          Avoid giving logical solutions unless explicitly asked.
            """
            },
            {"role":"user",
                         "content": last_message.content}
        ]

    reply= llm.invoke(messages)
    
    
    return {"messages": [{"role": "assistant",
                          "content": reply.content}]}


    

#define logical messages fucntion

def logical_agent(state: State):

    last_message=state["messages"][-1]

    messages=[
            {
            "role": "system", #message coming from the system
            "content": """You are a purely logical assistant.Focus on the facts and inforamtions.
                          Provide clear, consice answers based on logic and evidence.
                          Do not address emotions or provide emotional support.
                          Be direct and strainghtforward in your responses."""

            },

            {"role":"user",
             "content": last_message.content}
        ]

    reply= llm.invoke(messages)
    
    
    return {"messages": [{"role": "assistant",
                          "content": reply.content}]}


#define a graph builder
graph_builder=StateGraph(State) 
#each graph have a Start and an end,so we going to link the classifier,router,the ai_agents nodes to the START and END edges.

graph_builder.add_node("classifier", classify_messages)
graph_builder.add_node("router", router)
graph_builder.add_node("therapist", therapist_agent)
graph_builder.add_node("logical", logical_agent)
graph_builder.add_edge(START, "classifier")
graph_builder.add_edge("classifier", "router")
graph_builder.add_conditional_edges(
    "router",
    lambda state: state.get("next"),
    {"therapist": "therapist", "logical":"logical"}
    )
graph_builder.add_edge("therapist", END)

graph_builder.add_edge("logical", END)




#compile the graph
graph=graph_builder.compile()

# Show workflow
png_data = graph.get_graph().draw_mermaid_png()

with open("graph.png", "wb") as f:
    f.write(png_data)

print("Graph saved to graph.png")

def run_chatbot():
    #initial state
    state= {"messages": [], "message_type": None}

    while True:
        user_input=input("Message: ")
        if user_input=="exit":
            print("Bye")
            break

        state["messages"]= state.get("messages", [])+[
            {"role":"user", "content": user_input}
        ]

        state=graph.invoke(state)


        if state.get("messages") and len(state["messages"]) > 0:
            last_message=state["messages"][-1]
            print(f"Assistant: {last_message.content}")


if __name__=="__main__":
    run_chatbot()