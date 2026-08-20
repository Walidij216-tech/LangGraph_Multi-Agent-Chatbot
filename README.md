# LangGraph Multi-Agent Chatbot

A simple **LangGraph-based multi-agent chatbot** built with **Python, LangChain, Ollama, Mistral, Pydantic, and LangGraph**.

This project demonstrates the evolution from a basic chatbot graph to a **conditional multi-agent architecture** where a classifier analyzes the user's request and routes it to a specialized agent.

## 1. Project Overview

The project contains two progressively more advanced implementations.

### Version 1 — Simple Chatbot

The first implementation contains a single chatbot node:

```text
START
  │
  ▼
┌──────────┐
│ Chatbot  │
│  Node    │
└────┬─────┘
     │
     ▼
    END
```

The user message is passed directly to the Mistral LLM, which generates the response.

### Version 2 — Multi-Agent Chatbot

The second implementation introduces:

- An **LLM-based classifier**
- A **conditional router**
- An **emotional/therapist agent**
- A **logical agent**
- A shared **LangGraph state**
- Conditional edges between nodes

Architecture:

```text
                         START
                           │
                           ▼
                  ┌────────────────┐
                  │   Classifier   │
                  │      LLM       │
                  └───────┬────────┘
                          │
                  emotional / logical
                          │
                          ▼
                  ┌────────────────┐
                  │     Router     │
                  └───────┬────────┘
                          │
                 ┌────────┴────────┐
                 ▼                 ▼
        ┌────────────────┐ ┌────────────────┐
        │    Therapist   │ │    Logical     │
        │      Agent     │ │      Agent     │
        └────────┬───────┘ └────────┬───────┘
                 │                  │
                 └────────┬─────────┘
                          ▼
                         END
```

## 2. Objectives

The main objectives are to understand and demonstrate:

- How to build a graph using **LangGraph**
- How to define and manage graph **state**
- How to create **LLM nodes**
- How to use **Pydantic structured output**
- How to classify user messages using an LLM
- How to implement **conditional routing**
- How to create specialized LLM agents
- How `START` and `END` work in LangGraph
- How to compile and execute a LangGraph workflow
- How `system`, `user`, and `assistant` roles are used with chat models

## 3. Technologies

| Technology | Purpose |
|---|---|
| Python | Application development |
| LangGraph | Graph-based workflow orchestration |
| LangChain | LLM integration |
| Ollama | Local LLM runtime |
| Mistral | Large Language Model |
| Pydantic | Structured output validation |
| `TypedDict` | Graph state definition |
| `python-dotenv` | Environment configuration |
| IPython | Graph visualization |

## 4. Prerequisites

Make sure you have:

- Python 3.12
- Ollama installed
- Mistral downloaded locally
- A virtual environment recommended

Check Python:

```bash
python --version
```

Check Ollama:

```bash
ollama --version
```

## 5. Install Ollama

Download and install Ollama from:

https://ollama.com/

Then download the Mistral model:

```bash
ollama pull mistral
```

Verify that the model is available:

```bash
ollama list
```

Start Ollama if necessary:

```bash
ollama serve
```

The default Ollama endpoint is:

```text
http://localhost:11434
```

## 6. Installation

Create a virtual environment:

```bash
uv venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
uv add python-dotenv langgraph "langchain [anthropic]" ipykernel langchain-ollama
```

## 7. Project Structure

A possible project structure is:

```text
langgraph-multi-agent-chatbot/
│
├── simple_chatbot.py
├── multi_agent_chatbot.py
├── README.md
└── .env
```

### `simple_chatbot.py`

Contains the first version with a single chatbot node.

### `multi_agent_chatbot.py`

Contains the classifier, router, therapist agent, and logical agent.

### `README.md`

Project documentation.

### `.env`

Optional environment configuration.

> Since Ollama is running locally, the current implementation does not require an API key.

## 8. Version 1 — Simple Chatbot

The first version demonstrates the basic LangGraph architecture.

### 8.1 Define the State

```python
class State(TypedDict):
    messages: Annotated[list, add_messages]
```

The state contains the conversation messages.

Conceptually:

```text
State
 │
 └── messages
       ├── User message
       └── Assistant message
```

### 8.2 Define the Chatbot Node

```python
def chatbot(state: State):
    return {
        "messages": [
            llm.invoke(state["messages"])
        ]
    }
```

The chatbot node:

1. Receives the current state.
2. Extracts the message history.
3. Sends the messages to Mistral.
4. Receives the LLM response.
5. Adds the response to the graph state.

### 8.3 Build the Graph

```python
graph_builder = StateGraph(State)
```

The chatbot function is registered as a node:

```python
graph_builder.add_node("chatbot", chatbot)
```

The workflow becomes:

```text
START → chatbot → END
```

The edges are defined using:

```python
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)
```

### 8.4 Compile the Graph

```python
graph = graph_builder.compile()
```

Compilation transforms the graph definition into an executable workflow.

### 8.5 Invoke the Graph

The initial state is:

```python
{
    "messages": [
        {
            "role": "user",
            "content": user_input
        }
    ]
}
```

The graph is executed with:

```python
state = graph.invoke(...)
```

The final assistant response can then be accessed with:

```python
state["messages"][-1].content
```

## 9. Version 2 — Multi-Agent Chatbot

The second implementation extends the simple chatbot into a conditional multi-agent workflow.

The main components are:

```text
User
 │
 ▼
Classifier
 │
 ▼
Router
 │
 ├── Emotional → Therapist Agent
 │
 └── Logical → Logical Agent
```

## 10. Graph State

The multi-agent implementation defines:

```python
class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_type: str | None
```

The state contains two pieces of information.

### `messages`

Contains the conversation messages.

### `message_type`

Contains the classification result:

```text
emotional
```

or:

```text
logical
```

The state acts as the **shared memory/data structure of the graph**.

## 11. Structured Classification

The classifier uses a Pydantic model:

```python
class MessageClassifier(BaseModel):
    message_type: Literal["emotional", "logical"] = Field(
        ...,
        description="Classify if the message requires an emotional(therapist) or logical response."
    )
```

This defines the expected output of the classifier.

The model is restricted to two possible values:

```text
emotional
logical
```

This prevents the classifier from returning arbitrary text when its output is used for routing.

## 12. LLM Structured Output

The normal LLM is converted into a structured-output classifier:

```python
classifier_llm = llm.with_structured_output(MessageClassifier)
```

Instead of returning free-form text, the classifier is expected to produce an object matching the Pydantic schema.

Conceptually:

```text
User message
     │
     ▼
   Mistral
     │
     ▼
MessageClassifier
     │
     ▼
message_type
```

## 13. Classification Node

The classification function is:

```python
def classify_messages(state: State):
```

Its responsibility is to determine the type of user request.

It retrieves the latest message:

```python
last_message = state["messages"][-1]
```

Then it sends two messages to the classifier:

```python
[
    {
        "role": "system",
        "content": "Classify the user message..."
    },
    {
        "role": "user",
        "content": last_message.content
    }
]
```

The classifier returns:

```python
{
    "message_type": result.message_type
}
```

## 14. Understanding `system`, `user`, and `assistant`

The application uses the standard chat message roles.

### System

The `system` role defines the behavior or instructions given to the model.

Example:

```text
SYSTEM:
Classify the user message as emotional or logical.
```

It defines the task.

### User

The `user` role contains the actual user request.

Example:

```text
USER:
I feel very stressed about my future.
```

### Assistant

The `assistant` role represents the message generated by the AI.

Example:

```text
ASSISTANT:
It sounds like you are experiencing...
```

In this application:

```text
SYSTEM → Defines the agent's behavior
USER → Provides the user's input
ASSISTANT → Stores the generated response
```

## 15. Router

The router is responsible for conditional execution.

```python
def router(state: State):
    message_type = state.get("message_type", "logical")

    if message_type == "emotional":
        return {"next": "therapist"}

    return {"next": "logical"}
```

The router does not generate an answer.

It only determines:

> Which specialized agent should execute next?

The routing logic is:

```text
message_type
     │
     ├── emotional → therapist
     │
     └── logical   → logical
```

## 16. Therapist Agent

The therapist agent is a specialized LLM node:

```python
def therapist_agent(state: State):
```

It uses a specific system prompt focused on:

- Empathy
- Emotional support
- Validation
- Exploring feelings

The actual user message is provided using the `user` role.

The LLM generates the response:

```python
reply = llm.invoke(messages)
```

The response is returned as an assistant message:

```python
{
    "role": "assistant",
    "content": reply.content
}
```

## 17. Logical Agent

The logical agent follows the same architecture:

```python
def logical_agent(state: State):
```

However, it has a different system prompt.

Its instructions focus on:

- Facts
- Information
- Logic
- Evidence
- Direct answers
- Practical solutions

Therefore, the same Mistral model can behave differently depending on its system instructions.

Conceptually:

```text
                    Mistral
                       │
             ┌─────────┴─────────┐
             │                   │
       Therapist Prompt     Logical Prompt
             │                   │
             ▼                   ▼
      Emotional Agent      Logical Agent
```

## 18. Building the Multi-Agent Graph

The graph is initialized with:

```python
graph_builder = StateGraph(State)
```

Four nodes are registered:

```python
graph_builder.add_node("classifier", classify_messages)
graph_builder.add_node("router", router)
graph_builder.add_node("therapist", therapist_agent)
graph_builder.add_node("logical", logical_agent)
```

The graph therefore contains:

```text
classifier
router
therapist
logical
```

## 19. Graph Edges

The first edge:

```python
graph_builder.add_edge(START, "classifier")
```

means:

```text
START → classifier
```

The second:

```python
graph_builder.add_edge("classifier", "router")
```

means:

```text
classifier → router
```

The final agent edges are:

```python
graph_builder.add_edge("therapist", END)
graph_builder.add_edge("logical", END)
```

## 20. Conditional Edges

The most important graph mechanism is:

```python
graph_builder.add_conditional_edges(
    "router",
    lambda state: state.get("next"),
    {
        "therapist": "therapist",
        "logical": "logical"
    }
)
```

The router produces:

```python
{"next": "therapist"}
```

or:

```python
{"next": "logical"}
```

LangGraph uses this value to select the next node.

Therefore:

```text
                    Router
                      │
             ┌────────┴────────┐
             │                 │
        next=therapist     next=logical
             │                 │
             ▼                 ▼
         Therapist          Logical
```

## 21. Graph Visualization

The implementation can visualize the workflow using:

```python
display(
    Image(
        graph.get_graph().draw_mermaid_png()
    )
)
```

The generated workflow is approximately:

```text
START
  │
  ▼
classifier
  │
  ▼
router
  │
  ├──────────────┐
  ▼              ▼
therapist      logical
  │              │
  └──────┬───────┘
         ▼
        END
```

## 22. Execution Loop

The chatbot is executed through:

```python
def run_chatbot():
```

The initial state is:

```python
state = {
    "messages": [],
    "message_type": None
}
```

The application continuously waits for user input:

```python
user_input = input("Message: ")
```

If the user enters:

```text
exit
```

the application stops.

Otherwise, the message is added to the state:

```python
state["messages"] = state.get("messages", []) + [
    {
        "role": "user",
        "content": user_input
    }
]
```

The graph is then executed:

```python
state = graph.invoke(state)
```

Finally, the latest assistant response is displayed.

## 23. Example — Emotional Message

User:

```text
I feel very stressed about my future and I don't know what to do.
```

Classification:

```text
Classifier
    │
    ▼
emotional
```

Routing:

```text
Router
   │
   ▼
Therapist Agent
```

Complete flow:

```text
USER
 │
 ▼
CLASSIFIER
 │
 ├── message_type = emotional
 │
 ▼
ROUTER
 │
 ▼
THERAPIST AGENT
 │
 ▼
ASSISTANT
```

## 24. Example — Logical Message

User:

```text
What is the difference between RAG and fine-tuning?
```

Classification:

```text
Classifier
    │
    ▼
logical
```

Routing:

```text
Router
   │
   ▼
Logical Agent
```

Complete flow:

```text
USER
 │
 ▼
CLASSIFIER
 │
 ├── message_type = logical
 │
 ▼
ROUTER
 │
 ▼
LOGICAL AGENT
 │
 ▼
ASSISTANT
```

## 25. Simple Chatbot vs Multi-Agent Chatbot

| Feature | Simple Chatbot | Multi-Agent Chatbot |
|---|---|---|
| Graph nodes | 1 | 4 |
| Classifier | No | Yes |
| Router | No | Yes |
| Specialized agents | No | Yes |
| Conditional edges | No | Yes |
| Structured output | No | Yes |
| Shared state | Yes | Yes |
| LLM | Mistral | Mistral |
| LangGraph | Yes | Yes |

The second application can therefore be viewed as an extension of the first:

```text
Simple Chatbot

START → Chatbot → END
```

becomes:

```text
Multi-Agent Chatbot

START
  ↓
Classifier
  ↓
Router
  ├──→ Therapist
  │
  └──→ Logical
          ↓
         END
```

## 26. Key LangGraph Concepts Demonstrated

### State

Shared information between nodes.

```python
class State(TypedDict):
```

### Node

A function executed as part of the workflow.

```python
add_node(...)
```

### Edge

Defines the execution path.

```python
add_edge(...)
```

### Conditional Edge

Selects the next node dynamically.

```python
add_conditional_edges(...)
```

### START

Entry point of the graph.

### END

Termination point of the graph.

### `invoke()`

Executes the graph with an initial state.

### Reducer

`add_messages` manages message updates in the state.

## 27. Architecture Summary

The complete application follows this architecture:

```text
                       USER INPUT
                           │
                           ▼
                    ┌──────────────┐
                    │    STATE     │
                    │   messages   │
                    └──────┬───────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │  CLASSIFICATION    │
                 │       NODE         │
                 │                    │
                 │      Mistral       │
                 └─────────┬──────────┘
                           │
                  Structured Output
                           │
                  emotional / logical
                           │
                           ▼
                 ┌────────────────────┐
                 │      ROUTER        │
                 └─────────┬──────────┘
                           │
                    Conditional Edge
                           │
                  ┌────────┴────────┐
                  ▼                 ▼
          ┌──────────────┐  ┌──────────────┐
          │  THERAPIST   │  │   LOGICAL    │
          │     AGENT    │  │    AGENT     │
          └──────┬───────┘  └──────┬───────┘
                 │                 │
                 └────────┬────────┘
                          ▼
                         END
```

## 28. Learning Progression

The project is intentionally structured as a progression:

```text
Step 1
Basic LLM
   │
   ▼
Step 2
LangGraph State
   │
   ▼
Step 3
Single Chatbot Node
   │
   ▼
Step 4
Multiple Nodes
   │
   ▼
Step 5
Structured Output
   │
   ▼
Step 6
Classification
   │
   ▼
Step 7
Conditional Routing
   │
   ▼
Step 8
Specialized Agents
   │
   ▼
Multi-Agent Workflow
```

## 29. Important Technical Note

The current implementation uses the same Mistral model for:

1. Classification
2. Therapist responses
3. Logical responses

The specialization comes from the **prompt and workflow**, not from different models.

Therefore, the architecture is better described as:

> **A LangGraph conditional multi-agent workflow using a shared LLM with specialized agent prompts.**

## 30. Future Improvements

Possible extensions include:

- Add more specialized agents
- Add a web-search agent
- Add a database/tool agent
- Add a coding agent
- Add a supervisor agent
- Add memory persistence
- Add conversation checkpoints
- Add Human-in-the-Loop
- Add LangSmith tracing
- Add FastAPI backend
- Add a React frontend
- Add streaming responses
- Add error handling and validation
- Add unit tests
- Add Docker deployment

Example:

```text
                         Supervisor
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
         Researcher      Coder Agent    Database Agent
              │              │              │
              └──────────────┼──────────────┘
                             ▼
                          Response
```

## 31. Conclusion

This project demonstrates the fundamental transition from a **simple LLM chatbot** to a **stateful, conditional multi-agent system using LangGraph**.

The first implementation introduces:

```text
State → Node → Edge → Graph → Invoke
```

The second implementation adds:

```text
Structured Output
       +
Classification
       +
Conditional Routing
       +
Specialized Agents
```

The resulting workflow allows the application to dynamically decide which agent should handle a user's request.

The key idea is:

> **LangGraph provides the orchestration layer, the State provides shared information, the classifier determines intent, the router controls execution flow, and specialized LLM nodes generate the final response.**
