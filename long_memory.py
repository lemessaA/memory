from langchain_core.runnables import RunnableConfig
from langchain.chat_models import init_chat_model
# MessagesState: a predefined state schema that stores chat messages
# START: special marker indicating where the graph execution begins
from langgraph.graph import StateGraph, MessagesState, START
# Import async Postgres-based checkpointer
# This saves conversation state so threads can be resumed later
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
# Import async Postgres-based key-value store
# This is used to store and retrieve "memories"
from langgraph.store.postgres.aio import AsyncPostgresStore  
# Import the base store interface
# Used for typing and dependency injection
from langgraph.store.base import BaseStore
# Initialize a chat model instance
# "claude-haiku-4-5-20251001" is the specific Claude model version
# init_chat_model returns a runnable async model wrapper
model = init_chat_model(model="claude-haiku-4-5-20251001")
# PostgreSQL connection string
# Includes username, password, host, port, database, and SSL mode
DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres?sslmode=disable"
# Open async context managers for:
# 1. The memory store (long-term memory)
# 2. The checkpointer (conversation state persistence)
# Both are automatically closed when exiting the block
async with (
    AsyncPostgresStore.from_conn_string(DB_URI) as store,  
    AsyncPostgresSaver.from_conn_string(DB_URI) as checkpointer,
):

    # OPTIONAL: create tables if they don’t exist
    # These are commented out, meaning the tables already exist
    # await store.setup()
    # await checkpointer.setup()


    # Define an async node function for the graph
    # This function:
    # - Receives the current message state
    # - Receives runtime config
    # - Receives the shared store dependency
    async def call_model(
        state: MessagesState,          # Holds the conversation messages
        config: RunnableConfig,        # Runtime configuration (thread_id, user_id)
        *,
        store: BaseStore,              # Injected memory store
    ):

        # Extract the user_id from the configurable section of config
        # This allows memory to be scoped per user
        user_id = config["configurable"]["user_id"]

        # Create a namespace for storing memories
        # ("memories", user_id) ensures isolation per user
        namespace = ("memories", user_id)

        # Search the memory store asynchronously
        # Query is the content of the last user message
        memories = await store.asearch(
            namespace,
            query=str(state["messages"][-1].content)
        )  

        # Extract stored memory text from search results
        # d.value["data"] is where the actual memory text is stored
        info = "\n".join([d.value["data"] for d in memories])

        # Build a system prompt including retrieved user memories
        # This injects long-term memory into the model context
        system_msg = f"You are a helpful assistant talking to the user. User info: {info}"


        # Get the last message sent by the user
        last_message = state["messages"][-1]

        # If the user explicitly says "remember"
        # we store new information into the memory store
        if "remember" in last_message.content.lower():

            # Example memory being saved
            # In real systems, this should be extracted dynamically
            memory = "User name is Bob"

            # Store the memory with a unique key
            # uuid.uuid4() ensures no collisions
            await store.aput(
                namespace,
                str(uuid.uuid4()),
                {"data": memory}
            )  


        # Invoke the chat model asynchronously
        # The message list is:
        # - A system message (with memory context)
        # - Followed by the existing conversation messages
        response = await model.ainvoke(
            [{"role": "system", "content": system_msg}] + state["messages"]
        )

        # Return the updated messages state
        # LangGraph merges this back into the graph state
        return {"messages": response}


    # Create a StateGraph using MessagesState
    # This defines how conversation state flows through nodes
    builder = StateGraph(MessagesState)


    # Add the call_model function as a node in the graph
    builder.add_node(call_model)


    # Connect the START node to call_model
    # This means execution begins by calling call_model
    builder.add_edge(START, "call_model")


    # Compile the graph
    # - checkpointer enables conversation persistence
    # - store enables memory injection into nodes
    graph = builder.compile(
        checkpointer=checkpointer,
        store=store,  
    )


    # Configuration for the first conversation
    # thread_id = conversation/session identifier
    # user_id = memory scope identifier
    config = {
        "configurable": {
            "thread_id": "1",  
            "user_id": "1",  
        }
    }


    # Stream execution of the graph asynchronously
    # Input message asks the model to remember the user's name
    async for chunk in graph.astream(
        {"messages": [{"role": "user", "content": "Hi! Remember: my name is Bob"}]},
        config,  
        stream_mode="values",
    ):
        # Pretty-print the model’s response chunk by chunk
        chunk["messages"][-1].pretty_print()


    # New configuration with a different thread_id
    # Same user_id, so memories should still be available
    config = {
        "configurable": {
            "thread_id": "2",  
            "user_id": "1",
        }
    }


    # Second conversation
    # User asks a question relying on stored memory
    async for chunk in graph.astream(
        {"messages": [{"role": "user", "content": "what is my name?"}]},
        config,  
        stream_mode="values",
    ):
        # The model should recall "Bob" from Postgres memory
        chunk["messages"][-1].pretty_print()
