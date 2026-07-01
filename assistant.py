from dotenv import load_dotenv
import os
import streamlit as st

from pydantic import BaseModel, Field

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import HumanMessage


# ---------------- Load Environment ----------------

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")


# ---------------- LLM Setup ----------------

llm = init_chat_model(
    model="openai/gpt-oss-120b",
    model_provider="groq",
    api_key=groq_api_key
)


# ---------------- Memory File ----------------

MEMORY_FILE = "memory.md"


def read_memory():

    if not os.path.exists(MEMORY_FILE):

        initial_memory = """# Personal Assistant Memory

            ## TODO

            ## Notes
        """

        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            f.write(initial_memory)

        return initial_memory

    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        return f.read()


def write_memory(content):

    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        f.write(content)


# ---------------- Pydantic Schema ----------------

class AssistantResponse(BaseModel):

    response: str = Field(description="<response to user>")

    updated_memory: str = Field(description="complete markdown memory")


# ---------------- Output Parser ----------------

parser = PydanticOutputParser(
    pydantic_object=AssistantResponse
)


# ---------------- Prompt ----------------

promptContent =      """
You are an intelligent Personal Assistant.

You maintain a markdown memory file.

Your job:

1. Read the current memory.
2. Answer the user's request.
3. Update the memory if needed.
4. Keep memory concise and organized.
5. Do NOT remove important information unless the user asks.
6. your main job is to maintain a todo list if provided.
7.Have the sumarized converstaion memeory in notes

Rules:
- Do not return markdown code blocks.
- Do not return explanations.
- Return output as per format_instructions.
- updated_memory must contain the FULL markdown content.
"""

prompt = ChatPromptTemplate.from_messages(
    [
        ( "system", promptContent),
        ("system","formatInstructions:{format_instructions}"),
        ("placeholder","{messages}")
    ]
).partial(
    format_instructions=parser.get_format_instructions()
)


# ---------------- Chain ----------------

chain = prompt | llm | parser


# ---------------- Chat Function ----------------

def get_response(user_input):

    memory = read_memory()
    HumanContent = f"""
        Memory:
        {memory}
        userInput:
        {user_input}
"""

    messages = [
        HumanMessage(content=HumanContent)
    ]
    result = chain.invoke({"messages":messages})

    if result.updated_memory:

        write_memory(result.updated_memory)

    return result.response


# ---------------- Streamlit UI ----------------

st.set_page_config(

    page_title="Personal Assistant",

    page_icon="🤖"

)

st.title("🤖 Personal Assistant")


# Chat history

if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Chat Input

user_input = st.chat_input("Ask anything...")


if user_input:

    # Store user message

    st.session_state.messages.append(

        {

            "role": "user",

            "content": user_input

        }

    )

    with st.chat_message("user"):

        st.markdown(user_input)


    # Generate assistant response

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                response = get_response(user_input)

                st.markdown(response)

                st.session_state.messages.append(

                    {

                        "role": "assistant",

                        "content": response

                    }

                )

            except Exception as e:

                st.error(f"Error: {e}")


# ---------------- Memory Viewer ----------------

with st.expander("View Memory"):

    st.markdown(read_memory())

