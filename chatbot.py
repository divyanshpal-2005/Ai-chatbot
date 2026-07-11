import os
import streamlit as st
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq


load_dotenv()


groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY not found in .env file")
    st.stop()


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an intelligent AI assistant.

Answer politely.

If you don't know something, say you don't know.

Give detailed explanations whenever required.
"""
        ),
        ("human", "{question}")
    ]
)

llm = ChatGroq(
    api_key=groq_api_key,
    model="llama-3.3-70b-versatile",
    temperature=0.7
)


parser = StrOutputParser()
chain = prompt | llm | parser


def ask(question):
    return chain.invoke({"question": question})


st.set_page_config(
    page_title="AI Chatbot",
    layout="wide"
)

st.title("AI Chatbot")
st.write("Powered by LangChain + Groq")

# Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Previous Messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
question = st.chat_input("Ask Anything...")

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = ask(question)
                st.markdown(response)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response
                    }
                )

            except Exception as e:
                st.error(f"Error: {e}")