import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

# ==============================
# ENV + MODEL
# ==============================

groq_api_key = os.getenv("Groq_API_Key")

from langchain_groq import ChatGroq

@st.cache_resource
def load_model():
    return ChatGroq(model="llama-3.1-8b-instant", api_key=groq_api_key)

model = load_model()

# ==============================
# VECTOR DB (CACHED)
# ==============================

@st.cache_resource
def load_vectorstore():
    import bs4
    from langchain_community.document_loaders import WebBaseLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    loader = WebBaseLoader(
        web_paths=("https://www.iii.org/publications/insurance-handbook/insurance-basics/overview",),
        bs_kwargs=dict(parse_only=bs4.SoupStrainer(class_=("field-item even",)))
    )

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")

    db = Chroma.from_documents(splits, embeddings)

    return db

db = load_vectorstore()
retriever = db.as_retriever()

# ==============================
# PROMPTS + CHAINS
# ==============================

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever

system_prompt = (
    "You are an AI assistant for question-answering tasks. "
    "Use the retrieved context to answer. If not found, say you don't know.\n\n{context}"
)

# Answer prompt
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# History-aware retriever prompt
contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the question using chat history."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

history_aware_retriever = create_history_aware_retriever(
    model,
    retriever,
    contextualize_prompt
)

qa_chain = create_stuff_documents_chain(model, qa_prompt)

rag_chain = create_retrieval_chain(
    history_aware_retriever,
    qa_chain
)

# ==============================
# MEMORY (IMPORTANT)
# ==============================

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory

if "store" not in st.session_state:
    st.session_state.store = {}

def get_session_history(session_id: str):
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()
    return st.session_state.store[session_id]

conversational_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)

# ==============================
# UI
# ==============================

st.title("🧠 Aryan's AI (Insurance AI)")

user_input = st.text_input("Ask a question:")

if user_input:
    response = conversational_chain.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": "user1"}}
    )

    st.write("🤖", response["answer"])

# ==============================
# SHOW CHAT HISTORY
# ==============================

# if "user1" in st.session_state.store:
#     history = st.session_state.store["user1"].messages
#     st.subheader("Chat History")
#
#     for msg in history:
#         st.write(msg.content)