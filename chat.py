#streamlit run

import streamlit as st

#loading the enviromnent variables

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader

load_dotenv()

os.environ["Hugging_face_token"]=os.getenv("HF_TOKEN")
groq_api_key=os.getenv("Groq_API_Key")

# creating the llm or model

from langchain_groq import  ChatGroq

model= ChatGroq(model="llama-3.1-8b-instant", api_key=groq_api_key)

#load the document

import bs4

from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader(
    web_paths=(
        "https://www.iii.org/publications/insurance-handbook/insurance-basics/overview",
    ),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_=("field-item even",)
        )
    ),
)

document=loader.load()

#split the document

from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

splits=splitter.split_documents(document)

# vector database and huggingface emebeddings

from langchain_chroma import  Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings=HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")


db=Chroma.from_documents(documents=splits,embedding=embeddings)


# and to act as a retreiver

retreiver=db.as_retriever()

#creating the Chatprompttemplate

from langchain_core.prompts import ChatPromptTemplate
from  langchain_core.messages import AIMessage,SystemMessage,HumanMessage
system_prompt=(
    "You are an AI assistant for question-answering tasks. "
"Use the following retrieved context to answer the question. "
"If the answer is not contained in the context, say you don't know. "
"Keep the answer concise.\n\n"
"{context}"
)
prompt=ChatPromptTemplate(
    [
        ("system",system_prompt),
        ("human","{input}")
  ]
)

# creating the stuff documents chain
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

question_answer = create_stuff_documents_chain(
    model,
    prompt
)

# create retrieval chain
rag_chain = create_retrieval_chain(
    retreiver,
    question_answer
)

response = rag_chain.invoke(
    {"input": "what is McCarran-Ferguson Act"}
)

#adding the chat history

from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.prompts import MessagesPlaceholder

contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)

qa_history=ChatPromptTemplate.from_messages([
    ("system",contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human","{input}")
]
)

qa_history_chain=create_history_aware_retriever(model,retreiver,qa_history)

#creating the chatprompt template that we use with chat history

qa_anwer=ChatPromptTemplate.from_messages([
    ("system",system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human","{input}")
    ]
)

qa_stuff=create_stuff_documents_chain(model,qa_anwer)

qa_chain=create_retrieval_chain(qa_history_chain,qa_stuff)

#creating the chat history manually

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory

store={}

def get_session_history(session_id:str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id]=ChatMessageHistory()
    return store[session_id]

coversational_rag_chain=RunnableWithMessageHistory(
    qa_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)

response=coversational_rag_chain.invoke(
    {"input":"What are the types of insurance"},
    config={"configurable":{"session_id":"abc"}}

)

response2=coversational_rag_chain.invoke(
    {"input":"could you explain more about it"},
    config={"configurable":{"session_id":"abc"}}
)

print(response2["answer"])