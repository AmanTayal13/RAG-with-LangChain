from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st
from pathlib import Path

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

def processing(path):

    loader = PyPDFDirectoryLoader(path=path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
    splitted_data = splitter.split_documents(documents=docs)

    embeddings = HuggingFaceEmbeddings(model_name = "BAAI/bge-m3")
    vector_db = InMemoryVectorStore.from_documents(documents=splitted_data, embedding=embeddings)

    llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite")

    @tool
    def retrieve_context(query:str):
        """
            Retrieve relevant information from the uploaded documents. Returns document content along with source filename and page number.
        """
        
        similar = vector_db.similarity_search(query=query, k=3)
        
        context = ""
        
        for i, data in enumerate(similar, start=1):
            filename = Path(data.metadata["source"]).name
            page = data.metadata["page"] + 1
            
            context += f"""
            [SOURCE {i}]
            Document: {filename}
            Page: {page}
            
            Content:
            {data.page_content}
            
            """
        return context

    system_prompt = """You are a helpful assistant that answers user query from the given knowledge base. If answer is not given in the knowledge base then answer 'Given Data is not sufficient to answer your query'. Always use the 'retrieve_context' tool. Provide the document name and page number after each result"""

    memory = InMemorySaver()

    agent = create_agent(
        model=llm,
        tools=[retrieve_context],
        system_prompt=system_prompt,
        checkpointer=memory
    )
    
    st.session_state.agent = agent
    st.session_state.document_uploaded = True



if st.session_state.document_uploaded is False:
    uploaded = st.file_uploader(label="Upload a PDF File", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        with st.spinner("Processing..."):
            path = "./documents/"
            for file in uploaded:
                with open(path + file.name, "wb") as f:
                    f.write(file.getvalue())
            processing(path=path)
            st.rerun()

if st.session_state.document_uploaded and st.session_state.agent:
    for message in st.session_state.messages:
        role = message.get("role")
        content = message.get("content")
        st.chat_message(role).markdown(content)
    
    query = st.chat_input("Ask a query...")
    if query:
        st.session_state.messages.append({"role":"user", "content":query})
        
        st.chat_message("user").markdown(query)
        response = st.session_state.agent.invoke(
            {"messages":[{"role":"user", "content":query}]},
            {"configurable": {"thread_id":1}}
        )
        
        result = response["messages"][-1].content[0]["text"]
        st.chat_message("ai").markdown(result)
        st.session_state.messages.append({"role":"ai", "content":result})