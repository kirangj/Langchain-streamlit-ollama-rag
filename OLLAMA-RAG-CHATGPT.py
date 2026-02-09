import streamlit as st
import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Basic page setup - keeping it simple
st.set_page_config(page_title="Local PDF Chat", layout="wide")
st.title("Local PDF Chat")

# Sidebar for the essentials
with st.sidebar:
    st.header("Settings")
    
    # Let's pick a model. defaulting to tinyllama since it's fast
    model_name = st.selectbox(
        "Choose Model", 
        ["tinyllama", "nomic-embed-text:latest", "llama3.2:1b","gemma3:1b"], 
        index=0
    )
    
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")

# This function handles the heavy lifting of processing the PDF
def build_vector_store(pdf_file):
    # Create a temp file so we can read the path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(pdf_file.getvalue())
        tmp_path = tmp_file.name

    try:
        # Load the document
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        # Split it into chunks. TinyLlama likes smaller bites.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, 
            chunk_overlap=100
        )
        splits = splitter.split_documents(docs)

        # Create the embeddings. Nomic is great for this.
        embeddings = OllamaEmbeddings(model="nomic-embed-text")

        # Build the searchable database
        vectorstore = FAISS.from_documents(splits, embeddings)
        return vectorstore.as_retriever()
    
    except Exception as e:
        st.error(f"Something went wrong processing the file: {e}")
        return None
        
    finally:
        # Clean up the temp file so we don't clutter the drive
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# This sets up the actual conversation chain
def get_rag_chain(model_name):
    # Spin up the local model
    llm = ChatOllama(
        model=model_name,
        temperature=0.9 # Keep it focused, less creative
    )

    # Simple instructions for the model
    template = """
    You are a helpful assistant. Answer the question based only on the context below.
    If you don't know the answer based on the context, just say I dont know so.

    Context:
    {context}

    Question: 
    {question}

    Answer:
    """
    
    prompt = ChatPromptTemplate.from_template(template)

    # Link it all together
    chain = (
        prompt
        | llm
        | StrOutputParser()
    )
    
    return chain

# --- Main Application Logic ---

if uploaded_file:
    # Initialize chat history if it's empty
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Process the PDF only if it's a new file
    if "retriever" not in st.session_state or st.session_state.get("last_uploaded") != uploaded_file.name:
        with st.spinner("Reading the document..."):
            retriever = build_vector_store(uploaded_file)
            
            if retriever:
                st.session_state.retriever = retriever
                st.session_state.last_uploaded = uploaded_file.name
                st.session_state.messages = [] # clear history for new file
                st.success("Ready to chat!")

    # Show previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Handle the user input
    if prompt := st.chat_input("Ask something about the PDF..."):
        # Show user message immediately
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate the answer
        if "retriever" in st.session_state:
            with st.chat_message("assistant"):
                placeholder = st.empty()
                full_response = ""
                
                # Retrieve relevant parts of the doc
                retriever = st.session_state.retriever
                docs = retriever.invoke(prompt)
                context_text = "\n\n".join([d.page_content for d in docs])
                
                # Get the chain ready
                chain = get_rag_chain(model_name)
                
                # Stream the response so it feels faster
                try:
                    stream = chain.stream({
                        "context": context_text, 
                        "question": prompt
                    })
                    
                    for chunk in stream:
                        full_response += chunk
                        placeholder.markdown(full_response + "▌")
                    
                    placeholder.markdown(full_response)
                    
                    # Save to history
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                    
                except Exception as e:
                    st.error(f"Error generating response: {e}")

else:
    st.info("Please upload a PDF to get started.")
