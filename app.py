import streamlit as st  # pyright: ignore[reportMissingImports]
from dotenv import load_dotenv  # pyright: ignore[reportMissingImports]
from PyPDF2 import PdfReader  # pyright: ignore[reportMissingImports]
from langchain_text_splitters import CharacterTextSplitter  # pyright: ignore[reportMissingImports]
from langchain_huggingface import HuggingFaceEmbeddings  # pyright: ignore[reportMissingImports]
from langchain_community.vectorstores import FAISS  # pyright: ignore[reportMissingImports]
from langchain_classic.memory import ConversationBufferMemory  # pyright: ignore[reportMissingImports]
from langchain_classic.chains import ConversationalRetrievalChain  # pyright: ignore[reportMissingImports]
from langchain_huggingface import HuggingFaceEndpoint  # pyright: ignore[reportMissingImports]
from htmpTemplate import css, bot_template, user_template



def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks

def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore

def get_conversation_chain(vectorstore):
    llm = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.2",
        temperature=0.5,
        max_new_tokens=512
    )
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory
    )
    return conversation_chain

def main():
    load_dotenv()
    st.set_page_config(page_title="PDF Reader", page_icon=":book:")
    st.write(css, unsafe_allow_html=True)
    # Initialize session state
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "processed" not in st.session_state:
        st.session_state.processed = False

    st.header("Chat with multiple PDFs :books:")
    
    # Query input
    user_question = st.text_input("Ask me anything about the PDFs")
    
    if user_question and st.session_state.vectorstore:
        # Search for relevant documents
        docs = st.session_state.vectorstore.similarity_search(user_question, k=3)
        st.subheader("Relevant Content:")
        for i, doc in enumerate(docs, 1):
            with st.expander(f"Result {i}"):
                st.write(doc.page_content)
    elif user_question and not st.session_state.vectorstore:
        st.warning("Please upload and process PDFs first!")

    with st.sidebar:
        st.subheader("Your documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on 'Process'", accept_multiple_files=True)
        
        if st.button("Process"):
            if not pdf_docs:
                st.error("Please upload at least one PDF file!")
            else:
                with st.spinner("Processing..."):
                    # Get pdf text
                    raw_text = get_pdf_text(pdf_docs)
                    st.info(f"Extracted {len(raw_text)} characters from {len(pdf_docs)} PDF(s)")

                    # Get text chunks
                    text_chunks = get_text_chunks(raw_text)
                    st.info(f"Created {len(text_chunks)} text chunks")

                    # Create vector store
                    st.session_state.vectorstore = get_vectorstore(text_chunks)
                    st.session_state.processed = True

                    # create conversation chain
                    st.session_state.conversation = get_conversation_chain(st.session_state.vectorstore)
                    
                st.success("Processing complete! You can now ask questions.")
        
        # Show status
        if st.session_state.processed:
            st.markdown("---")
            st.markdown("**Status:** Ready to answer questions")



if __name__ == '__main__':
    main()