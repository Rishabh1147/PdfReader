import streamlit as st  # pyright: ignore[reportMissingImports]
from dotenv import load_dotenv  # pyright: ignore[reportMissingImports]
from PyPDF2 import PdfReader  # pyright: ignore[reportMissingImports]
from langchain_text_splitters import CharacterTextSplitter  # pyright: ignore[reportMissingImports]
from langchain_huggingface import HuggingFaceEmbeddings  # pyright: ignore[reportMissingImports]
from langchain_community.vectorstores import FAISS  # pyright: ignore[reportMissingImports]
from htmpTemplate import css, bot_template, user_template


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        try:
            # Reset file pointer to beginning
            pdf.seek(0)
            pdf_reader = PdfReader(pdf)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
        except Exception as e:
            st.error(f"Error reading {pdf.name}: {str(e)}")
            continue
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


def get_response(question, vectorstore):
    """Get response for a question from the vectorstore"""
    docs = vectorstore.similarity_search(question, k=3)
    if docs:
        best_match = docs[0].page_content.strip()
        lines = [line.strip() for line in best_match.split('\n') if line.strip()]
        content = ' '.join(lines)
        
        if len(content) > 1500:
            truncated = content[:1500]
            for punct in ['. ', '! ', '? ']:
                last_idx = truncated.rfind(punct)
                if last_idx > 500:
                    content = truncated[:last_idx + 1]
                    break
            else:
                content = truncated + "..."
        return content
    return "I couldn't find relevant information in the PDFs."


def main():
    load_dotenv()
    st.set_page_config(page_title="PDF Reader", page_icon=":book:")
    st.write(css, unsafe_allow_html=True)
    
    # Initialize session state
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "processed" not in st.session_state:
        st.session_state.processed = False
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.header("Chat with multiple PDFs :books:")
    
    # Display chat history
    for chat in st.session_state.chat_history:
        st.write(user_template.replace("{{MSG}}", chat["question"]), unsafe_allow_html=True)
        st.write(bot_template.replace("{{MSG}}", chat["answer"]), unsafe_allow_html=True)
    
    # Chat input at the bottom
    user_question = st.chat_input("Ask me anything about the PDFs")
    
    if user_question:
        if st.session_state.vectorstore:
            # Get response
            answer = get_response(user_question, st.session_state.vectorstore)
            # Escape HTML for display
            escaped_answer = answer.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            
            # Add to chat history
            st.session_state.chat_history.append({
                "question": user_question,
                "answer": escaped_answer
            })
            
            # Rerun to show updated chat
            st.rerun()
        else:
            st.warning("⚠️ Please upload and process PDFs first!")

    with st.sidebar:
        st.subheader("Your documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on 'Process'", 
            accept_multiple_files=True,
            type=['pdf']
        )
        
        if st.button("Process"):
            if not pdf_docs:
                st.error("Please upload at least one PDF file!")
            else:
                with st.spinner("Processing..."):
                    # Get pdf text
                    raw_text = get_pdf_text(pdf_docs)
                    
                    if not raw_text.strip():
                        st.error("Could not extract text from the PDFs. They might be scanned images.")
                    else:
                        st.info(f"📝 Extracted {len(raw_text)} characters from {len(pdf_docs)} PDF(s)")

                        # Get text chunks
                        text_chunks = get_text_chunks(raw_text)
                        st.info(f"📚 Created {len(text_chunks)} text chunks")

                        # Create vector store
                        st.session_state.vectorstore = get_vectorstore(text_chunks)
                        st.session_state.processed = True
                        # Clear chat history for new documents
                        st.session_state.chat_history = []
                        
                        st.success("✅ Processing complete! You can now ask questions.")
        
        # Show status and controls
        if st.session_state.processed:
            st.markdown("---")
            st.markdown("**Status:** ✅ Ready to answer questions")
            
            # Clear chat button
            if st.button("🗑️ Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()


if __name__ == '__main__':
    main()
