import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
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


def clean_content(text):
    """Clean up content by removing figure references, URLs, and other noise"""
    import re
    
    # Remove URLs and partial URL fragments
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'docs\.google\.com\S*', '', text)
    text = re.sub(r'[a-zA-Z0-9_-]{20,}/edit\.?', '', text)  # Remove long ID strings
    
    # Remove figure/table references and their descriptions
    text = re.sub(r'(Fig\.|Figure|Table|Diagram|Chart)\s*\.?\s*\d+\.?[^.]*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'(The\s+)?(below|above|following)\s+(figure|diagram|table|image|chart)[^.]*\.?', '', text, flags=re.IGNORECASE)
    
    # Remove table headers and caption-like text
    text = re.sub(r'TABLE\s+[IVX\d]+\s+[A-Z\s]+', '', text)
    text = re.sub(r'(SHOWS?|REPRESENTS?|DISPLAYS?)\s+[A-Z\s]+', '', text, flags=re.IGNORECASE)
    
    # Remove year/number data lists (like publication year tables)
    text = re.sub(r'\d{4}\s+\d+\s*', '', text)
    text = re.sub(r'Year\s+No\.?\s*(of)?\s*Articles?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'OF PUBLICATION[^.]*', '', text, flags=re.IGNORECASE)
    
    # Remove standalone short phrases that look like headers
    text = re.sub(r'Overall Process of This Project', '', text, flags=re.IGNORECASE)
    text = re.sub(r'Data Flow Diagram', '', text, flags=re.IGNORECASE)
    
    # Clean up multiple spaces and newlines
    text = re.sub(r'\s+', ' ', text)
    
    # Split into sentences and filter
    sentences = re.split(r'(?<=[.!?])\s+', text)
    cleaned_sentences = []
    
    for sentence in sentences:
        sentence = sentence.strip()
        # Skip if too short, looks like a caption, or is mostly numbers
        if len(sentence) < 40:
            continue
        if re.match(r'^(Fig|Table|The\s+(above|below))', sentence, re.IGNORECASE):
            continue
        # Skip sentences that are mostly numbers or single words
        words = sentence.split()
        if len(words) < 5:
            continue
        cleaned_sentences.append(sentence)
    
    return ' '.join(cleaned_sentences).strip()


def get_response(question, vectorstore):
    """Get response for a question from the vectorstore"""
    import re
    docs = vectorstore.similarity_search(question, k=5)
    
    if not docs:
        return "I couldn't find relevant information in the PDFs."
    
    # Try each result until we find one with good content
    best_content = ""
    
    for doc in docs:
        content = clean_content(doc.page_content.strip())
        
        # Check if this content is meaningful (has enough real text)
        if len(content) > len(best_content) and len(content) > 100:
            best_content = content
    
    if not best_content or len(best_content) < 100:
        # Fallback: just return the first chunk with minimal cleaning
        best_content = docs[0].page_content.strip()
        best_content = re.sub(r'https?://\S+', '', best_content)
        best_content = re.sub(r'\s+', ' ', best_content)
    
    content = best_content
    
    # Truncate if too long, ending at a sentence
    if len(content) > 1200:
        truncated = content[:1200]
        # Find last complete sentence
        for punct in ['. ', '! ', '? ']:
            last_idx = truncated.rfind(punct)
            if last_idx > 400:
                content = truncated[:last_idx + 1]
                break
        else:
            content = truncated + "..."
    
    return content if content else "I couldn't find a clear answer in the PDFs."


def main():
    st.set_page_config(page_title="PDF Chat", page_icon="📚")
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
            st.warning("Please upload and process PDFs first!")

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
                        st.info(f"Extracted {len(raw_text)} characters from {len(pdf_docs)} PDF(s)")

                        # Get text chunks
                        text_chunks = get_text_chunks(raw_text)
                        st.info(f"Created {len(text_chunks)} text chunks")

                        # Create vector store
                        st.session_state.vectorstore = get_vectorstore(text_chunks)
                        st.session_state.processed = True
                        # Clear chat history for new documents
                        st.session_state.chat_history = []
                        
                        st.success("Processing complete! You can now ask questions.")
        
        # Show status and controls
        if st.session_state.processed:
            st.markdown("---")
            st.markdown("**Status:** Ready to answer questions")
            
            # Clear chat button
            if st.button("🗑️ Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()


if __name__ == '__main__':
    main()
