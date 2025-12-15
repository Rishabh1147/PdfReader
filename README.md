# PdfReader 📚

An intelligent PDF reader application that can process multiple PDF documents and answer queries using **LangChain** and **Hugging Face** open-source models.

## Overview

PdfReader is a conversational AI tool that allows you to:
- Upload and process multiple PDF documents simultaneously
- Ask natural language questions about the content
- Get accurate, context-aware responses powered by state-of-the-art language models

## Features

- **Multi-PDF Support**: Load and analyze multiple PDF files at once
- **Intelligent Q&A**: Ask questions and receive answers based on your documents
- **Open-Source Models**: Leverages Hugging Face's open-source model APIs
- **LangChain Integration**: Built with LangChain for robust document processing and retrieval
- **Vector Search**: Efficient semantic search across all uploaded documents

## Tech Stack

- **Python** - Core programming language
- **LangChain** - Framework for building LLM applications
- **Hugging Face** - Open-source model APIs for embeddings and text generation
- **FAISS / ChromaDB** - Vector store for document embeddings
- **PyPDF2 / pdfplumber** - PDF text extraction

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/PdfReader.git
cd PdfReader
```

2. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Add your Hugging Face API token to .env
```

## Configuration

Create a `.env` file with the following variables:

```env
HUGGINGFACEHUB_API_TOKEN=your_huggingface_api_token
```

## Usage

1. Start the application:
```bash
python app.py
```

2. Upload your PDF documents
3. Ask questions about the content
4. Receive AI-generated responses based on your documents

## Project Structure

```
PdfReader/
├── app.py              # Main application entry point
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variables template
├── .gitignore          # Git ignore rules
├── README.md           # Project documentation
└── venv/               # Virtual environment (not tracked)
```

## How It Works

1. **Document Loading**: PDFs are loaded and text is extracted
2. **Text Splitting**: Documents are split into smaller chunks for processing
3. **Embedding Generation**: Text chunks are converted to vector embeddings using Hugging Face models
4. **Vector Storage**: Embeddings are stored in a vector database for efficient retrieval
5. **Query Processing**: User questions are embedded and matched against document vectors
6. **Response Generation**: Relevant context is passed to the LLM to generate accurate answers

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

Built with ❤️ using LangChain and Hugging Face

