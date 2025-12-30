# 📚 PDF Chat - Ask Questions About Your PDFs

A Streamlit app that lets you upload PDF documents and ask questions about their content using semantic search.

## Features

- 📄 Upload multiple PDF files
- 🔍 Semantic search using sentence-transformers
- 💬 Chat interface with conversation history
- 🚀 Fast local embeddings (no API key required!)

## Local Setup

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd PdfReader
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the app**
```bash
streamlit run app.py
```

## 🚀 Deployment Options

### Option 1: Streamlit Community Cloud (Recommended - FREE)

1. **Push to GitHub**
```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/pdf-chat.git
git push -u origin main
```

2. **Deploy on Streamlit Cloud**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with GitHub
   - Click "New app"
   - Select your repository, branch (`main`), and file (`app.py`)
   - Click "Deploy!"

Your app will be live at `https://YOUR_APP_NAME.streamlit.app`

### Option 2: Hugging Face Spaces (FREE)

1. Go to [huggingface.co/spaces](https://huggingface.co/spaces)
2. Click "Create new Space"
3. Choose "Streamlit" as the SDK
4. Upload your files (`app.py`, `htmpTemplate.py`, `requirements.txt`)
5. Your app will be live!

### Option 3: Railway (FREE tier available)

1. Go to [railway.app](https://railway.app)
2. Connect your GitHub repo
3. Railway auto-detects Streamlit apps
4. Deploy!

## Tech Stack

- **Streamlit** - Web interface
- **LangChain** - Text processing
- **FAISS** - Vector similarity search
- **Sentence-Transformers** - Local embeddings
- **PyPDF2** - PDF text extraction

## How It Works

1. **Upload** - PDFs are uploaded and text is extracted
2. **Chunk** - Text is split into manageable chunks
3. **Embed** - Chunks are converted to vectors using sentence-transformers
4. **Search** - Your questions are matched to relevant chunks using FAISS
5. **Display** - Most relevant content is shown in chat format

## License

MIT License
