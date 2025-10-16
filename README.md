# Multimodal RAG Chatbot with Gemini

A Streamlit-based chatbot that combines text and image processing capabilities to create a powerful multimodal Retrieval-Augmented Generation (RAG) system. The application uses Google's Gemini model for generation and supports both PDF and text documents.

## Features

- 📚 Document Processing: Supports PDF and TXT files
- 🖼️ Image Extraction: Automatically extracts and processes images from PDFs
- 💬 Interactive Chat Interface: Clean and user-friendly Streamlit UI
- 🤖 Advanced AI Models:
  - Gemini 2.5 Flash for text generation
  - CLIP for image embeddings
  - BLIP for image captioning
  - SentenceTransformer for text embeddings
- 🔄 RAG System: Combines retrieved context with AI generation for accurate responses
- 📊 Source Attribution: Shows the sources used for each response

## Prerequisites

- Python 3.8+
- PyTorch
- CUDA-compatible GPU (recommended for optimal performance)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Multi_model
```

2. Install the required packages:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
Create a `.env` file in the project root with:
```
GEMINI_API_KEY=your_gemini_api_key_here
```

## Usage

1. Start the application:
```bash
streamlit run app.py
```

2. Upload documents:
   - Use the sidebar to upload PDF or TXT files
   - Click "Add to DB" to process and store the documents

3. Chat with your documents:
   - Type your questions in the chat input
   - The system will retrieve relevant context and generate answers
   - View source references for each response

## Technical Details

### Components

- **Document Processing**: Uses PyMuPDF (fitz) for PDF processing
- **Vector Store**: ChromaDB for efficient similarity search
- **Embedding Models**:
  - Text: all-MiniLM-L6-v2 (SentenceTransformers)
  - Images: CLIP (OpenAI)
- **Image Captioning**: BLIP model
- **Text Generation**: Google's Gemini 2.5 Flash

### Architecture

1. **Document Ingestion**:
   - Text extraction and chunking
   - Image extraction and captioning
   - Embedding generation and storage

2. **Query Processing**:
   - Similarity search for relevant context
   - Context-aware prompt construction
   - Response generation with Gemini

## Limitations

- PDF processing may not work with all PDF formats
- Large documents may require significant processing time
- Image processing requires sufficient memory and GPU resources

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

[Add your chosen license here]