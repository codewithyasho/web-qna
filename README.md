# Web Document Q&A Application

A Streamlit-based web application that allows users to ask questions about any web page using AI-powered document retrieval and Google's Gemini AI model.


## How It Works

1. **Document Loading**: Fetches content from the provided URL using WebBaseLoader
2. **Text Chunking**: Splits the document into manageable chunks (1000 chars with 200 char overlap)
3. **Embeddings**: Creates vector embeddings using HuggingFace embeddings
4. **Vector Store**: Stores embeddings in FAISS for efficient retrieval
5. **Question Answering**: Uses RAG (Retrieval Augmented Generation) to answer questions based on retrieved context

## Prerequisites

- Python 3.8 or higher
- Google API Key for Gemini AI

## Installation

1. Clone or download this project

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root and add your Google API key:
```
GOOGLE_API_KEY=your_google_api_key_here
```

## Usage

1. Run the Streamlit application:
```bash
streamlit run app.py
```

2. Open your browser (usually opens automatically at `http://localhost:8501`)

3. Enter a URL of the webpage you want to analyze

4. Wait for the document to load and process

5. Ask questions about the content in the text input field

6. Click "Submit" to get AI-generated answers

7. Use the "🔄 Load New URL" button to analyze a different webpage

## Configuration

### Chunk Settings
You can modify the text splitting parameters in `app.py`:
- `chunk_size`: Size of each text chunk (default: 1000)
- `chunk_overlap`: Overlap between chunks (default: 200)

### Retrieval Settings
Modify the number of chunks retrieved:
- `k`: Number of chunks to retrieve (default: 3)

### Model Settings
Change the AI model in `app.py`:
```python
ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

## Project Structure

```
project9/
│
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── .env               # Environment variables (create this)
└── README.md          # This file
```

## Technologies Used

- **Streamlit**: Web application framework
- **LangChain**: Framework for LLM applications
- **FAISS**: Vector similarity search
- **HuggingFace**: Embedding models
- **Google Gemini AI**: Large language model for Q&A
- **BeautifulSoup**: Web scraping
- **Python-dotenv**: Environment variable management

## Error Handling

The application includes comprehensive error handling for:
- Invalid URLs
- Network connectivity issues
- Empty or inaccessible web pages
- API rate limits and errors
- Empty queries

## Limitations

- Only works with publicly accessible web pages
- Some websites may block web scraping
- Large documents may take time to process
- API rate limits apply based on your Google API plan

## Tips for Best Results

- Use URLs with substantial text content
- Ensure the webpage is publicly accessible
- Ask specific questions related to the content
- Wait for the document to fully load before asking questions

## Troubleshooting

### "Invalid URL" Error
- Make sure the URL starts with `http://` or `https://`
- Verify the URL is correct and accessible

### "No content found" Error
- The webpage might be empty or blocked
- Try a different URL

### API Errors
- Check your Google API key in the `.env` file
- Verify your API quota hasn't been exceeded
- Check your internet connection

## License

This project is open source and available for educational purposes.

## Author

Created as part of a LangChain learning project.
