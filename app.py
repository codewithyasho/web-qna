import streamlit as st
from langchain_classic.document_loaders import WebBaseLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.vectorstores import FAISS
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import re
load_dotenv()


st.title("Web Document Q&A")

# Add a button to reset and load a new URL
if st.button("🔄 Load New URL"):
    if "vector_store" in st.session_state:
        del st.session_state.vector_store
    if "docs" in st.session_state:
        del st.session_state.docs
    if "chunked_docs" in st.session_state:
        del st.session_state.chunked_docs
    st.rerun()

# Show currently loaded URL if exists
if "current_url" in st.session_state:
    st.info(f"📄 Currently loaded: {st.session_state.current_url}")

url = st.text_input("Enter URL of the website: ")

# Validate URL format


def is_valid_url(url):
    url_pattern = re.compile(
        r'^https?://'  # http:// or https://
        # domain...
        r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|'
        r'localhost|'  # localhost...
        r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # ...or ip
        r'(?::\d+)?'  # optional port
        r'(?:/?|[/?]\S+)$', re.IGNORECASE)
    return url and re.match(url_pattern, url) is not None


# creating embedding and vector store
if url and "vector_store" not in st.session_state:
    if not is_valid_url(url):
        st.error("❌ Please enter a valid URL starting with http:// or https://")
    else:
        try:
            with st.spinner("Loading and processing document..."):
                loader = WebBaseLoader(url)
                st.session_state.docs = loader.load()

                if not st.session_state.docs:
                    st.error("❌ No content found at the provided URL.")
                else:
                    # Store the current URL
                    st.session_state.current_url = url

                    st.session_state.chunked_docs = RecursiveCharacterTextSplitter(
                        chunk_size=1000, chunk_overlap=200).split_documents(st.session_state.docs)

                    # Initialize embeddings in session state if not exists
                    if "embeddings" not in st.session_state:
                        st.session_state.embeddings = HuggingFaceEmbeddings()

                    st.session_state.vector_store = FAISS.from_documents(
                        st.session_state.chunked_docs, st.session_state.embeddings)

                    # Display document info
                    doc_text = " ".join(
                        [doc.page_content for doc in st.session_state.docs])
                    word_count = len(doc_text.split())

                    st.success(f"✅ Document loaded successfully!")
                    st.info(f"📊 Document stats: {len(st.session_state.docs)} page(s), "
                            f"{len(st.session_state.chunked_docs)} chunks, "
                            f"~{word_count:,} words")

        except Exception as e:
            st.error(f"❌ Error loading document: {str(e)}")
            st.info(
                "💡 Make sure the URL is accessible and contains readable content.")

# llm - Initialize in session state for efficiency
if "llm" not in st.session_state:
    st.session_state.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

llm = st.session_state.llm

# prompt template
prompt = ChatPromptTemplate.from_template(
    """
    Answer the following question based on the provided context only. 
    If you can't answer the question with the context, don't make up an answer.

    <context>
    {context}
    </context>

    Question: {input}
    """
)

document_chain = create_stuff_documents_chain(llm, prompt)

if "vector_store" in st.session_state:
    retriever = st.session_state.vector_store.as_retriever(search_kwargs={
                                                           "k": 3})

    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    query = st.text_input("Enter your question here: ")

    if st.button("Submit"):
        if query:
            try:
                with st.spinner("Generating answer..."):
                    response = retrieval_chain.invoke({"input": query})

                    st.write("### Answer:")
                    st.write(response['answer'])

            except Exception as e:
                st.error(f"❌ Error generating answer: {str(e)}")
                st.info(
                    "💡 This might be due to API limits or connectivity issues. Please try again.")
        else:
            st.warning("⚠️ Please enter a question.")
else:
    st.info("👆 Please enter a URL above to load the document first.")
