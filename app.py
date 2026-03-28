import os
from typing import Any, Sequence

import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.chains import ConversationalRetrievalChain
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings
from langchain.memory import ConversationBufferMemory
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS

from htmlTemplates import bot_template, css, user_template

def get_pdf_text(pdf_docs: Sequence[Any]) -> str:
    """Extract text from uploaded PDF documents.

    Args:
        pdf_docs: Uploaded PDF file objects.

    Returns:
        Combined text extracted from every PDF page.

    Raises:
        ValueError: If no PDFs are provided or no text can be extracted.
    """
    if not pdf_docs:
        raise ValueError("Upload at least one PDF before processing.")

    extracted_parts: list[str] = []
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text() or ""
            if page_text:
                extracted_parts.append(page_text)

    combined_text = "\n".join(extracted_parts).strip()
    if not combined_text:
        raise ValueError("No extractable text was found in the uploaded PDFs.")
    return combined_text


def get_text_chunks(text: str) -> list[str]:
    """Split extracted text into overlapping chunks for retrieval."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    normalized_text = text.strip()
    if not normalized_text:
        raise ValueError("Text cannot be empty.")

    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(normalized_text)
    if not chunks:
        raise ValueError("Failed to build text chunks from uploaded PDFs.")
    return chunks


def _ensure_openai_api_key() -> None:
    """Validate that the OpenAI API key is configured."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your .env file before processing."
        )


def get_vectorstore(text_chunks: Sequence[str]) -> FAISS:
    """Create a vector store from text chunks."""
    if not text_chunks:
        raise ValueError("Text chunks are required to build a vector store.")
    _ensure_openai_api_key()

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore


def get_conversation_chain(vectorstore: FAISS) -> ConversationalRetrievalChain:
    """Create a conversational retrieval chain backed by the vector store."""
    if vectorstore is None:
        raise ValueError("Vector store cannot be None.")

    llm = ChatOpenAI()

    memory = ConversationBufferMemory(
        memory_key='chat_history', return_messages=True)
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory
    )
    return conversation_chain


def handle_userinput(user_question: str) -> None:
    """Handle one user question and render chat history."""
    question = user_question.strip()
    if not question:
        st.warning("Enter a non-empty question.")
        return

    conversation = st.session_state.get("conversation")
    if conversation is None:
        st.warning("Upload and process PDFs before asking questions.")
        return

    try:
        response = conversation({'question': question})
    except Exception as error:
        st.error(f"Unable to process your question: {error}")
        return

    chat_history = response.get('chat_history')
    if chat_history is None:
        st.error("Conversation chain did not return chat history.")
        return

    st.session_state.chat_history = chat_history

    for i, message in enumerate(chat_history):
        message_content = str(getattr(message, "content", ""))
        if i % 2 == 0:
            st.write(user_template.replace(
                "{{MSG}}", message_content), unsafe_allow_html=True)
        else:
            st.write(bot_template.replace(
                "{{MSG}}", message_content), unsafe_allow_html=True)


def main():
    load_dotenv()
    st.set_page_config(page_title="Chat with multiple PDFs",
                       page_icon=":books:")
    st.write(css, unsafe_allow_html=True)

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None

    st.header("Chat with multiple PDFs :books:")
    user_question = st.text_input("Ask a question about your documents:")
    if user_question:
        handle_userinput(user_question)

    with st.sidebar:
        st.subheader("Your documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on 'Process'", accept_multiple_files=True)
        process_clicked = st.button("Process", disabled=not pdf_docs)
        if process_clicked:
            with st.spinner("Processing"):
                try:
                    # get pdf text
                    raw_text = get_pdf_text(pdf_docs)

                    # get the text chunks
                    text_chunks = get_text_chunks(raw_text)

                    # create vector store
                    vectorstore = get_vectorstore(text_chunks)

                    # create conversation chain
                    st.session_state.conversation = get_conversation_chain(
                        vectorstore)
                    st.success("Documents processed. You can now ask questions.")
                except (TypeError, ValueError) as error:
                    st.warning(str(error))
                except RuntimeError as error:
                    st.error(str(error))
                except Exception as error:
                    st.error(f"Unexpected processing error: {error}")


if __name__ == '__main__':
    main()
