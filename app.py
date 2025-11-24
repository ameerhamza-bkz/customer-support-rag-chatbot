import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.embeddings import HuggingFaceEmbeddings

st.set_page_config(page_title="Support Bot", page_icon="Robot")

# -------------------------------
# 1. Load vector store & build chain (cached)
# -------------------------------
@st.cache_resource
def load_rag_chain():
    # Load FAISS index
    vectordb = FAISS.load_local(
        "fiass_index",
        HuggingFaceEmbeddings(model_name="thenlper/gte-small"),
        allow_dangerous_deserialization=True
    )

    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 8}
    )

    # LLM
    llm = Ollama(model="gemma3:1b", temperature=0.1)

    # Custom system prompt
    SYSTEM_TEMPLATE = """
You are a **Customer Support Chatbot**. Use only the information in CONTEXT to answer.
If the answer is not in CONTEXT, respond with “I don't know based on the retrieved documents.”

Rules:
1) Use ONLY the provided <context> to answer.
2) If the answer is not in the context, say: "I don't know based on the retrieved documents."
3) Be concise and accurate. Prefer quoting key phrases from the context.

CONTEXT:
{context}

USER:
{question}
"""

    prompt = PromptTemplate(
        template=SYSTEM_TEMPLATE,
        input_variables=["context", "question", "chat_history"]
    )

    # Explicit memory
    # memory = ConversationBufferMemory(
    #     memory_key="chat_history",
    #     return_messages=False,        # keep as plain text (faster + works well with Ollama)
    #     output_key="answer"
    # )

    # Conversational Retrieval Chain with memory
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        # memory=memory,                              # This is the key addition
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=True,
        verbose=False
    )

    return chain

# Load chain once
chain = load_rag_chain()

# -------------------------------
# 2. Streamlit UI
# -------------------------------

st.title("Customer Support Chatbot")
st.caption("RAG powered by Gemma3:1b + FAISS + Ollama")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []      # list of (question, answer) tuples for LangChain

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for src in message["sources"]:
                    st.caption(src)

# User input
if prompt := st.chat_input("How can I help you today?"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = chain.invoke({
                "question": prompt,
                "chat_history": st.session_state.chat_history   # ← manual history
                })

            answer = result["answer"]
            sources = []
            if result.get("source_documents"):
                for doc in result["source_documents"]:
                    src = doc.metadata.get("source", "unknown document")
                    sources.append(f"Source: {src}")

            st.markdown(answer)

            if sources:
                with st.expander(f"Sources ({len(sources)})"):
                    for s in set(sources):  # dedupe
                        st.caption(s)

    # Save assistant response + sources
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources if sources else None
    })

# Clear chat button
if st.button("Clear Chat"):
    st.session_state.messages = []
    st.session_state.chat_history = []
    st.success("Chat cleared!")
    st.rerun()