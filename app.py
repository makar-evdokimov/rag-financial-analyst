import re
import streamlit as st
import os
from rag.ingest import load_embedding_model, ingest_pdf, load_index
from rag.retriever import retrieve, retrieve_comparison, format_retrieved_chunks
from rag.chain import answer_question, answer_comparison

_SAFE_NAME_RE = re.compile(r'^[\w\s\-\.]+$')

st.set_page_config(
    page_title="RAG Financial Analyst",
    page_icon="📊",
    layout="wide"
)

if "ingested_companies" not in st.session_state:
    st.session_state.ingested_companies = []

if "model" not in st.session_state:
    with st.spinner("Loading embedding model..."):
        st.session_state.model = load_embedding_model()

with st.sidebar:
    st.title("📊 RAG Financial Analyst")
    st.markdown("---")

    st.subheader("Upload 10-K filing")

    company_name = st.text_input(
        "Company name",
        placeholder="e.g. Apple"
    )

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if st.button("Ingest PDF", disabled=not (company_name and uploaded_file)):
        if not _SAFE_NAME_RE.match(company_name):
            st.error("Company name may only contain letters, numbers, spaces, hyphens, and periods.")
        else:
            safe_filename = os.path.basename(uploaded_file.name)
            pdf_path = os.path.join("data", "reports", safe_filename)
            os.makedirs("data/reports", exist_ok=True)

            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            with st.spinner(f"Ingesting {company_name}... this should take about 30 seconds"):
                ingest_pdf(pdf_path, company_name, st.session_state.model)

            if company_name not in st.session_state.ingested_companies:
                st.session_state.ingested_companies.append(company_name)

            st.success(f"{company_name} ingested successfully")

    # show which companies are ready
    if st.session_state.ingested_companies:
        st.markdown("---")
        st.subheader("Available companies")
        for company in st.session_state.ingested_companies:
            st.markdown(f"✓ {company}")

st.markdown("---")
st.subheader("Query mode")

mode = st.radio(
    "Select mode",
    ["Single company", "Compare companies"],
    horizontal=True
)

if mode == "Single company":
    selected_company = st.selectbox(
        "Select company",
        options=st.session_state.ingested_companies
        if st.session_state.ingested_companies
        else ["No companies ingested yet"]
    )

elif mode == "Compare companies":
    if len(st.session_state.ingested_companies) < 2:
        st.warning("Ingest at least 2 companies to compare")
    else:
        col1, col2 = st.columns(2)
        with col1:
            company_a = st.selectbox(
                "Company A",
                options=st.session_state.ingested_companies
            )
        with col2:
            company_b = st.selectbox(
                "Company B",
                options=st.session_state.ingested_companies
            )

st.title("Financial Document Q&A")

query = st.text_area(
    "Ask a question about the 10-K report",
    placeholder="e.g. What were the net sales in 2025?",
    height=80
)

if st.button("Ask", type="primary", disabled=not query):

    if mode == "Single company":
        if not st.session_state.ingested_companies:
            st.error("Please ingest a company first")
        else:
            with st.spinner("Retrieving relevant passages..."):
                chunks = retrieve(
                    query=query,
                    company_name=selected_company,
                    model=st.session_state.model
                )

            with st.spinner("Generating answer..."):
                answer = answer_question(query, chunks)

            # display answer
            st.markdown("---")
            st.markdown("### Answer")
            st.markdown(answer)
            st.markdown("### Sources")
            for i, chunk in enumerate(chunks, start=1):
                with st.expander(
                    f"Source {i} | "
                    f"{chunk.metadata.get('page')}"
                ):
                    st.write(chunk.page_content)

    elif mode == "Compare companies":
        if len(st.session_state.ingested_companies) < 2:
            st.error("Please ingest at least 2 companies first")
        else:
            with st.spinner("Retrieving from both companies..."):
                results = retrieve_comparison(
                    query=query,
                    company_names=[company_a, company_b],
                    model=st.session_state.model
                )

            with st.spinner("Generating comparative answer..."):
                answer = answer_comparison(query, results)

            # display answer 
            st.markdown("### Comparative Answer")
            st.markdown(answer)

            # display sources side by side
            st.markdown("---")
            st.markdown("### Sources")
            col1, col2 = st.columns(2)

            with col1:
                st.markdown(f"**{company_a}**")
                for i, chunk in enumerate(results[company_a], start=1):
                    with st.expander(f"Source {i} | {chunk.metadata.get('page')}"):
                        st.write(chunk.page_content)

            with col2:
                st.markdown(f"**{company_b}**")
                for i, chunk in enumerate(results[company_b], start=1):
                    with st.expander(f"Source {i} | {chunk.metadata.get('page')}"):
                        st.write(chunk.page_content)

if not st.session_state.ingested_companies:
    st.info(
        "👈 Start by uploading a 10-K PDF in the sidebar. "
        "You can find annual reports on company investor relations pages. "
    )