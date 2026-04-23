import os
from dotenv import load_dotenv
import anthropic
from langchain_core.documents import Document

load_dotenv()

client = anthropic.Anthropic(
    api_key = os.getenv("ANTHROPIC_API_KEY")
)

MODEL = "claude-haiku-4-5-20251001" # fast and cheap for development
MAX_TOKENS = 1024

def rewrite_query_for_retrieval(natural_query: str) -> str:
    """Rewrite a natural language question into a retrieval-optimized keyword query using LLM.
    
    Args:
        natural_query: User's original question.

    Returns:
        Keyword-style query better suited for embedding similarity search.
    """
    response = client.messages.create(
        model=MODEL,
        max_tokens=100,
        system="""You are a search query optimizer for financial documents.
        Convert the user's question into a short keyword search query
        that would retrieve relevant passages from a 10-K annual report.
        Return ONLY the search query, nothing else.""",
        messages=[{
            "role": "user",
            "content": f"Question: {natural_query}\nSearch query:"
        }]
    )
    return response.content[0].text.strip()

def format_context(chunks: list[Document]) -> str:
    """Convert retrieved chunks into a formatted context string for the prompt.
    
    Each chunk is labeled with its source company and page number so the LLM can reference them in its answer.

    Args:
        chunks: Retrieved Document objects from retriever.py.

    Returns:
        Formatted string with each chunk labeled and separated.
    """

    context_parts = []

    for i, chunk in enumerate(chunks, start=1):
        company = chunk.metadata.get("company", "Unknown")
        page = chunk.metadata.get("page", "?")
        
        context_parts.append(
            f"[Source {i} | {company} | Page {page}]\n{chunk.page_content}"
        )

    return "\n\n".join(context_parts)

SYSTEM_PROMPT = """You are a financial analyst assistant helping users
understand company annual reports (10-K filings).

You will be given relevant excerpts from one or more 10-K filings,
followed by a user question. Your job is to answer the question based
ONLY on the information in those excerpts.

Rules:
- Present your answer directly and confidently, as a financial analyst would
- Do NOT refer to "passages", "excerpts", "provided text", or "context" —
  just state the findings
- Always cite your sources using [Source N] notation so the user can
  verify the information
- If the information is not available, say "This information is not
  available in the filing" — do not say "the passages don't contain..."
- When comparing companies, structure your answer with clear sections
  per company
- Keep answers concise and precise
"""

def answer_question(
        query: str,
        chunks: list[Document],
) -> str:
    """Generate a grounded answer from retrieved chunks.
    
    Formats chunks as labeled context, builds a prompt, and calls the Anthropic API. 
    The LLM is instructed to cite sources and stay strictly within the provided context.

    Args:
        query: User's original question.
        chunks: Retrieved Documents from retriever.retrieve().

    Returns:
        Answer string with source citations.
    """
    context = format_context(chunks)

    user_message = f"""Here are the relevant passages from the 10-K filing:

    {context}

    Question: {query}

    Please answer based only on the passages above, citing sources."""

    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": user_message}
        ]
    )

    return response.content[0].text

def answer_comparison(
        query: str,
        results: dict[str, list[Document]],
) -> str:
    """Generate a comparative answer across multiple companies.
    
    Takes the dict output from retriever.retrieve_comparison() and builds a single prompt containing context from all companies,
    asking Claude to structure the answer as a side-by-side comparison.

    Args:
        query: User's original question.
        results: Dict mapping company name to retrieved Documents as returned by retriever.retrieve_comparison().

    Returns:
        Comparative answer string structured by company.
    """

    all_context_parts = []

    for company, chunks in results.items():
        company_context = format_context(chunks)
        all_context_parts.append(
            f"=== {company} ===\n{company_context}"
        )
    
    full_context = "\n\n".join(all_context_parts)

    user_message = f"""Here are relevant passages from multiple 10-K filings:

    {full_context}

    Question: {query}

    Please compare the companies on this question, with a clear section for each company. Cite sources using [Source N] notation."""

    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[
            {"role":"user", "content": user_message}
        ]
    )

    return response.content[0].text