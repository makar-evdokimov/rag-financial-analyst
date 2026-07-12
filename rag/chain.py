import os
import subprocess
import tempfile
from langchain_core.documents import Document

# Backend selection: explicit CLAUDE_BACKEND env var, or auto-detect from API key presence.
# "api" uses the Anthropic SDK; "cli" uses the claude -p subprocess.
_BACKEND = os.environ.get(
    "CLAUDE_BACKEND",
    "api" if os.environ.get("ANTHROPIC_API_KEY") else "cli",
)

_client = None
if _BACKEND == "api":
    import anthropic
    _client = anthropic.Anthropic()

# `claude -p` inherits the working directory and loads that project's CLAUDE.md into context.
# Run from the repo root, the model answering a user's question about a 10-K would also be
# holding this project's engineering notes — including its Known Issues, which assert that
# table figures are unretrievable. That is both a leak of internal docs into user-facing answers
# and a nudge toward "not available". Spawn from an empty dir so no CLAUDE.md is in scope.
_CLI_CWD = tempfile.mkdtemp(prefix="claude-chain-")


def _call_claude(user_message: str, system: str | None = None, model: str = "claude-haiku-4-5-20251001") -> str:
    """Call Claude via SDK or subprocess depending on CLAUDE_BACKEND.

    Both backends receive the system prompt as a system prompt — the API as the `system`
    parameter, the CLI via --system-prompt. Concatenating it into the user turn on one backend
    only would make the two condition the model differently on identical input.

    Args:
        user_message: The user turn content.
        system: Optional system prompt.
        model: Claude model ID.

    Returns:
        Model response text.
    """
    if _BACKEND == "api":
        kwargs: dict = {
            "model": model,
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": user_message}],
        }
        if system:
            kwargs["system"] = system
        response = _client.messages.create(**kwargs)
        return response.content[0].text.strip()
    else:
        cmd = ["claude", "--model", model]
        if system:
            cmd += ["--system-prompt", system]
        cmd.append("-p")
        result = subprocess.run(
            cmd,
            input=user_message,
            capture_output=True,
            encoding="utf-8",
            check=True,
            cwd=_CLI_CWD,  # keep the repo's CLAUDE.md out of user-facing answers
        )
        return result.stdout.strip()


def format_context(chunks: list[Document]) -> str:
    """Convert retrieved chunks into a formatted context string for the prompt.

    Each chunk is labeled with its source company and page number so the LLM
    can reference them in its answer.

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


def rewrite_query_for_retrieval(natural_query: str) -> str:
    """Rewrite a natural language question into a retrieval-optimized keyword query.

    NOTE: tested and confirmed to worsen retrieval for specific financial queries —
    do not use in the main pipeline. Kept for experimental use only.

    Args:
        natural_query: User's original question.

    Returns:
        Keyword-style query better suited for embedding similarity search.
    """
    prompt = (
        "You are a search query optimizer for financial documents.\n"
        "Convert the user's question into a short keyword search query\n"
        "that would retrieve relevant passages from a 10-K annual report.\n"
        "Return ONLY the search query, nothing else.\n\n"
        f"Question: {natural_query}\nSearch query:"
    )
    return _call_claude(prompt)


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

    Formats chunks as labeled context, builds a prompt, and calls Claude.
    Backend (API or CLI) is selected via the CLAUDE_BACKEND env var.

    Args:
        query: User's original question.
        chunks: Retrieved Documents from retriever.retrieve().

    Returns:
        Answer string with source citations.
    """
    context = format_context(chunks)
    user_message = (
        f"Here are the relevant passages from the 10-K filing:\n\n{context}\n\n"
        f"Question: {query}\n\nPlease answer based only on the passages above, citing sources."
    )
    return _call_claude(user_message, system=SYSTEM_PROMPT)


def answer_comparison(
        query: str,
        results: dict[str, list[Document]],
) -> str:
    """Generate a comparative answer across multiple companies.

    Takes the dict output from retriever.retrieve_comparison() and builds a single
    prompt containing context from all companies, asking Claude to structure the
    answer as a side-by-side comparison.

    Args:
        query: User's original question.
        results: Dict mapping company name to retrieved Documents as returned by
                 retriever.retrieve_comparison().

    Returns:
        Comparative answer string structured by company.
    """
    all_context_parts = []
    for company, chunks in results.items():
        company_context = format_context(chunks)
        all_context_parts.append(f"=== {company} ===\n{company_context}")
    full_context = "\n\n".join(all_context_parts)

    user_message = (
        f"Here are relevant passages from multiple 10-K filings:\n\n{full_context}\n\n"
        f"Question: {query}\n\n"
        "Please compare the companies on this question, with a clear section for each company. "
        "Cite sources using [Source N] notation."
    )
    return _call_claude(user_message, system=SYSTEM_PROMPT)
