import re
from pathlib import Path

SAFETY_KEYWORDS = ('emergency', 'safety', 'medical', 'fire', 'smoke')


def _contains_keyword(query, keywords):
    return any(re.search(rf'\b{re.escape(keyword)}\b', query, re.IGNORECASE) for keyword in keywords)


def handle_failure(user_query, attempt):
    if _contains_keyword(user_query, SAFETY_KEYWORDS):
        return 'For immediate danger, contact local emergency services. Follow posted safety instructions and directions from airport staff.'
    if attempt == 1:
        return 'I apologize, I did not fully understand that query. Could you please rephrase it, or tell me if this relates to (A) Safety/Emergency, (B) Operations/Status, or (C) Facilities/Construction?'
    return 'I apologize. I could not resolve this issue with my current data set. Please ask airport staff or visit the Information Desk.'


def get_construction_update(zone='', search_term=''):
    target = f' for {zone}' if zone else ''
    return f'Construction updates{target} are unavailable because no live data source is connected.'


def create_embeddings(chunks):
    """Create embeddings with the OpenAI Python SDK."""
    try:
        from openai import OpenAI  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("Embeddings require the 'openai' package.") from exc

    response = OpenAI().embeddings.create(
        model="text-embedding-3-small",
        input=chunks,
    )
    return [item.embedding for item in response.data]


def load_text(file_path):
    """Load text from a plain-text, PDF, or DOCX file."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".txt":
        return path.read_text(encoding="utf-8")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("PDF support requires the 'pypdf' package. Install it with 'pip install pypdf'.") from exc

        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)

    if suffix == ".docx":
        try:
            from docx import Document  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("DOCX support requires the 'python-docx' package.") from exc

        document = Document(path)
        return "\n".join(paragraph.text for paragraph in document.paragraphs)

    raise ValueError(f"Unsupported document format: {suffix}")

def ingest_documents(file_paths):
    return [load_text(file) for file in file_paths]

# CALL THIS FIRST: ingest_documents(["path/to/sop1.pdf", "path/to/sop2.docx"])


def greet():
    message = "Hello"
    print(message)  # OK

# This function MUST use standard Python code, NOT an LLM call, 
# because safety protocols are too important to let AI "interpret."

def run_safety_protocol(query):
    return 'For immediate danger, contact local emergency services. Follow posted safety instructions and directions from airport staff.'


def route_query(user_input: str):
    if _contains_keyword(user_input, SAFETY_KEYWORDS):
        return "SAFETY"
    if _contains_keyword(user_input, ('construction', 'gate', 'zone')):
        return "CONSTRUCTION"
    if _contains_keyword(user_input, ('operations', 'status')):
        return "OPERATIONS"
    return "GENERAL"


def chat_with_aioc(user_query):
    intent = route_query(user_query)
    if intent == "SAFETY":
        return run_safety_protocol(user_query)
    if intent == "CONSTRUCTION":
        return get_construction_update()
    if intent == "OPERATIONS":
        return "Current operations information is available through the airport operations desk."
    return "I apologize, I am unsure how to assist with that topic. Please try rephrasing your question."


def main():
    while True:
        user_input = input("\nYOU: ").strip()
        if user_input.lower() in ["quit", "exit"]:
            break
        if user_input:
            print("BOT:", chat_with_aioc(user_input))


if __name__ == "__main__":
    main()

