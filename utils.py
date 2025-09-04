import os
import re
import json
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.output_parsers import StrOutputParser


# ---------------------------
# PDF TEXT EXTRACTION
# ---------------------------
def get_pdf_text(pdf_docs):
    """Extract all text from a list of uploaded PDFs."""
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


# ---------------------------
# TEXT CHUNKING
# ---------------------------
def chunk_text(text, chunk_size=1000, overlap=200):
    """Split text into overlapping chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len
    )
    return text_splitter.split_text(text)


# ---------------------------
# VECTOR STORE
# ---------------------------
def get_vectorstore(text_chunks, persist_directory="faiss_index"):
    """Create and save a FAISS vectorstore from text chunks."""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(text_chunks, embeddings)
    vectorstore.save_local(persist_directory)
    return vectorstore


def load_vectorstore(persist_directory="faiss_index"):
    """Load a saved FAISS vectorstore from disk."""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(persist_directory, embeddings, allow_dangerous_deserialization=True)


# ---------------------------
# LLM MODEL (Ollama)
# ---------------------------
def get_model(model_name="llama3", temperature=0):
    """Return an Ollama LLM instance."""
    return OllamaLLM(model=model_name, temperature=temperature)


# ---------------------------
# FALLBACK PARSER
# ---------------------------
def parse_text_to_json(text):
    """Parse MCQs from natural text output if JSON fails."""
    questions = []
    blocks = re.split(r"Question\s*\d*[:.]?", text, flags=re.IGNORECASE)

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        lines = [l.strip() for l in block.split("\n") if l.strip()]
        if not lines:
            continue

        q_text = lines[0]  # first line = question
        options = []

        for line in lines[1:]:
            opt_match = re.match(r"[A-D][\)\.]?\s*(.*)", line)
            if opt_match:
                options.append(opt_match.group(1))

        # Correct answer
        correct_match = re.search(r"Correct answer[:\-]?\s*([A-D])", block, re.IGNORECASE)
        correct_index = ord(correct_match.group(1)) - ord("A") if correct_match else 0

        # Bloom level
        bloom_match = re.search(r"Bloom.*?:\s*(\w+)", block, re.IGNORECASE)
        bloom = bloom_match.group(1).capitalize() if bloom_match else "Remember"

        if q_text and len(options) >= 2:
            questions.append({
                "question": q_text,
                "options": options,
                "correct_index": correct_index,
                "bloom_level": bloom
            })

    return questions


# ---------------------------
# MCQ GENERATION
# ---------------------------
def generate_mcqs(llm, retriever, lesson_name, n_questions=5, max_context_length=4000):
    """
    Generate MCQs grounded in lesson content using Bloom's taxonomy.
    Returns parsed JSON list of questions with varied Bloom levels.
    """
    prompt = PromptTemplate(
        input_variables=["lesson", "n", "context"],
        template="""
You are an AI teacher assistant.

Your ONLY job is to return multiple-choice questions in **valid JSON format**.
Do NOT add any explanations, introductions, or text outside JSON.
If you cannot follow the format, return an empty list [].

Lesson: {lesson}

Context:
{context}

Now generate {n} multiple-choice questions.

Rules:
- Each question MUST have exactly 4 options.
- The correct answer MUST be indicated by `correct_index` (0-based: 0=A, 1=B, 2=C, 3=D).
- Each question MUST include a Bloom's Taxonomy level in:
  ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"].
- Use a VARIETY of Bloom’s levels:
  * If {n} >= 6 → cover ALL levels at least once.
  * If {n} < 6 → use DISTINCT levels (no duplicates).
- Do NOT repeat the same Bloom level unless {n} > 6.

Output JSON array ONLY, like this:

[
  {{
    "question": "What is 2+2?",
    "options": ["1", "2", "3", "4"],
    "correct_index": 3,
    "bloom_level": "Remember"
  }}
]
"""
    )

    # Create chain
    chain = prompt | llm | StrOutputParser()

    # Retrieve relevant documents and build context
    docs = retriever.invoke(f"lesson {lesson_name}")
    context = "\n".join([d.page_content for d in docs[:5]])
    context = context[:max_context_length]

    # Run the chain
    raw_output = chain.invoke({"lesson": lesson_name, "n": n_questions, "context": context})

    # Parse JSON output
    questions = []
    try:
        questions = json.loads(raw_output)
    except json.JSONDecodeError:
        # Fallback: try extracting JSON array
        start, end = raw_output.find("["), raw_output.rfind("]") + 1
        if start != -1 and end > start:
            try:
                questions = json.loads(raw_output[start:end])
            except json.JSONDecodeError:
                pass

    # 🔧 Fix Bloom’s levels if missing or duplicated
    bloom_levels = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
    if questions:
        used = set()
        for i, q in enumerate(questions):
            level = q.get("bloom_level", "").strip()
            if not level or level not in bloom_levels or level in used:
                q["bloom_level"] = bloom_levels[i % len(bloom_levels)]
            used.add(q["bloom_level"])

    return questions
