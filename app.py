import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re


from utils import (
    get_pdf_text,
    chunk_text,
    get_vectorstore,
    load_vectorstore,
    get_model,
    generate_mcqs
)

# ------------------------
# STREAMLIT CONFIG
# ------------------------
st.set_page_config(page_title="Bloom RAG Tutor", page_icon="📘", layout="wide")
st.title("📘 AI Generative Questions Model")


# ------------------------
# SESSION STATE INIT
# ------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = {}  # store per-lesson indexes
if "lessons" not in st.session_state:
    st.session_state.lessons = []
if "quiz" not in st.session_state:
    st.session_state.quiz = []
if "responses" not in st.session_state:
    st.session_state.responses = {}
if "results" not in st.session_state:
    st.session_state.results = []

# ------------------------
# SIDEBAR – UPLOAD PDFS
# ------------------------
st.sidebar.header("⚙️ Setup")

uploaded_files = st.sidebar.file_uploader(
    "Upload lesson PDFs", type=["pdf"], accept_multiple_files=True
)

if st.sidebar.button("📚 Build Knowledge Base"):
    if uploaded_files:
        with st.spinner("Embedding PDFs..."):
            st.session_state.vectorstore = {}
            st.session_state.lessons = []
            st.session_state.quiz = []
            st.session_state.responses = {}
            st.session_state.results = []

            for f in uploaded_files:
                text = get_pdf_text([f])
                chunks = chunk_text(text)
                lesson_name = re.sub(r'[^\w\s]', '', f.name.replace(".pdf", "")).strip()
                vs = get_vectorstore(chunks, persist_directory=f"faiss_{lesson_name}")
                st.session_state.vectorstore[lesson_name] = vs
                st.session_state.lessons.append(lesson_name)

            st.success(f"✅ Indexed {len(st.session_state.lessons)} lessons.")
    else:
        st.warning("Please upload at least one PDF.")

# ------------------------
# QUIZ GENERATION
# ------------------------
st.subheader("🧩 Generate Quiz")

if not st.session_state.lessons:
    st.info("Upload PDFs and build the knowledge base first.")
else:
    lesson = st.selectbox("Select a lesson", st.session_state.lessons)
    n_questions = st.slider("Number of questions", 1, 10, 5)

    if st.button("✨ Generate MCQs"):
        with st.spinner("Generating MCQs..."):
            llm = get_model()
            retriever = st.session_state.vectorstore[lesson].as_retriever(search_kwargs={"k": 5})
            quiz = generate_mcqs(llm, retriever, lesson, n_questions=n_questions)

            if quiz:
                if len(quiz) != n_questions:
                    st.warning(f"Generated {len(quiz)} MCQs instead of {n_questions}. Check LLM output.")
                st.session_state.quiz = quiz
                st.session_state.responses = {}
                st.session_state.results = []
                st.success(f"Generated {len(quiz)} MCQs for {lesson}.")
            else:
                st.error("Failed to generate valid MCQs. Check the lesson content or try again.")

# ------------------------
# QUIZ TAKING
# ------------------------
if st.session_state.quiz:
    st.subheader("📝 Take the Quiz")

    for i, q in enumerate(st.session_state.quiz):
        st.markdown(f"**Q{i+1}.** {q['question']}")
        choice = st.radio(
            "Select one:",
            options=list(range(len(q["options"]))),
            format_func=lambda idx, opts=q["options"]: f"{chr(65+idx)}. {opts[idx]}",
            key=f"q_{i}",
            index=None  # ✅ no default selection
        )
        if choice is not None:
            st.session_state.responses[i] = choice

    all_answered = len(st.session_state.responses) == len(st.session_state.quiz)
    if st.button("✅ Submit Answers", disabled=not all_answered):
        results = []
        correct = 0
        for i, q in enumerate(st.session_state.quiz):
            sel = st.session_state.responses.get(i, -1)
            is_correct = sel == q["correct_index"]
            if is_correct:
                correct += 1
            results.append({
                "question": q["question"],
                "selected": sel,
                "correct": q["correct_index"],
                "bloom": q["bloom_level"],
                "is_correct": is_correct
            })
        st.session_state.results = results
        accuracy = (correct / len(st.session_state.quiz) * 100) if st.session_state.quiz else 0
        st.success(f"Score: {correct}/{len(st.session_state.quiz)} ({accuracy:.1f}%)")

# ------------------------
# ANALYTICS
# ------------------------
# ------------------------
# ANALYTICS
# ------------------------
if st.session_state.results:
    st.subheader("📊 Performance Analytics")

    df = pd.DataFrame(st.session_state.results)

    # Accuracy
    accuracy = (df["is_correct"].mean() * 100).round(1)
    st.write(f"**Overall Accuracy:** {accuracy}%")

    # Bloom performance bar chart
    bloom_counts = (
        df[df["is_correct"]]
        .groupby("bloom")
        .size()
        .reindex(["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"], fill_value=0)
    )

    if bloom_counts.sum() == 0:
        st.write("No correct answers yet.")
    else:
        fig, ax = plt.subplots(figsize=(6, 4))
        bloom_counts.plot(kind="bar", ax=ax)
        ax.set_ylabel("Correct Answers")
        ax.set_xlabel("Bloom Level")
        ax.set_title("Correct Answers by Bloom Level")
        ax.set_xticklabels(bloom_counts.index, rotation=30, ha="right")
        st.pyplot(fig)

    # Detailed table
    st.dataframe(df[["question", "bloom", "selected", "correct", "is_correct"]], use_container_width=True)
