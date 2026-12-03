
import streamlit as st
import json
import csv
import io
import os
from pypdf import PdfReader

st.set_page_config(
    page_title="CareerMatch AI",
    page_icon="💼",
    layout="wide"
)

from job_matcher import search, llm_rerank, JOBS, EVAL_SET

# ---------------- WEBSITE DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background-color: #111c30;
}
[data-testid="stMetric"] {
    background-color: #172238;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #334155;
}
.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    width: 100%;
    padding: 12px;
    font-weight: bold;
    border: none;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 15px;
}
h1, h2, h3 {
    color: #f1f5f9;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.title("💼 CareerMatch AI")
st.sidebar.caption("Intelligent Career Recommendation System")

page = st.sidebar.radio(
    "Navigation",
    ["Job Matcher", "Model Evaluation", "About Project"]
)

st.sidebar.divider()

k = st.sidebar.slider(
    "Number of recommendations",
    1, len(JOBS), 5
)

use_llm = st.sidebar.checkbox(
    "Enable AI Career Analysis",
    value=False
)

if os.getenv("GROQ_API_KEY"):
    st.sidebar.success("API key configured")
else:
    st.sidebar.warning("Retrieval-only mode")

st.sidebar.caption(
    "Semantic search works without an API key."
)

# ---------------- JOB MATCHER ----------------

if page == "Job Matcher":

    st.title("🚀 Find Your Next Career Opportunity")

    st.markdown(
        "Discover roles that match your skills, "
        "qualifications and career interests."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Sample Jobs", len(JOBS))
    c2.metric("Embedding Dimensions", 384)
    c3.metric("Technology", "Hybrid AI")

    st.divider()

    st.subheader("👤 Your Career Profile")

    resume = st.file_uploader(
        "Upload your resume (optional)",
        type=["pdf"]
    )

    resume_text = ""

    if resume is not None:
        try:
            reader = PdfReader(resume)

            resume_text = "\n".join(
                p.extract_text() or ""
                for p in reader.pages
            )

            if resume_text.strip():
                st.success("Resume extracted successfully!")
            else:
                st.warning(
                    "No readable text found. "
                    "Please enter your skills manually."
                )

            with st.expander("View extracted resume"):
                st.text(resume_text)

        except Exception:
            st.error("Unable to read this PDF.")

    profile = st.text_area(
        "Enter your skills, experience and career interests",
        placeholder=(
            "Example: Python, SQL, ISO 27001, "
            "risk registers and GRC internship."
        ),
        height=160
    )

    consent = False

    if use_llm:
        consent = st.checkbox(
            "I agree to send my entered profile and "
            "extracted resume text to Groq for AI analysis."
        )

    if st.button("🔍 Find My Career Matches"):

        full_profile = (
            profile + "\n" + resume_text
        ).strip()

        if not full_profile:
            st.warning("Enter your profile or upload a resume.")

        else:

            with st.spinner("Finding relevant jobs..."):
                candidates = search(full_profile, k)

            result = None

            if use_llm and consent:
                with st.spinner("Generating AI career analysis..."):
                    result = llm_rerank(
                        full_profile,
                        candidates
                    )

                if result is None:
                    st.warning(
                        "AI analysis unavailable. "
                        "Showing semantic search results."
                    )

            elif use_llm:
                st.info(
                    "AI analysis skipped because "
                    "consent was not provided."
                )

            st.session_state["candidates"] = candidates
            st.session_state["result"] = result

    if "candidates" in st.session_state:

        candidates = st.session_state["candidates"]
        result = st.session_state["result"]

        st.divider()
        st.subheader("🎯 Recommended Opportunities")

        analysis = {}

        if result:
            analysis = {
                m["job_id"]: m
                for m in result["matches"]
            }

            candidates = sorted(
                candidates,
                key=lambda item: analysis[
                    item[0]["id"]
                ]["fit_score"],
                reverse=True
            )

        export_data = []

        for rank, (job, score) in enumerate(candidates, 1):

            with st.container(border=True):

                left, right = st.columns([4, 1])

                with left:
                    st.subheader(f"{rank}. {job['title']}")
                    st.markdown(
                        f"**Company:** {job['company']}"
                    )
                    st.write(job["desc"])

                with right:

                    if job["id"] in analysis:
                        fit = analysis[job["id"]]["fit_score"]
                        st.metric("AI Fit Score", f"{fit}/100")
                    else:
                        st.metric("Similarity", f"{score:.2f}")

                st.caption(
                    f"Cosine similarity: {score:.3f}"
                )

                if job["id"] in analysis:

                    item = analysis[job["id"]]

                    st.progress(item["fit_score"] / 100)

                    st.markdown("**Why this role matches you**")
                    st.write(item["reason"])

                    st.markdown("**Skills to develop**")

                    if item["missing_skills"]:
                        for skill in item["missing_skills"]:
                            st.write("• " + skill)
                    else:
                        st.success(
                            "No skill gaps identified "
                            "from the supplied profile."
                        )

                else:
                    st.progress(
                        float(max(0, min(1, score)))
                    )

                export_data.append({
                    "job_id": job["id"],
                    "title": job["title"],
                    "company": job["company"],
                    "similarity": round(score, 4),
                    "fit_score": analysis.get(
                        job["id"], {}
                    ).get("fit_score"),
                    "reason": analysis.get(
                        job["id"], {}
                    ).get("reason", ""),
                    "missing_skills": analysis.get(
                        job["id"], {}
                    ).get("missing_skills", [])
                })

        st.divider()
        st.subheader("📥 Download Your Results")

        d1, d2 = st.columns(2)

        d1.download_button(
            "Download JSON",
            data=json.dumps(export_data, indent=2),
            file_name="career_matches.json",
            mime="application/json"
        )

        buffer = io.StringIO()

        writer = csv.DictWriter(
            buffer,
            fieldnames=list(export_data[0].keys())
        )

        writer.writeheader()

        for item in export_data:
            writer.writerow(item)

        d2.download_button(
            "Download CSV",
            data=buffer.getvalue(),
            file_name="career_matches.csv",
            mime="text/csv"
        )

        with st.expander("View structured JSON output"):
            st.json(export_data)

        st.caption(
            "AI fit scores are estimates, not hiring "
            "probabilities. Listings are sample data."
        )

# ---------------- MODEL EVALUATION ----------------

elif page == "Model Evaluation":

    st.title("📊 Model Performance Evaluation")

    st.write(
        "Evaluate semantic retrieval using predefined "
        "queries and the Hit@3 metric."
    )

    if st.button("Run Model Evaluation"):

        hits = 0
        rows = []

        with st.spinner("Evaluating model..."):

            for query, expected in EVAL_SET:

                results = search(query, 3)

                ids = {
                    job["id"]
                    for job, score in results
                }

                hit = bool(ids & expected)

                hits += int(hit)

                rows.append({
                    "Test Query": query,
                    "Top Match": results[0][0]["title"],
                    "Result": "PASS" if hit else "FAIL"
                })

        accuracy = hits / len(EVAL_SET)

        a, b, c = st.columns(3)

        a.metric("Test Cases", len(EVAL_SET))
        b.metric("Passed", hits)
        c.metric("Hit@3", f"{accuracy:.0%}")

        st.progress(accuracy)

        st.dataframe(
            rows,
            use_container_width=True
        )

        st.info(
            "This evaluation uses five sample queries. "
            "It does not establish general model accuracy."
        )

# ---------------- ABOUT PROJECT ----------------

else:

    st.title("ℹ️ About CareerMatch AI")

    st.markdown("""
    ### Project Overview

    CareerMatch AI is an intelligent job recommendation
    system combining semantic search with optional
    Large Language Model re-ranking.

    ### Technologies Used

    - Python
    - Streamlit
    - Sentence Transformers
    - all-MiniLM-L6-v2
    - NumPy
    - Cosine Similarity
    - Groq API
    - Qwen Language Model
    - PyPDF
    - JSON and CSV

    ### System Workflow

    1. Candidate enters skills or uploads a PDF resume.
    2. The embedding model converts text into vectors.
    3. Cosine similarity retrieves relevant jobs.
    4. Optional LLM analysis evaluates candidate fit.
    5. Structured recommendations are displayed.
    6. Results can be downloaded.

    ### Current Limitations

    - Uses a sample dataset of 12 jobs.
    - Does not retrieve live job vacancies.
    - Scanned resumes may require OCR.
    - AI-generated recommendations may contain errors.
    """)

st.divider()
st.caption(
    "CareerMatch AI | Intelligent Job Recommendation System"
)
