
# CareerMatch AI

An intelligent career recommendation system that combines
semantic search and Large Language Model (LLM) re-ranking
to match candidates with relevant job opportunities.

## Project Overview

Traditional job search systems rely heavily on keyword
matching. CareerMatch AI uses semantic embeddings to
understand the meaning of candidate profiles and job
descriptions, providing context-aware recommendations.

## Features

- Semantic job matching
- AI-powered job re-ranking
- PDF resume upload and text extraction
- Candidate-job fit scoring
- Personalised skill gap analysis
- Structured JSON output with validation
- JSON and CSV result downloads
- Interactive Streamlit dashboard
- Model performance evaluation using Hit@3
- Retrieval-only mode without an API key

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Streamlit | Web interface |
| Sentence Transformers | Semantic embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| NumPy | Vector operations |
| Cosine Similarity | Job retrieval and ranking |
| Groq API | LLM integration |
| Qwen | AI career analysis |
| PyPDF | Resume text extraction |
| JSON and CSV | Structured data export |

## System Architecture

Candidate Profile / PDF Resume
            |
            v
      Text Extraction
            |
            v
   Sentence Transformer
            |
            v
  384-Dimensional Embeddings
            |
            v
     Cosine Similarity
            |
            v
    Top-K Job Retrieval
            |
            v
    Optional LLM Re-ranking
            |
            v
    Structured JSON Validation
            |
            v
   Recommendations and Skill Gaps

## Installation

Install the required dependencies:

    pip install -r requirements.txt

## Run the Application

    python -m streamlit run app.py

Open the following address in your browser:

    http://localhost:8501

## Optional AI Configuration

Generate an API key from:

https://console.groq.com/keys

For Windows PowerShell:

    $env:GROQ_API_KEY = Read-Host "Enter API key" -MaskInput

Never commit your API key to GitHub.

The application supports semantic search even when
an API key is not configured.

## Command Line Usage

Run the interactive job matcher:

    python job_matcher.py

Run a specific candidate query:

    python job_matcher.py "Python SQL and GRC internship"

Run retrieval evaluation:

    python job_matcher.py --eval

## Evaluation Methodology

The system evaluates semantic retrieval using Hit@3.

A test is successful when at least one relevant job
appears among the top three retrieved results.

The current evaluation dataset contains five test queries.

## Project Structure

    Semantic_Job_Matcher/
    |-- app.py
    |-- job_matcher.py
    |-- requirements.txt
    |-- README.md
    |-- .gitignore

## Privacy and Security

- API keys are stored in environment variables.
- Private configuration files are excluded from Git.
- User consent is required before sending resume
  or profile text to the external LLM service.
- LLM responses undergo structured JSON validation.

## Current Limitations

- The dataset contains 12 sample job listings.
- The application does not retrieve live vacancies.
- Scanned PDF resumes may require OCR.
- AI-generated scores are estimates.
- The evaluation dataset is small.

## Future Enhancements

- Live job listing integration
- Vector database integration
- Larger evaluation datasets
- Resume improvement recommendations
- User authentication
- Cloud deployment

## Author

Ayesha Wasim

B.Tech Computer Science and Engineering
Jamia Hamdard University
