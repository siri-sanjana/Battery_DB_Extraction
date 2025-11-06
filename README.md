# Battery_DB_Extraction

🔋 Battery Data Extraction with XAI (Streamlit + LLM)

📌 Project Title
Battery Data Extraction and Explainability from Scientific PDFs

📖 Abstract
This project extracts structured battery information (compounds, measured properties, units, and references) from scientific PDFs. It combines robust PDF ingestion (tables and text), smart chunk selection, LLM‑based extraction, unit normalization, deduplication, and Explainable AI (XAI) via SHAP to surface feature importance. A Streamlit UI enables uploading papers, running extraction, and visualizing an XAI dashboard with actionable recommendations.

🎯 Objectives
- Ingest battery‑related PDFs and clean text and tables.
- Detect and extract properties (e.g., capacity, voltage, conductivity) with compounds.
- Normalize units and deduplicate extracted records.
- Provide an interactive XAI dashboard and recommendations.
- Export results to CSV/JSON for downstream analysis.

🛠️ Methodology
PDF & Table Ingestion
- `pdfplumber` reads page text; `tabula-py` extracts tables where available.
- Text is cleaned (hyphenation removed, whitespace normalized); abstract and references pruned.

Chunk Selection
- Heuristics prioritize text with measurement patterns and table content.
- Chemical‑rich paragraphs with sufficient numeric context are selected.

LLM Extraction
- Structured prompt requests JSON array of `{compound, property, value, unit, doi}`.
- Results are parsed, validated, and enriched with source metadata.

Normalization & Deduplication
- Units normalized by property type; records deduped by normalized signature.

Explainability (XAI)
- SHAP feature importance computed over text features to guide improvements.
- Dashboard visualizes property distributions, compound frequency, model confidence, and more.

Streamlit UI
- Upload PDFs, set max chunks, toggle XAI, and run end‑to‑end from the browser.

🧩 Feature Set
- Hybrid table/text extraction; DOI detection.
- Measurement and chemical pattern recognition.
- JSON/CSV export with normalized units.
- SHAP‑based XAI dashboard with recommendations.
- Progress feedback and temporary file management.

📁 Dataset Overview
- Input: Scientific battery PDFs (e.g., `liion.pdf`).
- Output: Structured records per compound and property; CSV/JSON.
- Attributes: property type, normalized value and unit, chemical compound, source file, DOI.

⚙️ System Requirements
- Python 3.10+ (tested on 3.12).
- Dependencies: `streamlit`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `pdfplumber`, `tabula-py`, `shap`, `scikit-learn`, `requests`.
- LLM API key for extraction (set in UI).

🚀 Quick Start
1) Create a virtual environment and install dependencies
- macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`
- Windows (PowerShell): `py -m venv .venv; .venv\\Scripts\\Activate.ps1`
- Install: `pip install -r requirements.txt`

2) Launch the Streamlit app
- `streamlit run app.py`
- Open the local URL printed in the terminal.

3) Use the UI
- Upload one or more PDFs.
- Enter your LLM API key.
- Set `max_chunks` and enable/disable XAI.
- Run extraction and download results.

🧱 Project Structure
- `app.py` — Streamlit front‑end (upload, run, visualize XAI, export).
- `backend.py` — Ingestion, chunking, LLM calls, normalization, SHAP/XAI.
- `debugging.py` — Helpers for inspecting intermediate parsing.
- `requirements.txt` — Python dependencies.
- `liion.pdf` — Example input file.

📊 Results
- Extracted property distributions and top compounds.
- SHAP‑based feature importance and model confidence visualization.
- Actionable recommendations to improve extraction coverage and quality.

🚀 Future Enhancements
- Add OCR fallbacks for scanned PDFs.
- Expand property/unit coverage and conversion rules.
- Fine‑tune chunking heuristics and LLM prompt strategies.
- Persist results in a database with versioned runs.

📚 References
- `pdfplumber`, `tabula-py` documentation for PDF processing.
- SHAP documentation for XAI.
- Domain literature on battery materials and measurement standards.

🛡️ Impact
This project accelerates battery research workflows by converting unstructured PDFs into analyzable datasets with transparent explainability. It enables faster comparisons across compounds, properties, and sources while highlighting where extraction can be improved.