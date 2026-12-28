# 🩺 Sehat AI — Blood Report Analyzer

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![LangChain](https://img.shields.io/badge/LangChain-LLM-green)
![Status](https://img.shields.io/badge/Status-Prototype-orange)

Sehat AI is an AI-powered laboratory report analysis application designed around Pakistani dietary habits. It converts unstructured blood reports into structured laboratory results, highlights abnormal values, explains findings in simple language, and generates locally relevant dietary guidance.

The application uses Streamlit, LangChain and Google AI in a two-stage LLM pipeline.

> **Disclaimer:** This project is an educational prototype, not a medical diagnostic tool. Always verify extracted results against the original report and consult a qualified physician.

## Features

- Modern healthcare dashboard with an emerald-green theme.
- Blood report extraction from pasted text.
- HIGH, LOW, NORMAL and UNKNOWN result classification using report reference ranges.
- Patient overview and laboratory result counters.
- Color-coded laboratory results and CSV export.
- Plain-language health summaries and medical follow-up guidance.
- Pakistani dietary suggestions using locally available foods.
- Daily meal plan covering breakfast, lunch, dinner and snacks.
- English and Urdu AI-generated guidance.
- Session state, basic JSON validation and error handling.
- External AI processing consent and privacy reminders.

## Supported Laboratory Reports

| Panel | Example tests |
| --- | --- |
| Complete Blood Count (CBC) | Hemoglobin, hematocrit, WBC, platelets |
| Lipid Panel | Total cholesterol, LDL, HDL, triglycerides |
| Metabolic Panel | Fasting glucose, HbA1c, creatinine, eGFR |
| Liver Function | ALT, AST, total bilirubin |

Other text-based tests may also be extracted when values and reference ranges are provided.

## Architecture

```mermaid
flowchart TD
    A[Blood Report Input] --> B[Streamlit UI and Consent]
    B --> C[Stage 1: LLM Extraction]
    C --> D[JSON Parsing and Basic Validation]
    D --> E[Structured Laboratory Results]
    E --> F[Stage 2: LLM Health and Diet Guidance]
    F --> G[JSON Parsing]
    E --> H[Results Dashboard and CSV Export]
    G --> I[Health Summary]
    G --> J[Pakistani Diet and Meal Plan]
    G --> K[Lifestyle and Follow-up Guidance]
```

### Stage 1 — Laboratory Data Extraction

The LLM extracts test names, values, units, categories and reference ranges. It assigns a status based on the supplied report. Missing or ambiguous reference ranges should be marked UNKNOWN.

### Stage 2 — Health and Dietary Guidance

The extracted laboratory data is passed to a second LLM call to generate educational health explanations, dietary suggestions and medical follow-up guidance. The patient name is not needed for this second call.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Application logic |
| Streamlit | Interactive dashboard |
| LangChain | LLM integration and orchestration |
| Google AI / Gemma | Extraction and guidance generation |
| Pandas | Laboratory results table and CSV export |
| python-dotenv | Environment configuration |
| JSON | Structured model responses |

## Project Structure

```text
sehat-ai/
├── .streamlit/
│   └── config.toml
├── main.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd sehat-ai
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

Example `requirements.txt`:

```text
streamlit>=1.45
python-dotenv
langchain-google-genai
pandas>=2.1
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
GEMINI_MODEL=gemma-4-31b-it
```

Obtain an API key from [Google AI Studio](https://aistudio.google.com/). Ensure the configured model is available to your account. Never commit your real API key.

### 5. Run the application

```bash
python -m streamlit run main.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Example Blood Report

The following is synthetic data for demonstration only.

```text
Patient: Demo Patient, Age 52, Male
Date: December 18, 2026

COMPLETE BLOOD COUNT (CBC)
--------------------------
Hemoglobin:        14.2 g/dL        (Normal: 13.5–17.5)
Hematocrit:        43%              (Normal: 41–53%)
WBC:               9.2 x10^3/uL     (Normal: 4.5–11.0)
Platelets:         285 x10^3/uL     (Normal: 150–400)

LIPID PANEL
-----------
Total Cholesterol: 254 mg/dL        (Normal: <200)
LDL Cholesterol:   172 mg/dL        (Normal: <100)
HDL Cholesterol:   38 mg/dL         (Normal: >40)
Triglycerides:     220 mg/dL        (Normal: <150)

METABOLIC PANEL
---------------
Glucose (Fasting): 142 mg/dL        (Normal: 70–99)
HbA1c:             7.2%             (Normal: <5.7%)
Creatinine:        1.5 mg/dL        (Normal: 0.7–1.3)
eGFR:              56 mL/min        (Normal: >60)

LIVER FUNCTION
--------------
ALT:               65 U/L           (Normal: 7–40)
AST:               48 U/L           (Normal: 10–40)
Bilirubin Total:   1.1 mg/dL        (Normal: 0.2–1.2)
```

## Pakistani Dietary Guidance

The application is designed to suggest familiar, affordable foods such as whole-wheat roti, daliya, masoor dal, moong dal, chana, bhindi, palak, seasonal vegetables, plain yogurt, grilled chicken and fish. It may suggest limiting sugary drinks, mithai, deep-fried snacks and excessive ghee where appropriate.

Recommendations depend on the reported results. These examples are not universally suitable, especially for people with kidney disease, allergies or other dietary restrictions.

## Dashboard Modules

| Module | Description |
| --- | --- |
| Patient Overview | Available demographic and report details |
| Lab Results | Structured, color-coded laboratory results |
| Health Summary | Educational explanations and key findings |
| Pakistani Diet | Food suggestions and example daily meal plan |
| Lifestyle | General lifestyle and follow-up guidance |

## Privacy and Security

- The application sends the pasted report to an external AI service after user consent.
- Remove names, CNIC numbers, contact details and other identifying information before submitting reports.
- The second LLM call excludes the patient name, but the first call receives the pasted report.
- API keys should be stored in environment variables.
- Prompt-level instructions discourage following embedded report instructions and inventing missing values; these are not comprehensive security controls.
- The prototype has no implemented authentication, clinical audit trail or automatic de-identification.

Suggested `.gitignore`:

```gitignore
.env
.venv/
__pycache__/
*.pyc
.pytest_cache/
```

## Limitations

- Laboratory extraction and numerical classification are currently LLM-based and may be incorrect.
- JSON validation is basic; schema-constrained output is not guaranteed.
- Medical guidance is not grounded in a verified clinical knowledge base.
- Urgent findings may be missed or incorrectly flagged.
- The application does not diagnose diseases, prescribe treatment or replace medical professionals.
- PDF uploads, OCR, historical comparisons and full Urdu interface localization are not currently implemented.

## Roadmap

- [ ] Deterministic Python-based reference range classification
- [ ] Pydantic schemas and comprehensive output validation
- [ ] Automatic patient data anonymization
- [ ] Clinically reviewed critical-value detection
- [ ] RAG using verified medical and nutritional guidelines
- [ ] Prompt injection defenses and automated safety evaluation
- [ ] PDF upload and OCR support
- [ ] Historical laboratory report comparison
- [ ] Full Urdu interface and right-to-left layout
- [ ] Downloadable PDF summaries
- [ ] Unit, integration and end-to-end tests
- [ ] Docker deployment

## Contributing

Contributions to extraction accuracy, interface accessibility, localization, privacy and safety evaluation are welcome. Use synthetic or properly de-identified data in examples, tests and issue reports.

---

**Sehat AI — Understand your laboratory results and make informed health choices.**
