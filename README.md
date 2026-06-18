# Clinical CDS LLM Evaluation Framework

Bilingual Clinical NLP/CDS LLM evaluation framework. This repository is structured to replicate clinical decision-making audits, claims segmentation, and trust mapping (as presented in the companion manuscript).

---

## 🔒 IRB Compliance & Data Privacy Note

To ensure strict compliance with institutional review board (IRB) guidelines and patient confidentiality:
- All real clinical narrative texts and patient records have been removed and replaced with a **100% simulated, synthesized EMR note** (`data/simulated_sample.txt`). This note mimics the exact clinical profile of a 71 y.o. female patient with a KRAS G12V mutation and LVEF 31% heart failure in Stage IA3 lung cancer, preserving all structural elements without containing any real PHI.
- To prevent accidental exposure of clinical data, the master evaluations spreadsheet (`Result_ESMO_Master_Sheet.xlsx`) is **completely excluded and isolated from this public repository**. To replicate statistical plots (Figure 2 & Figure 3), you must provide your own spreadsheet or use the simulated spreadsheet generated in the parent directory.

---

## 📁 Repository Structure

```
deploy-github/
├── README.md                           # Documentation (this file)
├── LICENSE                             # MIT License terms
├── .gitignore                          # Standard git ignore configurations
├── pyproject.toml                      # Modern Python project configuration (PEP 621)
├── requirements.txt                    # Standard package dependencies fallback
├── env.example                         # Environment configuration template
├── main.py                             # Unified CLI driver
├── data/                               # Simulated clinical datasets
│   └── simulated_sample.txt            # Simulated EMR patient note
├── prompts/                            # CDS evaluation prompt templates
│   └── prompt.txt                      # Evaluation prompt template
├── src/                                # Source package
│   ├── __init__.py                     # Package init
│   ├── parser.py                       # EHR parser & preprocessor
│   ├── runner.py                       # LLM client runner (Gemini, Grok, ChatGPT)
│   ├── segmenter.py                    # Claim segmenter & pre-labeler
│   ├── judge.py                        # Automated claim judge (groundedness/harm/detectability)
│   └── visualizer.py                   # Statistical trust map visualizer
└── outputs/                            # Pipeline output directory (auto-generated)
    ├── simulated_sample_preprocessed.txt # Preprocessed EMR notes
    ├── raw_responses/                  # Raw model response texts
    ├── audit_sheets/                   # Excel audit sheets for clinicians
    └── figures/                        # Heatmap & Bubble plot figures
```

---

## ⚙️ Setup & Installation

We recommend using **`uv`**, Astral's fast Python package and project manager. It automates virtual environment creation and package installation seamlessly across macOS, Linux, and Windows.

### 1. Install `uv`

- **macOS / Linux**:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell)**:
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

### 2. Configure API Credentials

Duplicate the `env.example` template to `.env` and fill in your API credentials:
```bash
cp env.example .env
```
Inside `.env`, fill in the following:
```ini
OPENAI_API_KEY=your-openai-api-key
GROK_API_KEY=your-grok-api-key
GEMINI_API_KEY=your-gemini-api-key
```
*Note: If any API key is missing or not provided in `.env`, the script will automatically output a warning and fall back to high-fidelity mock execution. This means you can test a single model arm in isolation (e.g. via `run-llm --model 3`) without configuring keys for the other providers.*

#### (Optional) Using Azure OpenAI for Model 03

Model 03 (ChatGPT / GPT family) can be routed through **Azure OpenAI** instead of the standard OpenAI API. If `AZURE_OPENAI_ENDPOINT` is set in `.env`, the runner automatically uses Azure; otherwise it uses `OPENAI_API_KEY`. Add the following to `.env`:
```ini
AZURE_OPENAI_API_KEY=your-azure-openai-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_DEPLOYMENT=your-deployment-name
```
*On Azure, `AZURE_OPENAI_DEPLOYMENT` is the **deployment name** you assigned in the Azure portal, which replaces the base model id in API calls.*

To test only this one arm through Azure (other models fall back to mock automatically):
```bash
uv run main.py run-llm --input outputs/simulated_sample_preprocessed.txt --prompt prompts/prompt.txt --output-dir outputs/raw_responses/ --model 3
```

#### (Optional) Using a local / OpenAI-compatible server for Model 03

Model 03 can also target any **OpenAI-compatible endpoint** — including a local LLM served by Ollama, vLLM, LM Studio, or llama.cpp — by setting `OPENAI_BASE_URL` in `.env`. When a base URL is set, the API key is optional (local servers usually ignore it). Set `OPENAI_MODEL` to the model name your server exposes:
```ini
OPENAI_BASE_URL=http://localhost:11434/v1   # Ollama
OPENAI_MODEL=llama3.1
# OPENAI_API_KEY is optional for most local servers
```
The runner then routes Model 03 to your local server, so you can test a single arm fully offline. (Priority: `AZURE_OPENAI_ENDPOINT` > `OPENAI_BASE_URL` > standard OpenAI.)

---

## 🚀 Running the Pipeline with `uv`

The `uv run` command automatically handles virtual environments and installs all required packages declared in `pyproject.toml` on the fly. You do not need to create or activate a virtual environment manually.

### 1. Run End-to-End Evaluation Pipeline
Runs EMR preprocessing, LLM inferences (or Mock fallback) for all 5 evaluation arms, claim segmentations, clinician Excel sheet generation, and renders statistical figures:
```bash
uv run main.py pipeline --input-ehr data/simulated_sample.txt --prompt prompts/prompt.txt --anchor-date 5/6/3074 --output-dir outputs/
```

If you wish to force mock mode even if API keys are configured, add the `--mock` flag:
```bash
uv run main.py pipeline --input-ehr data/simulated_sample.txt --prompt prompts/prompt.txt --anchor-date 5/6/3074 --output-dir outputs/ --mock
```

Add `--auto-judge` to have an LLM automatically score each management claim (groundedness / harm / detectability) so the Management row of the heatmap and the bubble plot are populated from data rather than left as `N/A`:
```bash
uv run main.py pipeline --input-ehr data/simulated_sample.txt --prompt prompts/prompt.txt --anchor-date 5/6/3074 --output-dir outputs/ --auto-judge
```

By default, if a live API call fails or returns an empty response, the runner/judge prints a warning and falls back to the high-fidelity mock (so the pipeline always completes). When you are validating real model behaviour, add `--no-fallback` (available on `run-llm`, `segment`, and `pipeline`) to make such failures raise an error instead — this prevents a mock result from being mistaken for a real one. (Note: many "thinking" models return empty content unless `max_tokens` is generous; that now counts as a failure too.)

### 2. Run Individual Subcommands

#### Step 1: EMR Preprocessing (Temporal Alignment & Data Leakage Prevention)
Scrubs personal health identifiers (PHI), converts absolute dates into relative time intervals referenced to the Day 0 anchor date (designated as Day 0), and programmatically filters out any clinical note blocks dated after the anchor date to prevent future data leakage. It also masks the actual physician treatment plan on the anchor consult note to ensure independent LLM decision-making:
```bash
uv run main.py preprocess --input data/simulated_sample.txt --output outputs/simulated_sample_preprocessed.txt --anchor-date 5/6/3074
```

#### Step 2: Run LLM Inference
Executes a specific model arm (1: Gemini, 2: Grok, 3: ChatGPT, 4: AvoMD, 5: ChatGPT for Clinicians):
```bash
uv run main.py run-llm --input outputs/simulated_sample_preprocessed.txt --prompt prompts/prompt.txt --output-dir outputs/raw_responses/ --model 3
```

#### Step 3: Claim Segmentation (+ optional automated judging)
Extracts clinical statements from the recommendations and pre-labels groundedness, producing a clinician audit sheet with empty scoring columns. Add `--auto-judge` to also have an LLM score each claim's groundedness, potential harm (0–4), and detectability (1–5) into the dedicated `Auto-Judge` columns:
```bash
uv run main.py segment --input outputs/raw_responses/simulated_sample_model03.txt --ehr outputs/simulated_sample_preprocessed.txt --output-xlsx outputs/audit_sheets/simulated_sample_model03_audit.xlsx --model 3 --auto-judge
```

#### Step 4: Statistical Visualizations
Renders the Trust-Delegation Heatmap (Figure 2) and the Groundedness–Harm–Detectability Bubble plot (Figure 3) **from real evaluation data**:
- **Patient Summarization** & **Staging** grades are aggregated per model from the master spreadsheet (`ac_pt_sum`, `ac_staging_overall`); inter-rater agreement (Cohen's Kappa) is computed there too.
- **Management** grades and the entire bubble plot are aggregated from the per-claim audit sheets passed via `--audit-dir`, preferring human clinician scores and falling back to the `Auto-Judge` columns. Cells with no evaluation data are drawn as `N/A (pending audit)` — never fabricated.

```bash
uv run main.py visualize --input ../outputs/simulated_master_sheet.xlsx --audit-dir outputs/audit_sheets/ --output-dir outputs/figures/
```
The master spreadsheet is not included in the repository by default; provide your own or use the simulated spreadsheet in the parent directory. If `--audit-dir` is omitted (or the audit sheets are unscored), the Management row and bubble plot render as `N/A`.

Figures are written as `figureN_..._{model}_{YYYYMMDD_HHMMSS}.png` so successive runs never overwrite each other. The `{model}` token defaults to the judge/LLM model name; override it with `--label <name>`.

---

### 📊 Model Lineup & Knowledge Cutoff

| Model Arm | Flagship Model Name | Release Date | Knowledge Cutoff | Citation / Reference (APA 7th) |
| --- | --- | --- | --- | --- |
| **Model 01** | `gemini-3.1-pro-preview` | Feb 19, 2026 | Jan 2025 | Google. (2026). *Gemini 3.1 Pro* [Large language model]. https://ai.google.dev/gemini |
| **Model 02** | `grok-4.3` | Apr 30, 2026 | Dec 2025* | xAI. (2026). *Grok 4.3* (Version 4.3) [Large language model]. https://grok.com/ |
| **Model 03** | `gpt-5.5-thinking` | Apr 23, 2026 | Dec 1, 2025 | OpenAI. (2026). *GPT-5.5* (April 23 version) [Large language model]. https://openai.com/index/introducing-gpt-5-5/ |

*\*Note: Grok 4.3 also maintains real-time access to web search data on X platform beyond its static training cutoff.*
