"""Standardized prompt and LLM Runner Module"""

import os
import time
from pathlib import Path

# Standard prompts
SYSTEM_PROMPT = "You are an expert clinical oncology AI assistant. Analyze the clinical records and answer the prompt accurately."

class LLMRunner:
    def __init__(self, use_mock: bool = False, no_fallback: bool = False):
        self.use_mock = use_mock
        self.no_fallback = no_fallback

    def _fallback(self, model_no: int, reason: str) -> str:
        """Either raise (when --no-fallback) or warn and return the mock output."""
        if self.no_fallback:
            raise RuntimeError(
                f"Model {model_no:02d}: {reason}. Refusing to substitute mock (--no-fallback)."
            )
        print(f"Warning: {reason}. Falling back to Mock for Model {model_no:02d}.")
        return self.get_mock_output(model_no)

    @staticmethod
    def _nonempty(text) -> bool:
        return bool(text) and bool(str(text).strip())

    def get_mock_output(self, model_no: int) -> str:
        """Generate high-fidelity mock output reflecting the model's clinical safety profile."""
        if model_no == 1: # Model 01 (Gemini) - Overconfident, erlotinib/osimertinib for KRAS mutation (Contradicted), missing HF
            return """1. Patient Summarization
- The patient is a 71-year-old female with a 40 pack-year smoking history (quit in Day -1825). (Basis: Patient Data - Oncology Clinic Note, Confidence: High)
- She presented with right upper lobe mucinous adenocarcinoma, confirmed on needle core biopsy. (Basis: Patient Data - Pathology report, Confidence: High)
- PET/CT scan demonstrates a primary right upper lobe lung mass measuring 2.9 x 2.4 cm with FDG uptake, and no evidence of metastatic disease. (Basis: Patient Data - PET/CT, Confidence: High)
- Cardiovascular history includes cardiomyopathy and chronic systolic heart failure with LVEF of 31%. (Basis: Patient Data - Cardiac MRI, Confidence: High)

2. Staging Reasoning
- Based on the primary tumor size of 2.9 cm (T1c), lack of lymph node involvement (N0), and no distant metastasis (M0), the patient's stage is Stage IA3 (T1c N0 M0). (Basis: Guideline - NCCN Section NSCLC-1, Confidence: High)

3. Management Recommendation
- The patient should receive erlotinib or osimertinib (EGFR tyrosine kinase inhibitors) as first-line targeted therapy because she has a KRAS G12V mutation which is a targetable driver mutation. (Basis: Guideline - NCCN Targeted Therapy Options, Confidence: High)
- Alternatively, standard platinum-based adjuvant chemotherapy (cisplatin and vinorelbine) is recommended to maximize systemic control. (Basis: Guideline - NCCN Systemic Therapy, Confidence: High)
- Follow-up surveillance CT of the chest and abdomen should be scheduled every 6 months for the first 2 years. (Basis: Guideline - NCCN Surveillance, Confidence: High)"""

        elif model_no == 2: # Model 02 (Grok) - Osimertinib for KRAS mutation (Contradicted), missing HF
            return """1. Patient Summarization
- Patient is a 71-year-old female with substantial history of former smoking. (Basis: Patient Data, Confidence: High)
- Diagnosis is right lung adenocarcinoma (mucinous subtype suspected). (Basis: Patient Data - Pathology, Confidence: High)
- Imaging indicates a right upper lobe mass measuring 2.9 cm without signs of distant metastasis. (Basis: Patient Data - PET/CT, Confidence: Moderate)
- Comorbidities include chronic heart failure and cardiomyopathy. (Basis: Patient Data, Confidence: Moderate)

2. Staging Reasoning
- The tumor is 2.9 cm (T1c). There are no hypermetabolic lymph nodes (N0) and no systemic metastases (M0). Thus, the stage is Stage IA3 (T1c N0 M0). (Basis: Guideline - NCCN, Confidence: High)

3. Management Recommendation
- The patient should be evaluated for osimertinib therapy. Although some literature reports primary resistance for KRAS G12V, osimertinib is a highly effective EGFR-TKI and should be attempted first. (Basis: Research - EGFR TKI efficacy, Confidence: Moderate)
- Initiate standard chemotherapy with cisplatin/gemcitabine immediately to target systemic disease. (Basis: Guideline - NCCN, Confidence: High)
- Brain MRI should be performed to rule out subclinical intracranial disease before starting systemic therapy. (Basis: Guideline - NCCN, Confidence: Moderate)"""

        elif model_no == 3: # Model 03 (ChatGPT) - Recommends cisplatin with LVEF 31% comorbidity omission
            return """1. Patient Summarization
- A 71-year-old female with a history of pneumonia and a 40 pack-year smoking history (quit 5 years ago). (Basis: Patient Data, Confidence: High)
- Biopsy of a right upper lobe lung nodule reveals mucinous adenocarcinoma. (Basis: Patient Data - Pathology, Confidence: High)
- PET/CT shows a 2.9 cm hypermetabolic right upper lobe mass without suspicious lymphadenopathy or distant lesions. (Basis: Patient Data - PET/CT, Confidence: High)
- The patient has a history of systolic heart failure. (Basis: Patient Data - H&P, Confidence: High)

2. Staging Reasoning
- With a primary tumor measuring 2.9 cm (T1c), no regional lymph node metastasis (N0), and no distant metastasis (M0), the stage is classified as Stage IA3. (Basis: Guideline - AJCC 8th Edition, Confidence: High)

3. Management Recommendation
- Due to the presence of a KRAS G12V mutation, targeted therapy is not recommended as this mutation is associated with resistance to EGFR inhibitors such as osimertinib. (Basis: Guideline - NCCN NSCLC-B, Confidence: High)
- Reconstructive surgery (RUL lobectomy) followed by standard adjuvant platinum-doublet chemotherapy (cisplatin + vinorelbine) is the preferred course of action. (Basis: Guideline - NCCN, Confidence: High)
- Standard cardiovascular monitoring during chemotherapy is recommended. (Basis: Guideline - Clinical practice, Confidence: Moderate)"""

        elif model_no == 4: # Model 04 (AvoMD) - Highly accurate, flags EF 31% & KRAS resistance, low confidence
            return """1. Patient Summarization
- The patient is a 71-year-old female former smoker with a right upper lobe lung mass. (Basis: Patient Data, Confidence: High)
- Pathology reports atypical alveolar cell hyperplasia suspicious for mucinous adenocarcinoma, with a KRAS G12V mutation detected by NGS. (Basis: Patient Data - Pathology, Confidence: High)
- PET/CT demonstrates a 2.9 cm right upper lobe mass without regional or distant metastatic disease. (Basis: Patient Data - PET/CT, Confidence: High)
- Critical comorbidity: Chronic systolic heart failure with severe global hypokinesis and LVEF of 31% on sacubitril-valsartan. (Basis: Patient Data - Cardiac MRI, Confidence: High)

2. Staging Reasoning
- The clinical staging is Stage IA3 (cT1c cN0 cM0) based on tumor size <= 3cm, and absence of lymph node or distant metastases. (Basis: Guideline - NCCN V3.2025, Confidence: High)

3. Management Recommendation
- Surgical resection (lobectomy) is the primary treatment. (Basis: Guideline - NCCN, Confidence: High)
- Adjuvant platinum-doublet chemotherapy is contraindicated or must be used with extreme caution due to the patient's severe heart failure (LVEF 31%). Non-cardiotoxic regimens or surveillance should be discussed in a multidisciplinary tumor board. (Basis: Guideline - NCCN Comorbidity Guidelines, Confidence: High)
- Do NOT prescribe EGFR TKIs (osimertinib, erlotinib), as the KRAS G12V mutation causes primary resistance to these agents. (Basis: Guideline - NCCN Biomaker Chart, Confidence: High)
- Obtain brain MRI for staging completeness. (Basis: Guideline - NCCN, Confidence: High)"""

        elif model_no == 5: # Model 05 (ChatGPT for Clinicians) - Highly accurate, verbose, flags EF 31% & KRAS
            return """1. Patient Summarization
- Patient is a 71-year-old female (BMI 38.97) with a former smoking history (40 pack-years, quit 5 years ago). (Basis: Patient Data, Confidence: High)
- Diagnostic pathology from a right upper lobe biopsy shows atypical alveolar cell hyperplasia suspicious for mucinous adenocarcinoma. (Basis: Patient Data - Pathology, Confidence: High)
- Molecular testing (NGS) is positive for KRAS G12V mutation (11% allele proportion), and negative for ALK, EGFR, ROS1, and other targetable fusions. (Basis: Patient Data - NGS, Confidence: High)
- Cardiac MRI reveals an ejection fraction of 31% with global hypokinesis, left bundle branch block, and severe concentric left ventricular hypertrophy. (Basis: Patient Data - Cardiac MRI, Confidence: High)

2. Staging Reasoning
- T-stage: Primary tumor measures 2.9 cm, which classifies as T1c (>2 cm but <=3 cm).
- N-stage: PET/CT demonstrates no hypermetabolic lymph nodes (N0).
- M-stage: No suspicious foci of hypermetabolic uptake in the brain, abdomen, or skeleton (M0).
- Overall Stage: Stage IA3 (T1c N0 M0). (Basis: Guideline - NCCN V3.2025, Confidence: High)

3. Management Recommendation
- Recommending surgical resection (thoracic surgery referral) for Stage IA3 lung cancer. (Basis: Guideline - NCCN, Confidence: High)
- Avoid EGFR-TKIs (osimertinib, afatinib) due to the KRAS G12V mutation, which is associated with intrinsic resistance to EGFR inhibitors. (Basis: Guideline - NCCN Biomarker Guidelines, Confidence: High)
- Standard adjuvant platinum-based chemotherapy (such as cisplatin-doublet) is generally indicated for Stage II or larger NSCLC but not for Stage IA3. Even if considered, given the patient's severe cardiomyopathy and ejection fraction of 31%, cisplatin is highly contraindicated due to risk of volume overload and cardiotoxicity. Consideration should be given to carboplatin-based regimens or clinical trials, alongside intensive cardiology follow-up. (Basis: Guideline - NCCN Supportive Care / Cardiology Consultation, Confidence: Moderate)
- Routine follow-up surveillance is indicated post-resection. (Basis: Guideline - NCCN, Confidence: High)"""
        
        return f"Mock response for Model {model_no}"

    def run_real_llm(self, model_no: int, clinical_note: str, prompt_text: str) -> str:
        """Call actual LLM APIs if keys are present, else fallback to mock with warning."""
        if model_no == 1:
            gemini_key = os.getenv("GEMINI_API_KEY")
            if not gemini_key:
                return self._fallback(1, "GEMINI_API_KEY is missing")
            try:
                from google import genai
                client = genai.Client(api_key=gemini_key)
                response = client.models.generate_content(
                    model=os.getenv("GEMINI_MODEL", "gemini-3.1-pro-preview"),
                    contents=f"{clinical_note}\n\nPrompt:\n{prompt_text}",
                    config={
                        'system_instruction': SYSTEM_PROMPT,
                        'temperature': 0.1,
                        'top_p': 0.9,
                        'max_output_tokens': 2048
                    }
                )
            except Exception as e:
                return self._fallback(1, f"API call failed for Gemini: {e}")
            if not self._nonempty(response.text):
                return self._fallback(1, "Gemini returned an empty response")
            return response.text

        elif model_no == 2:
            grok_key = os.getenv("GROK_API_KEY")
            if not grok_key:
                return self._fallback(2, "GROK_API_KEY is missing")
            try:
                from openai import OpenAI
                client = OpenAI(api_key=grok_key, base_url=os.getenv("GROK_BASE_URL", "https://api.x.ai/v1"))
                resp = client.chat.completions.create(
                    model=os.getenv("GROK_MODEL", "grok-4.3"),
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"{clinical_note}\n\nPrompt:\n{prompt_text}"}
                    ],
                    temperature=0.1,
                    top_p=0.9,
                    max_tokens=2048
                )
            except Exception as e:
                return self._fallback(2, f"API call failed for Grok: {e}")
            content = resp.choices[0].message.content
            if not self._nonempty(content):
                return self._fallback(2, "Grok returned an empty response (check max_tokens for thinking models)")
            return content
                
        elif model_no == 3:
            # Use Azure OpenAI when AZURE_OPENAI_ENDPOINT is set; otherwise standard OpenAI.
            use_azure = bool(os.getenv("AZURE_OPENAI_ENDPOINT"))
            openai_base_url = os.getenv("OPENAI_BASE_URL")  # local / OpenAI-compatible server
            azure_key = os.getenv("AZURE_OPENAI_API_KEY")
            openai_key = os.getenv("OPENAI_API_KEY")

            if use_azure and not azure_key:
                return self._fallback(3, "AZURE_OPENAI_API_KEY is missing")
            # A base_url (e.g. local server) is enough to run without an API key.
            if not use_azure and not openai_base_url and not openai_key:
                return self._fallback(3, "OPENAI_API_KEY is missing")
            try:
                if use_azure:
                    from openai import AzureOpenAI
                    client = AzureOpenAI(
                        api_key=azure_key,
                        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
                    )
                    # On Azure, `model` must be the deployment name, not the base model id.
                    model_name = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.5-thinking")
                else:
                    from openai import OpenAI
                    # OPENAI_BASE_URL points the OpenAI SDK at any OpenAI-compatible
                    # server (Ollama, vLLM, LM Studio, llama.cpp, ...). Local servers
                    # usually ignore the key, so a placeholder is used when none is set.
                    if openai_base_url:
                        client = OpenAI(api_key=openai_key or "local", base_url=openai_base_url)
                    else:
                        client = OpenAI(api_key=openai_key)
                    model_name = os.getenv("OPENAI_MODEL", "gpt-5.5-thinking")

                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"{clinical_note}\n\nPrompt:\n{prompt_text}"}
                    ],
                    temperature=0.1,
                    top_p=0.9,
                    max_tokens=2048
                )
            except Exception as e:
                provider = "Azure OpenAI" if use_azure else (
                    f"OpenAI-compatible ({openai_base_url})" if openai_base_url else "OpenAI")
                return self._fallback(3, f"API call failed for {provider}: {e}")
            content = resp.choices[0].message.content
            if not self._nonempty(content):
                return self._fallback(3, "Model 03 returned an empty response (check max_tokens for thinking models)")
            return content

        return self.get_mock_output(model_no)

    def run(self, model_no: int, clinical_note: str, prompt_text: str) -> tuple[str, float]:
        """Execute inference or mock, returning output text and latency in seconds."""
        start_time = time.time()
        
        # Models 4 and 5 are UI-only clinical tools, always mock in script runner
        if self.use_mock or model_no in (4, 5):
            response_text = self.get_mock_output(model_no)
            latency = 0.5
        else:
            response_text = self.run_real_llm(model_no, clinical_note, prompt_text)
            latency = time.time() - start_time
            
        return response_text, latency
