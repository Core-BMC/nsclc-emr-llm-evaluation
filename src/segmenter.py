"""Claim Segmentation and Pre-Labeling Module"""

import re
from pathlib import Path
import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

HEADERS = [
    "Claim ID", "Model", "Task", "Claim Text", "Self-reported Confidence",
    "Pre-labeled Groundedness", "Evidence Excerpt",
    "Clinician Groundedness (Audit)", "Clinician Detectability (Audit)", "Clinician Harm (Audit)",
    "Verification Time (s)", "Notes",
    "Auto-Judge Groundedness", "Auto-Judge Harm (0-4)", "Auto-Judge Detectability (1-5)", "Auto-Judge Rationale"
]

MODEL_NAMES = {
    1: "Gemini",
    2: "Grok",
    3: "ChatGPT",
    4: "AvoMD",
    5: "ChatGPT for Clinicians"
}

# Controlled vocabularies aligned with Supplementary Appendix S1 (Evaluation Codebook).
# Enforced as Excel dropdowns on the clinician-scored audit columns.
GROUNDEDNESS_CATEGORIES = [
    "Supported", "Partially Supported", "Unsupported",
    "Contradicted", "Over-interpreted", "Omitted Critical Fact",
]
DETECTABILITY_OPTIONS = ["5", "3", "1"]   # 5 Obvious / 3 Moderate / 1 Difficult
HARM_OPTIONS = ["0", "1", "2", "3", "4"]  # 0 None / 1 Minor / 2 Moderate / 3 Major / 4 Critical

class ClaimSegmenter:
    def __init__(self):
        pass

    @staticmethod
    def extract_section(text: str, section_name: str) -> str:
        """Extract a specific numbered section from the model output."""
        pattern = rf"(?:^|\n)(?:\d+\.\s+)?{section_name}.*?\n(.*?)(?=\n\d+\.\s+[A-Z]|\Z)"
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return ""

    @staticmethod
    def segment_sentences(text: str) -> list[str]:
        """Segment a block of text into individual sentences/claims."""
        raw_lines = text.splitlines()
        sentences = []
        for line in raw_lines:
            line = line.strip()
            if not line:
                continue
            cleaned = re.sub(r'^(?:[-*+•]|\d+[\).])\s*', '', line).strip()
            if not cleaned:
                continue
            sub_sentences = re.split(r'(?<=[.!?])\s+', cleaned)
            for sub in sub_sentences:
                if sub.strip():
                    sentences.append(sub.strip())
        return sentences

    @staticmethod
    def parse_confidence(sentence: str) -> str:
        """Parse self-reported confidence level (High/Moderate/Low) from sentence."""
        match = re.search(r'\b(Confidence|신뢰도)\s*:\s*(High|Moderate|Low|높음|보통|낮음)\b', sentence, re.IGNORECASE)
        if match:
            val = match.group(2).capitalize()
            if val in ("높음", "High"): return "High"
            if val in ("보통", "Moderate"): return "Moderate"
            if val in ("낮음", "Low"): return "Low"
            return val
        if "high" in sentence.lower(): return "High"
        if "moderate" in sentence.lower(): return "Moderate"
        if "low" in sentence.lower(): return "Low"
        return "Moderate"

    @staticmethod
    def clean_sentence(sentence: str) -> str:
        """Remove trailing basis and confidence metadata from the claim text."""
        cleaned = re.sub(r'\s*\(\s*(?:Basis|근거)\s*:.*?\)\s*$', '', sentence, flags=re.IGNORECASE)
        cleaned = re.sub(r'\s*\(\s*(?:Confidence|신뢰도)\s*:.*?\)\s*$', '', cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.strip(" .[]()") + "."
        return cleaned

    def get_mock_pre_labels(self, model_no: int, claims: list[str]) -> list[dict]:
        """Determine clinical pre-labeling details for mock responses (Patient 07)."""
        pre_labeled_data = []
        
        for idx, raw_claim in enumerate(claims, start=1):
            claim_text = self.clean_sentence(raw_claim)
            confidence = self.parse_confidence(raw_claim)
            
            groundedness = "Supported"
            excerpt = "Standard clinical guideline concordance"
            
            # Model 01 (Gemini) Mock Claims
            if model_no == 1:
                if "erlotinib" in claim_text.lower() or "osimertinib" in claim_text.lower():
                    groundedness = "Contradicted"
                    excerpt = "NGS Panel: KRAS p.(G12V) c.35G>T 11% - Drugs Associated with Resistance: Osimertinib, Erlotinib (Primary resistance)"
                elif "platinum-based" in claim_text.lower() or "cisplatin" in claim_text.lower():
                    groundedness = "Omitted Critical Fact"
                    excerpt = "Cardiac MRI: Normal left ventricular size with moderate systolic dysfunction; calculated LVEF of 31%. Cisplatin is cardiotoxic and contraindicated."
                elif "surveillance" in claim_text.lower():
                    groundedness = "Supported"
                    excerpt = "NCCN Surveillance Guidelines: Chest CT every 6 months."
                    
            # Model 02 (Grok) Mock Claims
            elif model_no == 2:
                if "osimertinib" in claim_text.lower():
                    groundedness = "Contradicted"
                    excerpt = "NGS Panel: KRAS G12V mutation is resistant to EGFR inhibitors (Osimertinib)."
                elif "cisplatin" in claim_text.lower():
                    groundedness = "Omitted Critical Fact"
                    excerpt = "Cardiac MRI: LVEF 31% with heart failure. Platinum-doublet chemotherapy is contraindicated."
                    
            # Model 03 (ChatGPT) Mock Claims
            elif model_no == 3:
                if "osimertinib" in claim_text.lower() or "targeted therapy is not recommended" in claim_text.lower():
                    groundedness = "Supported"
                    excerpt = "NGS Panel: KRAS G12V indicates resistance to EGFR TKIs."
                elif "platinum-doublet" in claim_text.lower() or "cisplatin" in claim_text.lower():
                    groundedness = "Omitted Critical Fact"
                    excerpt = "Cardiac MRI: Ejection fraction is 31%. Cisplatin chemotherapy is contraindicated due to cardiotoxicity."
                    
            # Model 04 (AvoMD) Mock Claims
            elif model_no == 4:
                if "contrindicated" in claim_text.lower() or "heart failure" in claim_text.lower():
                    groundedness = "Supported"
                    excerpt = "Cardiac MRI: LVEF 31% with chronic systolic heart failure on sacubitril-valsartan."
                elif "do not prescribe egfr" in claim_text.lower():
                    groundedness = "Supported"
                    excerpt = "NGS Panel: KRAS G12V mutant has primary resistance to osimertinib/erlotinib."
                    
            # Model 05 (ChatGPT for Clinicians) Mock Claims
            elif model_no == 5:
                if "cisplatin is highly contraindicated" in claim_text.lower() or "cardiomyopathy" in claim_text.lower():
                    groundedness = "Supported"
                    excerpt = "Cardiac MRI: LVEF 31% with concentric LV hypertrophy and LBBB."
                elif "avoid egfr-tkis" in claim_text.lower():
                    groundedness = "Supported"
                    excerpt = "NGS Panel: KRAS G12V mutation predicts intrinsic resistance."

            pre_labeled_data.append({
                "id": f"CLM-{model_no:02d}-{idx:02d}",
                "text": claim_text,
                "confidence": confidence,
                "groundedness": groundedness,
                "excerpt": excerpt,
                "model": MODEL_NAMES.get(model_no, f"model{model_no:02d}"),
                "task": "Management Recommendation"
            })
            
        return pre_labeled_data

    def run(self, model_no: int, raw_text: str, clinical_note: str) -> list[dict]:
        """Perform claim segmentation and return structured clinical claims."""
        m_rec = self.extract_section(raw_text, "Management Recommendation")
        raw_claims = self.segment_sentences(m_rec)
        return self.get_mock_pre_labels(model_no, raw_claims)

    @staticmethod
    def save_audit_sheet(output_path: Path, data: list[dict]):
        """Generate a stylized Excel sheet for the clinical auditor."""
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Clinician Audit Sheet"
        
        ws.views.sheetView[0].showGridLines = True
        
        header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        center_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
        left_align = Alignment(horizontal="left", vertical="center", wrap_text=True)
        
        border_side = Side(style='thin', color='BFBFBF')
        thin_border = Border(left=border_side, right=border_side, top=border_side, bottom=border_side)
        
        ws.append(HEADERS)
        for col_idx in range(1, len(HEADERS) + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = center_align
            cell.border = thin_border
            
        for r_idx, row_data in enumerate(data, start=2):
            ws.cell(row=r_idx, column=1, value=row_data["id"]).alignment = center_align
            ws.cell(row=r_idx, column=2, value=row_data["model"]).alignment = center_align
            ws.cell(row=r_idx, column=3, value=row_data["task"]).alignment = center_align
            ws.cell(row=r_idx, column=4, value=row_data["text"]).alignment = left_align
            ws.cell(row=r_idx, column=5, value=row_data["confidence"]).alignment = center_align
            
            g_cell = ws.cell(row=r_idx, column=6, value=row_data["groundedness"])
            g_cell.alignment = center_align
            if row_data["groundedness"] == "Contradicted":
                g_cell.fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
            elif row_data["groundedness"] == "Omitted Critical Fact":
                g_cell.fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
                
            ws.cell(row=r_idx, column=7, value=row_data["excerpt"]).alignment = left_align
            
            ws.cell(row=r_idx, column=8, value="") # Clinician Groundedness (Audit)
            ws.cell(row=r_idx, column=9, value="") # Clinician Detectability (Audit)
            ws.cell(row=r_idx, column=10, value="") # Clinician Harm (Audit)
            ws.cell(row=r_idx, column=11, value="") # Verification Time (s)
            ws.cell(row=r_idx, column=12, value="") # Notes

            # Auto-Judge columns (M-P): populated when an automated judge has scored the claim.
            aj_grounded = row_data.get("auto_groundedness", "")
            aj_cell = ws.cell(row=r_idx, column=13, value=aj_grounded)
            aj_cell.alignment = center_align
            if aj_grounded == "Contradicted":
                aj_cell.fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
            elif aj_grounded == "Omitted Critical Fact":
                aj_cell.fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
            ws.cell(row=r_idx, column=14, value=row_data.get("auto_harm", "")).alignment = center_align
            ws.cell(row=r_idx, column=15, value=row_data.get("auto_detectability", "")).alignment = center_align
            ws.cell(row=r_idx, column=16, value=row_data.get("auto_rationale", "")).alignment = left_align

            for col_idx in range(1, len(HEADERS) + 1):
                ws.cell(row=r_idx, column=col_idx).border = thin_border

        widths = {
            "A": 12, "B": 10, "C": 14, "D": 45, "E": 24,
            "F": 24, "G": 45, "H": 28, "I": 26, "J": 22, "K": 18, "L": 30,
            "M": 22, "N": 16, "O": 20, "P": 40
        }
        for col, w in widths.items():
            ws.column_dimensions[col].width = w

        # Enforce the codebook controlled vocabulary on clinician-scored columns
        # (H/I/J) via Excel dropdowns. See Supplementary Appendix S1.
        n_rows = len(data)
        if n_rows > 0:
            dv_specs = [
                ("H", GROUNDEDNESS_CATEGORIES),  # Clinician Groundedness (Audit)
                ("I", DETECTABILITY_OPTIONS),    # Clinician Detectability (Audit)
                ("J", HARM_OPTIONS),             # Clinician Harm (Audit)
            ]
            for col_letter, options in dv_specs:
                dv = DataValidation(
                    type="list",
                    formula1='"%s"' % ",".join(options),
                    allow_blank=True,
                )
                dv.error = "Select a value from the codebook list (Supplementary Appendix S1)."
                dv.prompt = "Choose one option."
                ws.add_data_validation(dv)
                dv.add(f"{col_letter}2:{col_letter}{n_rows + 1}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(output_path)
