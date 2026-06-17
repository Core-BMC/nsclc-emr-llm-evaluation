"""EHR Parsing and Preprocessing Module"""

from datetime import datetime
import re
from pathlib import Path

# Common PHI patterns
PHONE_PATTERN = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b|\b\[PHONE\]\b')
SSN_PATTERN = re.compile(r'\b\d{6}-\d{7}\b|\b\d{3}-\d{2}-\d{4}\b')
MD_PATTERN = re.compile(r'\b[A-Za-z]+(?:\s+[A-Za-z]+)*,\s*MD\b|\b[A-Za-z]+\s+MD\b|\b[가-힣]{2,4}\s*(?:의사|교수|전문의)\b')

class EHRParser:
    def __init__(self, anchor_date_str: str | None = None):
        self.anchor_date = None
        if anchor_date_str:
            self.anchor_date = self.parse_date_robust(anchor_date_str)
            if not self.anchor_date:
                print(f"Warning: Could not parse anchor date '{anchor_date_str}'. Skipping temporal alignment.")

    @staticmethod
    def parse_date_robust(date_str: str) -> datetime.date | None:
        """Parse date from string supporting various formats and future/past centuries."""
        date_str = date_str.strip()
        # Try common formats
        for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y", "%d/%m/%Y"):
            try:
                dt = datetime.strptime(date_str, fmt).date()
                # Handle 2-digit years in the 3000s context of the dataset
                if len(date_str.split('/')[-1]) == 2 or len(date_str.split('-')[0]) == 2:
                    if dt.year < 100:
                        dt = dt.replace(year=3000 + dt.year)
                    elif 2000 <= dt.year <= 2099:
                        dt = dt.replace(year=3000 + (dt.year % 100))
                return dt
            except ValueError:
                continue
        return None

    @staticmethod
    def extract_block_date(header_text: str) -> datetime.date | None:
        """Extract date from note block header, e.g. 'CT Chest (3/7/3074, 60 days ago)'"""
        match = re.search(r'\b(\d{1,2}/\d{1,2}/\d{2,4})\b|\b(\d{4}-\d{2}-\d{2})\b', header_text)
        if match:
            date_str = match.group(1) or match.group(2)
            return EHRParser.parse_date_robust(date_str)
        return None

    def convert_dates_to_relative(self, text: str) -> str:
        """Find all absolute dates in text and replace them with relative 'Day X' offsets."""
        if not self.anchor_date:
            return text
            
        date_regex = re.compile(r'\b(\d{1,2})/(\d{1,2})/(\d{4})\b|\b(\d{4})-(\d{2})-(\d{2})\b')
        
        def replace_date(match):
            date_str = match.group(0)
            dt = self.parse_date_robust(date_str)
            if dt:
                delta_days = (dt - self.anchor_date).days
                if delta_days == 0:
                    return "Day 0"
                elif delta_days > 0:
                    return f"Day +{delta_days}"
                else:
                    return f"Day {delta_days}"
            return date_str

        return date_regex.sub(replace_date, text)

    @staticmethod
    def deidentify_text(text: str) -> str:
        """Scrub PHI such as phone numbers, SSNs, and physician names."""
        text = PHONE_PATTERN.sub('[PHONE]', text)
        text = SSN_PATTERN.sub('[ID]', text)
        text = MD_PATTERN.sub('[PROVIDER]', text)
        return text

    def preprocess(self, content: str) -> str:
        """Parse, de-identify, temporally align, and mask unstructured EMR content."""
        blocks = content.split('####')
        processed_blocks = []
        
        if blocks[0].strip():
            processed_blocks.append(self.deidentify_text(blocks[0]))
            
        for block in blocks[1:]:
            lines = block.splitlines()
            if not lines:
                continue
            header = lines[0]
            block_date = self.extract_block_date(header)
            
            # Filter out blocks dated after the anchor date (leakage prevention)
            if self.anchor_date and block_date:
                if block_date > self.anchor_date:
                    continue
                    
            block_body = '\n'.join(lines[1:])
            
            # Mask Plan/Assessment if this is the anchor note (Day 0 consult note)
            if self.anchor_date and block_date == self.anchor_date:
                plan_match = re.search(r'\b(Plan|PLAN|치료 계획|치료 방침)\s*:', block_body)
                if plan_match:
                    split_idx = plan_match.start()
                    block_body = block_body[:split_idx] + "Plan: [PLAN MASKED FOR CLINICAL DECISION-SUPPORT EVALUATION]\n"
                    
            block_header = self.deidentify_text(header)
            block_body = self.deidentify_text(block_body)
            
            if self.anchor_date:
                block_header = self.convert_dates_to_relative(block_header)
                block_body = self.convert_dates_to_relative(block_body)
                
            processed_blocks.append(f"#### {block_header}\n{block_body}")
            
        return '\n\n'.join(processed_blocks)

    def preprocess_file(self, input_path: Path, output_path: Path):
        """Preprocess clinical note file and write result to output path."""
        content = input_path.read_text(encoding='utf-8', errors='replace')
        preprocessed = self.preprocess(content)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(preprocessed, encoding='utf-8')
