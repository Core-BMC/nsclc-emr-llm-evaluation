#!/usr/bin/env python3
"""Unified CLI for Clinical RWD Processing and Evaluation Framework

Usage:
  python main.py preprocess --input data/simulated_sample.txt --output outputs/simulated_sample_preprocessed.txt --anchor-date 5/6/3074
  python main.py run-llm --input outputs/simulated_sample_preprocessed.txt --prompt prompts/prompt.txt --output-dir outputs/raw_responses/ --model 3
  python main.py segment --input outputs/raw_responses/simulated_sample_model03.txt --ehr outputs/simulated_sample_preprocessed.txt --output-xlsx outputs/audit_sheets/simulated_sample_model03_audit.xlsx --model 3
  python main.py visualize --input ../outputs/simulated_master_sheet.xlsx --output-dir outputs/figures/
  python main.py pipeline --input-ehr data/simulated_sample.txt --prompt prompts/prompt.txt --anchor-date 5/6/3074 --output-dir outputs/
"""

import argparse
import datetime
import os
import re
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()


def figure_tag(label: str | None = None) -> str:
    """Build a '{model}_{datetime}' tag for figure filenames to prevent overwrite.

    The model defaults to the judge/LLM model driving the run; a timestamp
    (down to the second) guarantees uniqueness across same-day reruns.
    """
    if not label:
        label = (os.getenv("JUDGE_MODEL") or os.getenv("OPENAI_MODEL")
                 or os.getenv("AZURE_OPENAI_DEPLOYMENT") or "run")
    label = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-") or "run"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{label}_{stamp}"

# Add project root to sys.path just in case
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.parser import EHRParser
from src.runner import LLMRunner
from src.segmenter import ClaimSegmenter
from src.judge import ClaimJudge
from src.visualizer import TrustMapVisualizer

def handle_preprocess(args):
    parser = EHRParser(anchor_date_str=args.anchor_date)
    parser.preprocess_file(Path(args.input), Path(args.output))
    print(f"EHR preprocessed successfully. Output written to {args.output}")

def handle_run_llm(args):
    runner = LLMRunner(use_mock=args.mock, no_fallback=args.no_fallback)
    clinical_note = Path(args.input).read_text(encoding='utf-8')
    prompt_text = Path(args.prompt).read_text(encoding='utf-8')
    
    response_text, latency = runner.run(args.model, clinical_note, prompt_text)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"simulated_sample_model{args.model:02d}.txt"
    output_file.write_text(response_text, encoding='utf-8')
    
    print(f"Model {args.model:02d} response saved to {output_file} (Latency: {latency:.2f}s)")

def handle_segment(args):
    segmenter = ClaimSegmenter()
    raw_text = Path(args.input).read_text(encoding='utf-8')
    clinical_note = Path(args.ehr).read_text(encoding='utf-8')
    
    claims = segmenter.run(args.model, raw_text, clinical_note)

    if args.auto_judge:
        judge = ClaimJudge(use_mock=args.mock, no_fallback=args.no_fallback)
        claims = judge.judge_claims(claims, clinical_note)

    output_path = Path(args.output_xlsx)
    segmenter.save_audit_sheet(output_path, claims)
    judged = " (auto-judged)" if args.auto_judge else ""
    print(f"Excel clinician audit sheet saved to {output_path} (Claims count: {len(claims)}){judged}")

def handle_visualize(args):
    audit_dir = Path(args.audit_dir) if args.audit_dir else None
    run_tag = figure_tag(args.label)
    visualizer = TrustMapVisualizer(Path(args.input), Path(args.output_dir), audit_dir=audit_dir, run_tag=run_tag)
    metrics = visualizer.run()

    print("\n--- Summary Statistics ---")
    print(f"Total evaluated records: {metrics['total_records']}")
    if "staging_accuracy" in metrics:
        print(f"Overall Staging Accuracy: {metrics['staging_accuracy']:.2f}%")
    if "summarization_rate" in metrics:
        print(f"Patient Summarization Info Extraction Rate: {metrics['summarization_rate']:.2f}%")
    print(f"Inter-rater Cohen's Kappa (Staging): {metrics['kappa']:.3f}")
    print(f"Management arms scored (heatmap/bubble): {metrics.get('management_models_scored', 0)}/5")
    print(f"Figures saved in: {args.output_dir} (tag: {run_tag})")

def handle_pipeline(args):
    print("=== Launching End-to-End Clinical CDS Evaluation Pipeline ===")
    out_dir = Path(args.output_dir)
    
    # 1. Preprocess
    preprocessed_path = out_dir / "simulated_sample_preprocessed.txt"
    print(f"[Step 1] Preprocessing EMR note: {args.input_ehr}")
    parser = EHRParser(anchor_date_str=args.anchor_date)
    parser.preprocess_file(Path(args.input_ehr), preprocessed_path)
    
    # 2. Run LLM & Segment for all 5 models
    judge_note = " + auto-judge" if args.auto_judge else ""
    print(f"[Step 2] Executing inference & claim segmentation{judge_note} for 5 models...")
    runner = LLMRunner(use_mock=args.mock, no_fallback=args.no_fallback)
    segmenter = ClaimSegmenter()
    judge = ClaimJudge(use_mock=args.mock, no_fallback=args.no_fallback) if args.auto_judge else None

    clinical_note = preprocessed_path.read_text(encoding='utf-8')
    prompt_text = Path(args.prompt).read_text(encoding='utf-8')

    for m in range(1, 6):
        # Inference
        response_text, latency = runner.run(m, clinical_note, prompt_text)
        resp_path = out_dir / "raw_responses" / f"simulated_sample_model{m:02d}.txt"
        resp_path.parent.mkdir(parents=True, exist_ok=True)
        resp_path.write_text(response_text, encoding='utf-8')

        # Segment (+ optional automated judging of management claims)
        claims = segmenter.run(m, response_text, clinical_note)
        if judge is not None:
            claims = judge.judge_claims(claims, clinical_note)
        audit_path = out_dir / "audit_sheets" / f"simulated_sample_model{m:02d}_audit.xlsx"
        segmenter.save_audit_sheet(audit_path, claims)
        print(f"  - Model {m:02d} completed. Excel sheet: {audit_path}")

    print("\n[Step 3] Running statistical aggregation & trust map rendering...")
    # 3. Visualize: summarization/staging from the master sheet (simulated if present),
    #    management heatmap row + bubble from the (judged) audit sheets.
    master_path = Path("../outputs/simulated_master_sheet.xlsx")
    if not master_path.exists():
        master_path = Path("../Result_ESMO_Master_Sheet(2).xlsx")

    if master_path.exists():
        run_tag = figure_tag(args.label)
        visualizer = TrustMapVisualizer(master_path, out_dir / "figures", audit_dir=out_dir / "audit_sheets", run_tag=run_tag)
        metrics = visualizer.run()
        print(f"  - Staging Accuracy: {metrics.get('staging_accuracy', 0.0):.2f}%")
        print(f"  - Summarization Rate: {metrics.get('summarization_rate', 0.0):.2f}%")
        print(f"  - Cohen's Kappa: {metrics.get('kappa', 0.0):.3f}")
        print(f"  - Management arms scored: {metrics.get('management_models_scored', 0)}/5")
        print(f"  - Figures tag: {run_tag}")
        if not args.auto_judge and metrics.get('management_models_scored', 0) == 0:
            print("    (Management row shown as N/A — re-run with --auto-judge or fill clinician audit columns.)")
    else:
        print("  - Warning: simulated_master_sheet.xlsx not found. Skipping statistical plots.")
        
    print("\n=== Pipeline Completed Successfully! ===")

def main():
    parser = argparse.ArgumentParser(description="Clinical Decision-Making Using LLMs Framework CLI")
    subparsers = parser.add_subparsers(dest="command", required=True, help="Sub-command to run")
    
    # Preprocess Subparser
    parser_prep = subparsers.add_parser("preprocess", help="Preprocess unstructured EHR notes")
    parser_prep.add_argument("--input", required=True, help="Path to raw EHR (.txt)")
    parser_prep.add_argument("--output", required=True, help="Path to save preprocessed output (.txt)")
    parser_prep.add_argument("--anchor-date", help="Day 0 date (e.g. 5/6/3074) for relative formatting & masking")
    
    # Run LLM Subparser
    parser_llm = subparsers.add_parser("run-llm", help="Run prompting over evaluated models")
    parser_llm.add_argument("--input", required=True, help="Path to preprocessed clinical note (.txt)")
    parser_llm.add_argument("--prompt", required=True, help="Path to prompt template (.txt)")
    parser_llm.add_argument("--output-dir", required=True, help="Directory to save raw text outputs")
    parser_llm.add_argument("--model", type=int, choices=[1, 2, 3, 4, 5], required=True, help="Model arm number (1-5)")
    parser_llm.add_argument("--mock", action="store_true", help="Force mock clinical response generation")
    parser_llm.add_argument("--no-fallback", action="store_true", help="Error out instead of silently using mock when the API fails or returns empty")
    
    # Segment Subparser
    parser_seg = subparsers.add_parser("segment", help="Segment claims & pre-label groundedness")
    parser_seg.add_argument("--input", required=True, help="Path to raw model response (.txt)")
    parser_seg.add_argument("--ehr", required=True, help="Path to preprocessed EHR note (.txt)")
    parser_seg.add_argument("--output-xlsx", required=True, help="Path to save Excel clinician audit sheet (.xlsx)")
    parser_seg.add_argument("--model", type=int, choices=[1, 2, 3, 4, 5], required=True, help="Model arm number (1-5)")
    parser_seg.add_argument("--auto-judge", action="store_true", help="Auto-score management claims (groundedness/harm/detectability) via an LLM judge")
    parser_seg.add_argument("--mock", action="store_true", help="Force heuristic mock scoring for the auto-judge")
    parser_seg.add_argument("--no-fallback", action="store_true", help="Error out instead of silently using heuristic when the judge API fails")

    # Visualize Subparser
    parser_viz = subparsers.add_parser("visualize", help="Aggregate data & render Trust Map Figures")
    parser_viz.add_argument("--input", required=True, help="Path to master Excel spreadsheet (.xlsx)")
    parser_viz.add_argument("--output-dir", required=True, help="Directory to save Heatmap and Bubble Plot figures")
    parser_viz.add_argument("--audit-dir", help="Directory of *_audit.xlsx sheets to aggregate management grades from")
    parser_viz.add_argument("--label", help="Figure filename tag (default: judge/model name); a timestamp is always appended")
    
    # End-to-End Pipeline Subparser
    parser_pipe = subparsers.add_parser("pipeline", help="Run entire end-to-end evaluation pipeline")
    parser_pipe.add_argument("--input-ehr", required=True, help="Path to raw EMR patient note (.txt)")
    parser_pipe.add_argument("--prompt", required=True, help="Path to prompt template (.txt)")
    parser_pipe.add_argument("--anchor-date", required=True, help="Day 0 decision date for relative date alignment")
    parser_pipe.add_argument("--output-dir", required=True, help="Output directory to save all files")
    parser_pipe.add_argument("--mock", action="store_true", help="Force mock responses for all models (disables live API calls)")
    parser_pipe.add_argument("--auto-judge", action="store_true", help="Auto-score management claims via an LLM judge so the heatmap/bubble are populated")
    parser_pipe.add_argument("--no-fallback", action="store_true", help="Error out instead of silently using mock/heuristic when an API fails or returns empty")
    parser_pipe.add_argument("--label", help="Figure filename tag (default: judge/model name); a timestamp is always appended")
    
    args = parser.parse_args()
    
    commands = {
        "preprocess": handle_preprocess,
        "run-llm": handle_run_llm,
        "segment": handle_segment,
        "visualize": handle_visualize,
        "pipeline": handle_pipeline
    }
    
    commands[args.command](args)

if __name__ == "__main__":
    main()
