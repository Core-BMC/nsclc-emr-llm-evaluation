"""Diagnose why gemma4:12b-it-qat falls back as a judge.

Sends the EXACT judge prompt (system + user) for one real claim to gemma4 under
three settings and prints raw `content`, `reasoning` length, finish_reason, and
whether the verdict JSON parses.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from openai import OpenAI
from src.segmenter import ClaimSegmenter
from src.judge import ClaimJudge, JUDGE_SYSTEM

ROOT = Path(__file__).resolve().parent.parent
note = (ROOT / "outputs" / "simulated_sample_preprocessed.txt").read_text(encoding="utf-8")
raw = (ROOT / "outputs" / "raw_responses" / "simulated_sample_model03.txt").read_text(encoding="utf-8")

claims = ClaimSegmenter().run(3, raw, note)
claim = claims[0]
prompt = ClaimJudge(use_mock=True)._build_prompt(claim["text"], note)
print(f"CLAIM: {claim['text'][:120]}\n")

client = OpenAI(api_key="local", base_url=os.environ["OPENAI_BASE_URL"])
MODEL = "gemma4:12b-it-qat"

settings = [
    {"label": "A: no-reasoning, 2048", "max_tokens": 2048, "extra": {}},
    {"label": "B: reasoning=medium, 2048", "max_tokens": 2048, "extra": {"reasoning_effort": "medium"}},
    {"label": "C: reasoning=medium, 4096", "max_tokens": 4096, "extra": {"reasoning_effort": "medium"}},
    {"label": "D: reasoning=low, 4096", "max_tokens": 4096, "extra": {"reasoning_effort": "low"}},
]

for s in settings:
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": JUDGE_SYSTEM},
                      {"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=s["max_tokens"],
            **s["extra"],
        )
        msg = resp.choices[0].message
        content = msg.content or ""
        reasoning = getattr(msg, "reasoning", None) or ""
        fr = resp.choices[0].finish_reason
        parsed = ClaimJudge._parse(content)
        print(f"--- {s['label']} ---")
        print(f"  finish_reason={fr}  reasoning_len={len(reasoning)}  content_len={len(content)}")
        print(f"  parses={'YES' if parsed else 'NO'}  -> {parsed}")
        print(f"  content[:300]={content[:300]!r}\n")
    except Exception as e:
        print(f"--- {s['label']} --- ERROR: {e}\n")
