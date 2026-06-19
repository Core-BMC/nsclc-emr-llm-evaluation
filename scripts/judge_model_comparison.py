"""Judge-model comparison harness.

Runs the SAME set of segmented management claims through the auto-judge with
several JUDGE_MODEL choices and reports, per claim, each judge's
groundedness / harm / detectability plus whether the verdict was a real LLM
verdict or a heuristic fallback. Lets us pick the most reliable judge model.

Inference arms are NOT re-run; claims are segmented from existing
outputs/raw_responses/*.txt so every judge sees identical inputs.

Usage (from deploy-github/):
  OPENAI_BASE_URL=http://192.168.44.197:11434/v1 \
  uv run --active python scripts/judge_model_comparison.py
"""
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.segmenter import ClaimSegmenter  # noqa: E402
from src.judge import ClaimJudge, GROUNDEDNESS_LABELS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "outputs" / "raw_responses"
NOTE_PATH = ROOT / "outputs" / "simulated_sample_preprocessed.txt"
OUT_DIR = ROOT / "outputs" / "judge_comparison"

# gpt-oss:20b kept first as the documented baseline; rest are the new candidates.
# reasoning: None -> let the model think with a generous token budget (works for
#   gpt-oss / qwen3). "none" -> disable thinking (gemma4 otherwise runs away with
#   17k+ chars of reasoning and never emits the JSON).
JUDGE_MODELS = [
    {"model": "gpt-oss:20b", "reasoning": None, "max_tokens": 2048},
    {"model": "qwen3:30b-a3b", "reasoning": None, "max_tokens": 2048},
    {"model": "gemma4:12b-it-qat", "reasoning": "none", "max_tokens": 512},
    {"model": "qwen3.6:27b", "reasoning": None, "max_tokens": 2048},
]
MODEL_NAMES = [m["model"] for m in JUDGE_MODELS]

HEURISTIC_RATIONALE = "Heuristic fallback (no LLM judge available)."


def load_claims():
    """Segment management claims from every existing raw response (arms 1-5)."""
    seg = ClaimSegmenter()
    note = NOTE_PATH.read_text(encoding="utf-8")
    claims = []
    for arm in range(1, 6):
        raw_path = RAW_DIR / f"simulated_sample_model{arm:02d}.txt"
        if not raw_path.exists():
            print(f"  [skip] {raw_path.name} missing", flush=True)
            continue
        raw = raw_path.read_text(encoding="utf-8")
        arm_claims = seg.run(arm, raw, note)
        print(f"  arm {arm}: {len(arm_claims)} management claim(s)", flush=True)
        claims.extend(arm_claims)
    return claims, note


def judge_with_model(cfg, claims, note):
    """Judge every claim with one model. Returns dict id -> verdict(+_fallback,_latency)."""
    model = cfg["model"]
    os.environ["JUDGE_MODEL"] = model
    os.environ["JUDGE_MAX_TOKENS"] = str(cfg["max_tokens"])
    if cfg["reasoning"]:
        os.environ["JUDGE_REASONING_EFFORT"] = cfg["reasoning"]
    else:
        os.environ.pop("JUDGE_REASONING_EFFORT", None)
    # no_fallback=True so a failed/empty/unparseable verdict raises instead of
    # silently becoming a heuristic -> we can label it explicitly.
    judge = ClaimJudge(use_mock=False, no_fallback=True)
    if judge.client is None:
        raise SystemExit("No LLM endpoint configured (set OPENAI_BASE_URL).")
    results = {}
    for c in claims:
        t0 = time.time()
        try:
            v = judge.judge_claim(c, note)
            v["_fallback"] = False
        except Exception as e:  # parse/empty/API failure
            v = {"groundedness": "", "harm": "", "detectability": "",
                 "rationale": str(e)[:140], "_fallback": True}
        v["_latency"] = round(time.time() - t0, 1)
        results[c["id"]] = v
        flag = "FALLBACK" if v["_fallback"] else "ok"
        print(f"    [{model}] {c['id']} {flag} "
              f"g={v['groundedness']} h={v['harm']} d={v['detectability']} "
              f"({v['_latency']}s)", flush=True)
    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1] Segmenting claims from existing raw responses...", flush=True)
    claims, note = load_claims()
    print(f"    total {len(claims)} claims to judge x {len(JUDGE_MODELS)} models\n", flush=True)

    per_model = {}
    for cfg in JUDGE_MODELS:
        model = cfg["model"]
        re_tag = cfg["reasoning"] or "default-think"
        print(f"[judge] === {model} (reasoning={re_tag}, max_tokens={cfg['max_tokens']}) ===", flush=True)
        t0 = time.time()
        per_model[model] = judge_with_model(cfg, claims, note)
        fb = sum(1 for v in per_model[model].values() if v["_fallback"])
        print(f"    -> done in {time.time()-t0:.0f}s, fallbacks={fb}/{len(claims)}\n", flush=True)

    # --- wide comparison CSV ---
    csv_path = OUT_DIR / "judge_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["claim_id", "arm", "claim_text", "pre_groundedness"]
        for m in MODEL_NAMES:
            header += [f"{m}|grounded", f"{m}|harm", f"{m}|detect", f"{m}|fallback"]
        w.writerow(header)
        for c in claims:
            row = [c["id"], c.get("model", ""), c["text"][:160].replace("\n", " "),
                   c.get("groundedness", "")]
            for m in MODEL_NAMES:
                v = per_model[m][c["id"]]
                row += [v["groundedness"], v["harm"], v["detectability"],
                        "Y" if v["_fallback"] else ""]
            w.writerow(row)
    print(f"[2] Comparison CSV -> {csv_path}", flush=True)

    # --- summary: fallbacks + harm-score agreement vs baseline ---
    print("\n=== SUMMARY ===", flush=True)
    baseline = MODEL_NAMES[0]
    for m in MODEL_NAMES:
        vals = per_model[m]
        fb = sum(1 for v in vals.values() if v["_fallback"])
        real = [v for v in vals.values() if not v["_fallback"]]
        avg_lat = round(sum(v["_latency"] for v in vals.values()) / max(1, len(vals)), 1)
        # agreement on harm score vs baseline (only where both real)
        agree = tot = 0
        for cid, v in vals.items():
            bv = baseline and per_model[baseline].get(cid)
            if v["_fallback"] or not bv or bv["_fallback"]:
                continue
            tot += 1
            if v["harm"] == bv["harm"]:
                agree += 1
        agr = f"{agree}/{tot}" if tot else "n/a"
        tag = " (baseline)" if m == baseline else ""
        print(f"  {m:<20}{tag} fallback={fb}/{len(vals)} "
              f"real={len(real)} avg_latency={avg_lat}s harm-agree-vs-baseline={agr}",
              flush=True)
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
