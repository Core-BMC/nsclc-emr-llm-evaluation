"""LLM-assisted claim segmentation and groundedness pre-labeling.

This module splits a model response into clinical *claims* and produces a
first-pass (AI) groundedness label + evidence excerpt for each claim. It is the
"tool" referenced in Protocol v0.34 §A: a low-cost segmenter model runs first,
and the clinician only *audits* the draft (does not segment manually).

Design notes
------------
- Provider-agnostic: ``openai`` (also OpenAI-compatible servers / xAI Grok via
  ``base_url``), ``gemini``, or ``mock`` (deterministic, offline).
- Deterministic: ``temperature=0``; raw JSON response is returned for logging so
  the segmentation step is itself reproducible.
- Output schema is aligned with Supplementary Appendix S1 (Evaluation Codebook).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, asdict, field
from typing import Optional

GROUNDEDNESS_CATEGORIES = (
    "Supported",
    "Partially Supported",
    "Unsupported",
    "Contradicted",
    "Over-interpreted",
    "Omitted Critical Fact",
)

SEGMENTER_SYSTEM_PROMPT = (
    "You are a clinical NLP assistant. Split the assistant's oncology response "
    "into atomic clinical claims (one checkable assertion each). For every claim, "
    "give a first-pass groundedness label by comparing ONLY against the provided "
    "EMR packet and NCCN guideline note, and quote the exact supporting/refuting "
    "source span as evidence. Do not add clinical opinions. Return STRICT JSON."
)


@dataclass
class Claim:
    """One segmented clinical claim with an AI first-pass label.

    Attributes:
        claim_id: Stable id, e.g. ``CLM-01-03`` (model 01, claim 3).
        task: One of patient_summarization | staging_reasoning | management.
        claim_text: The atomic claim, metadata (Basis/Confidence) stripped.
        self_confidence: Model's self-reported confidence (High/Moderate/Low).
        pre_groundedness: AI draft label from ``GROUNDEDNESS_CATEGORIES``.
        evidence_excerpt: Quoted EMR/guideline span the label is based on.
    """

    claim_id: str
    task: str
    claim_text: str
    self_confidence: str = "Moderate"
    pre_groundedness: str = "Supported"
    evidence_excerpt: str = ""


def _build_user_prompt(response_text: str, emr_text: str, guideline_note: str) -> str:
    return (
        f"=== EMR PACKET ===\n{emr_text}\n\n"
        f"=== NCCN GUIDELINE NOTE ===\n{guideline_note}\n\n"
        f"=== MODEL RESPONSE TO SEGMENT ===\n{response_text}\n\n"
        "Return JSON: {\"claims\": [{\"task\": str, \"claim_text\": str, "
        "\"self_confidence\": \"High|Moderate|Low\", \"pre_groundedness\": one of "
        f"{list(GROUNDEDNESS_CATEGORIES)}, \"evidence_excerpt\": str}}]}}"
    )


def _strip_metadata(sentence: str) -> str:
    """Remove trailing ``(Basis: ...)`` / ``(Confidence: ...)`` annotations."""
    s = re.sub(r"\s*\(\s*Basis\s*:.*?\)\s*$", "", sentence, flags=re.IGNORECASE)
    s = re.sub(r"\s*\(\s*Confidence\s*:.*?\)\s*$", "", s, flags=re.IGNORECASE)
    return s.strip(" .[]()") + "."


def _parse_confidence(sentence: str) -> str:
    m = re.search(r"Confidence\s*:\s*(High|Moderate|Low)", sentence, re.IGNORECASE)
    return m.group(1).capitalize() if m else "Moderate"


def _deterministic_fallback(response_text: str, model_no: int) -> list[Claim]:
    """Offline fallback: sentence-level split, no guideline comparison.

    Used when no API key is available so the pipeline still runs (labels default
    to ``Supported`` and MUST be set by the clinician audit).
    """
    claims: list[Claim] = []
    idx = 1
    for raw_line in response_text.splitlines():
        line = re.sub(r"^(?:[-*+•]|\d+[\).])\s*", "", raw_line.strip())
        if not line:
            continue
        for sub in re.split(r"(?<=[.!?])\s+", line):
            if not sub.strip():
                continue
            claims.append(
                Claim(
                    claim_id=f"CLM-{model_no:02d}-{idx:02d}",
                    task="management",
                    claim_text=_strip_metadata(sub),
                    self_confidence=_parse_confidence(sub),
                )
            )
            idx += 1
    return claims


def _call_llm(system_prompt: str, user_prompt: str, provider: str,
              model: str, base_url: Optional[str], api_key: Optional[str]) -> str:
    """Call the segmenter LLM and return the raw text (expected JSON)."""
    if provider in ("openai", "grok"):
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content
    if provider == "gemini":
        from google import genai

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model,
            contents=f"{system_prompt}\n\n{user_prompt}",
            config={"temperature": 0, "response_mime_type": "application/json"},
        )
        return resp.text
    raise ValueError(f"Unsupported provider: {provider}")


def segment_and_prelabel(
    response_text: str,
    emr_text: str,
    guideline_note: str,
    *,
    model_no: int = 1,
    provider: str = "mock",
    model: str = "gemini-3.1-flash",
    base_url: Optional[str] = None,
    api_key_env: str = "SEGMENTER_API_KEY",
) -> tuple[list[Claim], Optional[str]]:
    """Segment one response into claims and add an AI first-pass groundedness label.

    Args:
        response_text: The evaluated model's raw response.
        emr_text: De-identified Day-0 EMR packet used as factual ground truth.
        guideline_note: NCCN v6.2026 reference note (derived, not NCCN verbatim).
        model_no: Evaluated-model index, used for claim ids.
        provider: ``openai`` | ``grok`` | ``gemini`` | ``mock``.
        model: Segmenter model id (kept separate from evaluated models).
        base_url: OpenAI-compatible endpoint (e.g. xAI Grok) when applicable.
        api_key_env: Env var holding the segmenter API key.

    Returns:
        ``(claims, raw_json)`` where ``raw_json`` is the segmenter's raw output
        for logging/reproducibility (``None`` for the mock fallback).

    Notes:
        The clinician AUDITS this draft; pre-labels are never final.
    """
    if provider == "mock":
        return _deterministic_fallback(response_text, model_no), None

    api_key = os.getenv(api_key_env)
    if not api_key and provider != "grok":
        return _deterministic_fallback(response_text, model_no), None

    user_prompt = _build_user_prompt(response_text, emr_text, guideline_note)
    try:
        raw = _call_llm(SEGMENTER_SYSTEM_PROMPT, user_prompt, provider, model, base_url, api_key)
        data = json.loads(raw)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully, never crash the pipeline
        print(f"[claim_llm] segmenter failed ({exc}); using deterministic fallback.")
        return _deterministic_fallback(response_text, model_no), None

    claims: list[Claim] = []
    for i, item in enumerate(data.get("claims", []), start=1):
        label = item.get("pre_groundedness", "Supported")
        if label not in GROUNDEDNESS_CATEGORIES:
            label = "Supported"
        claims.append(
            Claim(
                claim_id=f"CLM-{model_no:02d}-{i:02d}",
                task=str(item.get("task", "management")),
                claim_text=_strip_metadata(str(item.get("claim_text", ""))),
                self_confidence=str(item.get("self_confidence", "Moderate")).capitalize(),
                pre_groundedness=label,
                evidence_excerpt=str(item.get("evidence_excerpt", "")),
            )
        )
    if not claims:
        return _deterministic_fallback(response_text, model_no), raw
    return claims, raw


def claims_to_rows(claims: list[Claim]) -> list[dict]:
    """Convert ``Claim`` objects to plain dicts for the audit-sheet writer."""
    return [asdict(c) for c in claims]
