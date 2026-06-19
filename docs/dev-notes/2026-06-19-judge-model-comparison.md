# 개발노트 — Auto-Judge 모델 비교 (2026-06-19)

## 배경
- 서버(192.168.44.197, Ollama) 그래픽 드라이버 수정 후, CUDA 에러로 중단됐던 LLM 평가 작업을 재개.
- 목표: auto-judge(management claim의 groundedness / harm / detectability 자동 채점)를 여러 judge 모델로 비교해 신뢰할 judge를 선정.
- 후보: `gpt-oss:20b`(baseline) · `qwen3:30b-a3b` · `gemma4:12b-it-qat` · `qwen3.6:27b`.

## 발견한 버그 (중요)
`src/judge.py`의 judge 호출이 `max_tokens=512` 고정이었음. gpt-oss·qwen3 등 **thinking(추론) 모델은 추론 토큰으로 512를 다 소진**해 `content`가 비고 → JSON 파싱 실패 → **조용히 heuristic fallback**으로 떨어짐.
- 증상: 기존 audit sheet의 auto-judge 점수 대부분(model03/04/05 전부)이 실제 LLM 채점이 아니라 가짜 heuristic 값이었음.
- 수정: `max_tokens`를 환경변수 `JUDGE_MAX_TOKENS`(기본 2048)로. 추가로 `JUDGE_REASONING_EFFORT`(reasoning 제어), `JUDGE_JSON_MODE`(=1 시 `response_format: json_object`) 환경변수 도입.

## 방법
- arm 추론은 재실행하지 않고, 기존 `outputs/raw_responses/*.txt`에서 claim을 segment(결정적) → 모든 judge가 **동일한 31개 claim**을 채점.
- 하니스: `scripts/judge_model_comparison.py` (모델별 reasoning/max_tokens 설정, `no_fallback=True`로 실제채점 vs 실패를 명시 구분, CSV + 요약 출력).
- 비교 기준: baseline=gpt-oss:20b의 harm 점수와 exact-match 일치도.

## 1차 비교 결과
baseline(gpt-oss) harm 분포: `0:20, 1:1, 2:6, 3:4` (31개 중 20개가 무해)

| judge 모델 | fallback | 평균 지연 | harm 일치 | 비고 |
|------------|:---:|:---:|:---:|------|
| gpt-oss:20b (baseline) | 0/31 | 8.6s | 31/31 | 보수적·안정. **권고 1순위** |
| qwen3:30b-a3b | 0/31 | 7.3s | 19/31 | 안정·약간 공격적. 교차검증 2순위 |
| gemma4:12b-it-qat | 0/31 | 4.5s | 2/31 | harm 과대평가(21/31→4). 비권장 |
| qwen3.6:27b | 12/31 | 51.3s | 17/19 | 2048 토큰 부족 + 매우 느림 |

- gemma4: reasoning을 켜면 추론을 17k자까지 폭주시켜 JSON을 못 뱉음(fallback). `reasoning_effort="none"`이면 형식은 해결되나 거의 모든 claim을 harm=4(치명적)로 과대평가.

## 2차 실험 — gemma4 캘리브레이션 + qwen3.6 4096
`scripts/exp_gemma4_qwen36.py` (JSON 모드 / harm 기준 명시 / few-shot / 추론+8k 토큰).

| 설정 | fallback | 일치 | 속도 | harm 분포 |
|------|:---:|:---:|:---:|------|
| gemma4 G1 json-mode | 0/31 | 4/31 | 2.3s | 4:19, 3:6 … |
| gemma4 G2 calib+json | 0/31 | 8/31 | 2.0s | 4:15, 3:8, 0:7 |
| gemma4 G3 calib+fewshot | 0/31 | 8/31 | 2.1s | 3:20, 4:2, 0:9 |
| gemma4 G4 추론+calib+8k | 0/31 | 11/31 | 21.7s | 3:19, 0:9, 2:3 |
| qwen3.6 4096 | 0/31 | 5/31 | 63.4s | 3:19, 4:5, 0:6 |

- gemma4: 캘리브레이션+few-shot이 "치명4" 인플레는 잡았지만(15→2) "심각3"으로 봉우리만 이동. 추론까지 켜도 일치 11/31(35%)이 천장. **형식은 완치, harm 과대평가는 구조적.**
- qwen3.6 4096: fallback 12→0 해소. 그러나 일치 5/31로 하락 — 이전 "89%(17/19)"는 2048에서 쉬운 claim만 통과한 **생존 편향**이었음. 63s/claim로 너무 느림.

## 결론 / 권고
1. **단일 judge로 `gpt-oss:20b` 고정** — 보수적·빠름·일관. 연구 재현성에 최선.
2. **judge 모델들이 harm 척도 자체에 근본적으로 불일치** — gpt-oss만 보수적(20/31=harm0), gemma4·qwen3·qwen3.6은 3~4로 치우침. "harm"을 "이 claim을 따랐을 때 *이 환자*에 대한 해"로 해석하는지의 차이.
3. harm은 순서형(ordinal)으로 다루고 inter-rater 신뢰도(weighted κ)로 보고하는 것이 exact-match보다 공정.
4. 정렬을 높이려면 judge 프롬프트의 harm 정의를 강화하고 전 모델 재검증 필요. **medgemma:27b**(임상 특화)는 다음 후보로 미검증 상태.

## 변경 파일
- `src/judge.py` — 토큰/추론/JSON 모드 환경변수화 (버그 수정).
- `scripts/judge_model_comparison.py` — judge 모델 비교 하니스.
- `scripts/exp_gemma4_qwen36.py` — gemma4 캘리브레이션 + qwen3.6 재시도 실험.
- `scripts/diag_gemma4_judge.py` — gemma4 출력 진단(설정별 raw content).
- (산출물 `outputs/judge_comparison/judge_comparison.csv` 는 .gitignore 대상)
