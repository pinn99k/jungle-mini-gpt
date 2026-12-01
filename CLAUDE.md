# 프로젝트 지침 — mini GPT (PyTorch)

MODE: learning

@ARCHITECTURE.md
@env/ai-collab-rules/rules/ai-collab-coding-discipline.md
@env/ai-collab-rules/rules/ai-collab-change-summary.md
@env/ai-collab-rules/rules/ai-collab-quality-alarms.md
@env/ai-collab-rules/rules/ai-collab-design-briefing.md
@env/ai-collab-rules/rules/ai-collab-repo-setup.md

## 과제
- 명세: `miniGPT 과제 원문.md`. 이 파일과 충돌하면 명세가 우선
- 템플릿: krafton-jungle/gpt-lab-v2. 이 폴더가 팀 저장소 루트 (jungle13-mini-llm/jungle-mini-gpt)
- 발표: 2주차 목요일 13시 README 발표 4분
- 규모: Unit → Smoke → Light → (여건 되면) Basic. tokenizer와 모델 vocab 크기 일치 (`assert_vocab_match`)

## 과제 규칙
- 허용: torch, torch.nn, torch.utils.data, numpy, matplotlib, pytest
- 금지: Hugging Face transformers · datasets · tokenizers, sentencepiece, tiktoken, spacy, nltk, lightning, accelerate, 외부 pretrained model · tokenizer vocabulary
- TODO 본문은 AI가 작성한다 (사용자 결정). 원문 1절은 AI의 TODO 구현을 허용하지 않으므로 REPORT.md 6절에 AI 작성 범위를 사실대로 남긴다
- 작성 후 그 계산의 원리 · 불변조건을 흐름 지도 화살표 기준으로 설명한다
- 막히면 HINTS.md를 단계별로 연다. 사용한 힌트 단계는 REPORT.md 6절에 남긴다
- 테스트는 현재 Day 것부터. `pytest tests/ -v`만 반복하지 않는다
- 세션 끝에 REPORT.md 6절(질문 · 참고, 먼저 시도한 것, 직접 검증한 방법) 재료를 3줄로 요약한다. AI가 작성한 함수 목록을 포함한다
- data/의 생성 파일(.gitignore 대상), checkpoint, token, 개인 환경 파일은 commit하지 않는다. 템플릿이 넣은 `data/nsmc_bpe_vocab_*.json`은 예외

## 단계 (범위 1: 기본 구현)
- P0 Day1 개념 / P1 Day2-3 BPE · Dataset / P2 Day4-5 Attention (single-head → MHA) / P3 Day6-7 Block · GPT · loss · 생성 / P4 Day8 분류
- 범위 2(실험 · 추가 개발)는 범위 1 이해 확인 후 정한다
- 이해 완료 기준: 단계마다 explain-back 통과 + REPORT.md 1 · 2절을 사용자가 직접 작성

## 분업
- Cowork: 개념 설명, 흐름 지도 작성, explain-back 질문
- Claude Code: 구현, 테스트, 커밋
- 흐름 지도는 Cowork가 쓴다. Claude Code는 단계 끝에 코드 기준으로 고치기만 한다
- phase-audit: 품질 지표(lizard · jscpd)는 생략. 흐름 지도 갱신과 explain-back만

## 작업 문서 위치
- 개인 작업 문서는 `env/docs/`에 둔다 (팀 저장소 루트를 템플릿 그대로 유지). 규칙 · 스킬 본문의 `docs/`는 `env/docs/`로 읽는다
- 설치된 훅 `.git/hooks/quality_check.py`는 `env/docs/explain-log.md`를 먼저 읽도록 로컬 수정했다. 훅을 다시 설치하면 이 수정이 사라진다

## 세션 시작
- `env/docs/explain-log.md`의 대기 수를 한 줄로 알린다. 0건이면 생략
- 대기가 한도(기본 1건)를 넘었으면 새 구현 전에 그 건부터 예측 질문으로 낸다
- 커밋 훅: 이 저장소 `.git/hooks/`에 `env/ai-collab-rules/hooks/pre-commit`, `quality_check.py`를 설치한다 (`env/ai-collab-rules/README.md` 4절 5번). 없으면 한 줄로 알린다

## 설계
- 순서 · 결정 등급 · 결정 카드: `ai-collab-design-briefing.md`
- 개발 범위를 시작할 때 흐름 지도부터 낸다
- 사람이 읽는 문서: 흐름 지도 `env/docs/flow-map.md`, 질문 지도 `env/docs/question-maps/QN-범위.md`
- 기록용: 설계 메모 `env/docs/design-memos/DN-제목.md`, 결정 기록 `env/docs/adr/`
- 학습 가이드는 만들지 않는다

## 문서
- README · 발표 · 회고는 쓰기 전에 독자 · 한 줄 결론 · 순서를 닫는다 (`ai-collab-design-briefing.md` "문서를 쓸 때")
