# 흐름 지도 — mini GPT

> 상태: #1 · #2는 코드 기준 (P1 끝, 2026-12-03). #3 이후는 예정 (Day 1 초안, 2026-12-01)
> #3 이후 파일 · 함수 이름은 명세 6.1절 기준이다. 해당 단계가 끝날 때 실제 코드와 맞춘다.
> shape 예시 값: B=2, T=4, C(emb_dim)=8, H(num_heads)=2, D(head_dim)=4, V(vocab)=300(Smoke). 손 추적용 축소값이다. 실제 Smoke(`src/configs.py`): B=4(batch_size), T=32(context_length), C=64, H=4, D=16, n_layers=2, V=300 → logits (4,32,300).

## 바깥 지도
실제 LLM이 만들어지고 쓰이는 전 과정. ■ = 이번 과제가 만드는 상자.

```
단계              실제 LLM                                   이번 과제
1 데이터          웹·책·코드 수집 → 정제 · 중복 제거 · 필터      NSMC 리뷰 (download_data.py 제공)   안 만듦
                  GPT-3 약 3천억 token (교재 1.5)
2 토크나이저      byte-level BPE, GPT-2 vocab 50,257          ■ Day 2  byte-level BPE, vocab 300~3000
3 사전 학습       수천 GPU · 수 주 · 분산 학습                  ■ Day 3~7  GPT, Smoke · Light (CPU 또는 GPU 1개)
4 미세 튜닝       지시 튜닝(SFT) → 선호 학습(RLHF · DPO)        ■ Day 8  분류 head 교체만. 지시 · 선호 학습 안 만듦
5 평가            벤치마크 · 사람 평가 · 레드팀                 loss · 정확도만
6 서빙 · 생성     KV cache · 요청 배치 · 양자화 · 스트리밍       ■ Day 7  greedy, 매 step 전체 재계산 (KV cache 없음)
7 앱              RAG · 도구 호출 · 안전 필터                   안 만듦

 ↑1 데이터 오염 · 평가셋 누수     ↑2 한국어 token 수 증가(비용)    ↑3 loss spike · NaN · GPU 장애
 ↑4 미세 튜닝 후 기존 능력 망각   ↑6 프롬프트 인젝션 · context 초과 · 지연   [깊게]: 사람이 고른 뒤 표시
```

## 한 장 그림
문장 하나가 loss · 생성 · 분류가 되기까지.

```
0. 텍스트            "정말 좋았다 ..."                               str
 → 1. BPE            merges 학습 · encode                           list[int] 길이 9
 → 2. Dataset        슬라이딩 윈도, target = input 한 칸 뒤            input (2,4), target (2,4)
 → 3. Embedding      token 벡터 + 위치 벡터                          (2,4,8)
 → 4. LayerNorm      token마다 feature 8개 정규화                     (2,4,8)
 → 5. Q·K·V, head 분리                                              (2,2,4,4)  [B,H,T,D]
 → 6. attention      score → scale → mask → softmax → 가중합          weights (2,2,4,4), context (2,2,4,4)
 → 7. head 결합 · out_proj                                          (2,4,8)
 → 8. shortcut · FFN  4~8을 n_layers번 반복                          (2,4,8)
 → 9. final_norm · out_head                                         logits (2,4,300)
 → 10a. loss         다음 token cross entropy                        스칼라, 초기 ≈ ln 300 = 5.70
 → 10b. 생성         마지막 위치 logits → argmax → 이어 붙이기          (1,t) → (1,t+1)
 → 10c. 분류         out_head를 2칸으로 교체 → 마지막 non-pad 위치      (2,2)
```

## 화살표마다
상태 변화 = 이 화살표에서 학습되는 parameter. 조용히 틀리는 곳 = 에러 없이 결과만 틀리는 곳.

| # | Day | 파일 · 함수 | 데이터 모양 (예시) | 상태 변화 | 에러로 터지는 곳 | 조용히 틀리는 곳 | 결정 |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `bpe.py` `get_pair_counts` · `merge_pair` · `BPETokenizer.train` 병합 루프, `encode` · `decode`(제공) | str → bytes(한글 1자 = 3 byte) → ID 4~259 → merge ID 260~. 손 추적 `"aaabdaaabac"` → merges `[(101,101),(101,102),(260,261)]`, `encode("aaab")` = `[262]` | train 한 바퀴: 최빈 pair → 새 ID = `len(id_to_token)` → id_to_token · token_to_id · merges 3곳 기록. 멈춤: vocab_size 도달 또는 최빈 < 2. merges는 pair만 저장, encode가 ID를 260 + 순번으로 다시 계산 | decode를 byte마다 하면 한글 깨짐 | 동률 처리(작은 ID 우선)를 어기면 제공 vocab과 다른 merges. `[5,5,5]`를 `[99,99]`처럼 겹쳐 병합. 새 ID와 merges 순번이 어긋나면 에러 없이 다른 문자열 (`"aaab"` → `"abaaab"`) | 명세 |
| 2 | 3 | `dataset.py` `GPTDatasetV1.__init__` 루프, `create_dataloader_v1`(제공) | `range(0, N - max_length, stride)`로 시작 i → input `ids[i:i+max_length]`, target `ids[i+1:i+max_length+1]`, 각 (max_length,) long. 샘플 수 = ⌈(N − max_length) / stride⌉. 예: N=9, max_length=4, stride=4 → input `[[2,271,36,288],[293,3,2,265]]`, target `[[271,36,288,293],[3,2,265,36]]` | 없음 | range 끝을 하나 더 잡으면 마지막 target이 짧아짐 → DataLoader가 batch로 쌓을 때 `stack expects each tensor to be equal size` | range 끝을 하나 덜 잡으면 마지막 창이 빠짐. target을 밀지 않으면 loss가 비정상적으로 빨리 0 | 명세 |
| 3 | 7 (개념 3) | `model.py` `GPTModel.forward`: `tok_emb(in_idx)` + `pos_emb(arange(T))` → `drop_emb` | (2,4) → (2,4,8) + (4,8) 브로드캐스트 → (2,4,8) | tok_emb (300,8), pos_emb (context,8) | ID ≥ V면 IndexError. arange를 다른 device에 만들면 에러 | pos_emb를 빼도 돌아감 (순서 정보만 약해짐). tokenizer vocab < 모델 V여도 돌아감 → `assert_vocab_match` | 명세 |
| 4 | 6 | `model.py` `LayerNorm.forward` | (2,4,8) → 위치마다 feature 8개를 평균 0 · 분산 1로 → scale · shift | scale (8), shift (8) | | 정규화 축을 dim=-1이 아닌 축으로. 분산을 unbiased로 계산 (교재는 `unbiased=False`) | 명세 |
| 5 | 5 | `attention.py` `MultiHeadAttention.forward` 앞부분 | x (2,4,8) → Q·K·V 각 (2,4,8) → view (2,4,2,4) → transpose(1,2) → (2,2,4,4). mask `self.mask.bool()[:4,:4]` | W_query · W_key · W_value (8,8) | d_out % H ≠ 0. mask를 T로 안 자르면 shape 에러 | (2,4,8)을 바로 (2,2,4,4)로 view → shape는 맞고 token끼리 feature가 섞임 | 명세 |
| 6 | 4 | `attention_practice.py` `scaled_dot_product_attention` | scores = Q @ Kᵀ (2,2,4,4) → ÷√4 → mask 칸 −inf → softmax(dim=−1) → weights (2,2,4,4), 각 행 합 1 → @ V → context (2,2,4,4) | 없음 | | √D 대신 √C로 나눔. softmax 축 틀림(열 합이 1). mask 방향 반대 → 미래 누설, loss만 수상하게 낮음. mask를 softmax 뒤에 적용 → 행 합 ≠ 1. 반환 weights에 dropout 적용 | 명세 |
| 7 | 5 | `MultiHeadAttention.forward` 뒷부분 | (2,2,4,4) → transpose(1,2) (2,4,2,4) → reshape (2,4,8) → `out_proj` (2,4,8) | out_proj (8,8) | transpose 뒤 `.view`는 contiguous 에러 | 결합 순서를 분리와 다르게 | 명세 |
| 8 | 6 | `model.py` `TransformerBlock.forward`, `FeedForward.__init__`의 layers | shortcut + drop(att(norm1(x))) (2,4,8) → shortcut + drop(ff(norm2(x))), ff: 8 → 32 → GELU → 8 | ff 가중치, norm1 · norm2 | | 두 번째 shortcut을 갱신 안 함 (처음 x를 더함). norm을 더한 뒤에 적용(post-LN) → 돌아가지만 명세와 다름 | 명세 |
| 9 | 7 | `GPTModel.forward` 끝: `final_norm` → `out_head` | (2,4,8) → Linear(8,300) → logits (2,4,300). softmax 전 점수 | final_norm, out_head (8,300) | | logits에 softmax를 씌워 반환 → loss에서 softmax 두 번 | 명세 |
| 10a | 7 | `train.py` `calc_loss_batch` → `train_model_simple`(제공) | logits.flatten(0,1) (8,300), target.flatten() (8,) → cross_entropy → 스칼라 | backward → step으로 모든 parameter 갱신 | (2,4,300)을 그대로 넣으면 shape 에러 | 초기 loss가 ln 300 = 5.70에서 멀면 연결 이상. eval 뒤 `model.train()` 복귀 누락 → dropout 꺼진 채 학습 | 명세 |
| 10b | 7 | `model.py` `generate_text_simple` | idx (1,t) → `idx[:, -context:]` → logits (1,t,300) → `[:, -1, :]` (1,300) → argmax (1,1) → cat (1,t+1), max_new_tokens번 | 없음 (no_grad) | context보다 길게 넣으면 pos_emb IndexError | `[:, 0, :]`처럼 다른 위치 선택. 매 step 전체 재계산 (느릴 뿐 결과는 같음) | 명세 |
| 10c | 8 | `finetune.py` `prepare_for_classification`, `last_token_logits`, `calc_loss_batch`(제공, 10a와 다른 함수) | 리뷰 (2,4), pad=0 → out_head Linear(8,2) → logits (2,4,2) → 샘플마다 마지막 non-pad 위치 → (2,2) → label (2,)과 cross_entropy | 새 out_head + 마지막 block + final_norm만 학습, 나머지 동결 | | `[:, -1, :]`을 쓰면 짧은 리뷰는 pad 위치 출력으로 분류 → 정확도 우연 수준. 동결 해제 범위 틀림 | 명세 |

## 경로

### 경로 A: 사전 학습
0 → 1 → 2 → 3 → (4 → 5 → 6 → 7 → 8) × n_layers → 9 → 10a. backward는 10a에서 3까지 거꾸로 흐른다.

### 경로 B: 생성
prompt를 1(encode)로 바꿔 B=1로 3~9를 지나고 10b에서 한 token을 붙인 뒤 다시 3으로. 2(Dataset)를 거치지 않는다. 끝나면 decode.

### 경로 C: 분류
NSMCDataset(제공)이 리뷰를 pad로 길이를 맞춰 3으로 넣는다. 9의 out_head가 2칸으로 바뀌어 있고 10c로 나간다. 리뷰 길이 ≤ context_length.

### 경로 D: 평가
`model.eval()` + `torch.no_grad()`로 A · C를 지난다. dropout(3 · 6 · 8)이 꺼진다. 끝나면 `model.train()`.

## 1주차 MNIST 대응
| 여기 | MNIST | 같은 점 · 다른 점 |
|---|---|---|
| #3 tok_emb | Affine (one-hot 입력, bias 없음) | ID로 W의 행 하나를 고르는 것 = one-hot × W. backward에서 고른 행만 gradient를 받음 |
| #4 LayerNorm | BatchNorm | 정규화 축이 다름. BatchNorm은 batch 축으로, LayerNorm은 token 하나의 feature 축으로 |
| #8 FFN, GELU | Affine → ReLU → Affine | 같은 구조를 위치(token)마다 따로 적용 |
| #9 out_head | 마지막 Affine | (B·T, C) × (C, V). MNIST의 (N, 784) × (784, 10)과 같은 계산 |
| #10a | SoftmaxWithLoss | N = B·T개 위치가 각각 300-class 분류. 초기 loss ln 10 = 2.30 ↔ ln 300 = 5.70 |
| #10c | SoftmaxWithLoss (2-class) | (B,2) logits · (B,) label. MNIST와 모양이 같음 |
| `loss.backward()` | 계층별 backward를 역순 호출 | autograd가 forward 때 그래프를 기록해 대신 호출 |
| #3 · #6 · #8 dropout | Dropout | 같음. eval에서 꺼짐 |

## 실제 시스템 비교
범위의 마지막 단계(Day 8)에서 채운다.

| 시스템 | 방식 | 결과 (렌즈: ) | 그렇게 고른 이유 |
|---|---|---|---|
| 우리 | | | |

우리 방식이 맞는 조건: / 바꿔야 하는 조건:

## 이번 단계에서 바뀐 것
P1 (Day 2~3, 2026-12-03)
- 새 화살표: 없음
- 바뀐 화살표: #1 train 한 바퀴 · 멈춤 조건 · merges 순번 = ID 추가, 조용히 틀리는 곳에 순번 불일치 추가. #2 실제 range 식 · 샘플 수 공식 추가, 에러 칸에 range 끝 +1 (실행으로 확인)
- 예정과 달라진 곳과 이유: 없음. 템플릿 함수 이름이 명세 6.1절과 같았음

P0 (Day 1 초안, 2026-12-01)
- 새 화살표: 1~10c 전체

