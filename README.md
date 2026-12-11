# Retrace

**AI가 배운 모든 것엔 주인이 있다.**

Retrace는 AI의 답을 학습 데이터까지 거꾸로 따라가, 기여한 만큼 창작자에게 몫을 나누는 정산 기술입니다.

1. **추적**: AI의 답에서 출발해 학습 데이터로 거꾸로 따라간다.
2. **측정**: 데이터 하나하나가 답에 얼마나 기여했는지 숫자로 잰다.
3. **정산**: 잰 기여도만큼 창작자에게 몫을 나눈다.

## 어떻게 평가하나

- **정답:** 데이터를 빼고 모델을 다시 학습해, 답이 얼마나 달라지는지 잰다. 정확하지만 비싸다.
- **엔진:** 다시 학습하지 않고 그 정답을 싸게 예측한다.
- **오차:** 잘못된 그룹에 지급된 비율 (Total Variation, 낮을수록 좋음).
- **비용:** 질의 100만 건을 서비스할 때 드는 추정 GPU 시간. 비슷한 질의를 묶고 일부만 측정해 줄인다.

## 결과

비교 대상은 TRAK(Ma group의 dattri 구현)과 LoGra입니다. 세 방법 모두 모델 1개의 마지막 체크포인트 1개만 읽고, 같은 방식으로 유사도 점수와 섞었습니다(fit). "fit 가중치 0"은 fit이 그 방법의 점수를 쓰지 않았다는 뜻이며, 실행 시간은 넣었습니다.

**그래프의 세로축은 0에서 시작하지 않습니다.** 실제 차이는 범례의 숫자로 봐 주세요.

### 텍스트: 처음부터 학습한 작은 언어 모델

![작은 언어 모델의 오차와 소요시간](assets/s15_toy_list.png)

### 텍스트: 처음부터 학습한 Pythia 구조 모델 (7.0M)

![Pythia 구조 모델의 오차와 소요시간](assets/s16_p31m_scratch_list.png)

### 이미지: CIFAR-10, ViT-Lite (3.2M)

![CIFAR-10의 오차와 소요시간](assets/s17_cifar.png)

### 한계

- 모두 작은 모델과 작은 데이터에서 잰 값입니다.
- 모든 설정에서 앞서는 것은 아닙니다. 미리 학습된 Pythia를 fine-tuning한 실험에서는 14M에서 세 방법이 거의 같았고, 31M에서는 우리 엔진의 오차가 가장 컸습니다.
- 텍스트에서 질의의 1%만 측정하면 세 방법이 사실상 같습니다.

## 코드

작은 언어 모델을 학습하고 학습 문서별 기여도를 재는 기본 코드입니다. 위 그래프의 결합 엔진(fit)과 실험 코드는 들어 있지 않습니다.

| 폴더 | 내용 |
|---|---|
| `corpora/toy_facts/generate/` | 학습용 문서와 질의 생성 |
| `models/toy_neox/` | 작은 GPT-NeoX (Pythia 구조) |
| `training/` | 학습 |
| `engines/attribute.py` | 기여도 측정: gradient 내적, TRAK, 문서를 빼고 재학습(LOO) |

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.lock
.venv/bin/python corpora/toy_facts/generate/make_dataset.py --out corpora/toy_facts/data/v3 --seed 0
PYTHON=.venv/bin/python DATA_DIR=corpora/toy_facts/data/v3 bash training/train.sh
.venv/bin/python engines/attribute.py --method trak --mode query --query 0
```
