# 연합학습 당뇨망막병증 등급 분류: 외부 기관 등급 경계 재보정

AI융합데이터분석 개인 프로젝트 (박우진)

여러 기관이 연합학습으로 함께 만든 당뇨망막병증(DR) 등급 분류 모델을 학습에 참여하지 않은 기관에 적용하면, 등급 순서는 대체로 맞아도 등급을 나누는 경계가 어긋날 수 있습니다. 이 저장소에서는 등급을 하나의 중증도 점수와 네 개의 경계로 나타내는 ordinal 모델을 연합학습으로 학습합니다. 새 기관에서는 모델은 그대로 두고 경계만 다시 맞춥니다. 방법 이름은 FedRuler(가칭)로 부릅니다.

- 참여 기관(학습): APTOS 2019, DDR, Messidor-2
- 외부 기관(평가만): IDRiD, DeepDRiD
- Backbone: ConvNeXt-Base (ImageNet pretrained, 224×224)
- 평가: 참여 기관별 stratified 5-fold, 외부 기관 전체에 대해 fold마다 평가

## 제출 자료 대조표

과제 공지의 제출 항목과 이 ZIP 안의 위치입니다.

| 공지 항목 | 위치 |
|---|---|
| 결과보고서 (연구 목표, 데이터셋, 연구 방법, 주요 결과 및 해석) | `report/결과보고서.docx` (같은 내용의 `report/결과보고서.md`) |
| 학습 코드 (데이터 전처리, 모델 학습) | 전처리 `scripts/01_build_manifest_and_audit.py`, `scripts/03_cache_images.py` / 학습 `scripts/05_federated_cv.py`, `src/fedruler/` |
| 추론 코드 (학습된 모델로 테스트 데이터 예측) | `scripts/09_inference.py` (사용법은 아래 [Inference](#inference-새-기관-이미지-등급-예측)) |
| 실행에 필요한 자료 | 모델 파일 다운로드 방법은 아래 [모델 가중치](#모델-가중치), 라이브러리는 `requirements.txt`, 실행 순서는 아래 [실행 순서](#실행-순서) |

- 제출 ZIP에는 위 네 항목만 담았습니다. 결과 CSV와 그림, 발표 자료, 결과 집계 스크립트는 공개 저장소 https://github.com/HenryPark62/dr-federated-recalibration 에 있습니다.
- 가중치(약 350MB)는 용량 때문에 ZIP에 넣지 않고 공개 GitHub Releases에 올려 두었습니다. 계정이나 로그인 없이 받을 수 있습니다.
- 학습 없이 바로 돌려보시려면 아래 [빠른 확인](#빠른-확인-데이터-다운로드--모델-불러오기--추론--결과-확인) 절차를 그대로 따라 하시면 됩니다. 데이터 다운로드부터 추론 결과까지 약 2분 걸립니다.
- 발표 영상(`최종발표영상_박우진.mp4`)은 공지대로 아이캠퍼스 과제함에 따로 제출했습니다.

## 방법 요약

1. **한 줄 점수로 학습**: 모델은 이미지마다 중증도 점수 f(x) 하나를 냅니다. 등급 확률은 cumulative logit으로 계산합니다: P(y ≤ j | x, k) = σ(θ_j^(k) − f(x)).
2. **경계는 기관별로**: 경계 θ^(k)는 각 기관이 자기 데이터로 학습하고 서버로 보내지 않습니다. 서버는 backbone과 점수 head만 FedAvg로 모읍니다.
3. **새 기관에서 경계 재보정**: 새 기관 이미지 약 50장에 등급을 매겨 등급 비율 π̂을 구합니다(각 등급 개수에 0.5를 더해 정규화). 그 비율대로 새 기관 전체 이미지의 점수 분위수에 경계를 다시 놓습니다: θ̂_j = Q_f(π̂_0 + … + π̂_j). 모델은 다시 학습하지 않습니다.

> 연구계획 발표 때는 3단계를 레이블 없이(EM으로 등급 비율 추정) 할 계획이었습니다. 그런데 fold 1 파일럿에서 EM 추정 비율이 한 등급으로 쏠려 성능이 오히려 떨어졌습니다. 그래서 50장 레이블 방식으로 바꿨습니다. 레이블 없는 EM은 실패 사례로 결과에 함께 남겨 두었습니다. 자세한 내용은 보고서 4.4절에 있습니다.

## 주요 결과

외부 기관 QWK, 5-fold 평균 ± 표준편차. 50장 레이블 방식은 무작위 추출 200번의 평균이고, 레이블에 쓴 50장은 평가에서 뺐습니다.

| 방법 | IDRiD | DeepDRiD |
|---|---|---|
| Centralized (CE) | 0.676 ± 0.068 | 0.596 ± 0.033 |
| FedAvg (CE) | 0.660 ± 0.033 | 0.669 ± 0.071 |
| FedProx (CE) | 0.681 ± 0.010 | 0.705 ± 0.040 |
| FedAvg + 50장 label shift 보정 | 0.671 ± 0.029 | 0.689 ± 0.073 |
| FedAvg + 50장 분위수 재보정 (대조군) | 0.806 ± 0.015 | 0.787 ± 0.026 |
| A: ordinal, 공유 경계 | 0.679 ± 0.020 | 0.647 ± 0.038 |
| B: ordinal, 기관별 경계 | 0.698 ± 0.025 | 0.662 ± 0.068 |
| C: A + 50장 재보정 | 0.813 ± 0.014 | 0.771 ± 0.021 |
| **D: B + 50장 재보정 (FedRuler)** | **0.812 ± 0.014** | **0.784 ± 0.014** |
| E: B + 실제 등급 비율 (상한) | 0.826 ± 0.017 | 0.807 ± 0.018 |
| B + 레이블 없는 EM (실패) | 0.360 ± 0.051 | 0.296 ± 0.141 |

- 성능 향상은 **분위수 재보정 단계 자체**에서 나왔습니다. FedAvg의 기대 등급(Σ j·p_j)에 같은 50장 재보정을 해도 FedRuler와 차이가 없었습니다(IDRiD +0.006, DeepDRiD −0.003, 둘 다 p_holm = 1.0). 반면 같은 50장으로 예측 확률을 다시 가중하는 label shift 보정은 +0.00~0.03에 그쳤습니다.
- ordinal 학습과 기관별 경계는 유의한 추가 효과가 없었습니다. D와 C(공유 경계)의 차이도 유의하지 않았습니다(Holm 보정 p: IDRiD 1.000, DeepDRiD 0.945).
- 재보정 후 의뢰가 필요한 DR(2등급 이상)의 민감도와 특이도는 IDRiD 0.91 / 0.84입니다. 재보정 전 FedAvg는 0.98 / 0.55였습니다.
- bootstrap 95% 신뢰구간은 [bootstrap_ci.csv](https://github.com/HenryPark62/dr-federated-recalibration/blob/main/results/bootstrap_ci.csv)와 [bootstrap_diff_ci.csv](https://github.com/HenryPark62/dr-federated-recalibration/blob/main/results/bootstrap_diff_ci.csv), 점수의 순서 성능(Spearman, AUC)은 [ranking_table.csv](https://github.com/HenryPark62/dr-federated-recalibration/blob/main/results/ranking_table.csv)에 있습니다(저장소).
- 전체 표는 [summary_table.csv](https://github.com/HenryPark62/dr-federated-recalibration/blob/main/results/summary_table.csv), Holm 보정 paired t-test는 [paired_tests_qwk.csv](https://github.com/HenryPark62/dr-federated-recalibration/blob/main/results/paired_tests_qwk.csv), 그림은 [figures/](https://github.com/HenryPark62/dr-federated-recalibration/blob/main/figures)에 있습니다(저장소). 보고서에도 같은 표와 그림이 실려 있습니다.

## 빠른 확인: 데이터 다운로드 → 모델 불러오기 → 추론 → 결과 확인

전체 학습 없이, 계정 없이 받을 수 있는 외부 기관 DeepDRiD의 validation 400장(약 210MB)으로 추론을 확인합니다. FedRuler fold 1 가중치(약 350MB)는 아래 3번 줄에서 GitHub Releases로 받습니다. 계정이나 로그인은 필요하지 않습니다. git이 필요합니다.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU 없으면: pip install torch torchvision
pip install -r requirements.txt
python data_download/download_data.py --dest data deepdrid_val
mkdir -p weights && curl -L -o weights/fedruler_fold1.pth https://github.com/HenryPark62/dr-federated-recalibration/releases/download/weights-v1/fedruler_fold1.pth
python scripts/09_inference.py --ckpt weights/fedruler_fold1.pth     --images data/DeepDRiD_val/regular_fundus_images/regular-fundus-validation/Images     --labels data/DeepDRiD_val/labels.csv --calib-n 50 --out predictions.csv
```

- `--calib-n 50`: 정답 400장 중 50장을 무작위로 골라 경계 재보정에 쓰고, 나머지 350장으로 성능을 냅니다.
- 출력 예: `grade_raw n=350 QWK 0.628` (학습 때 경계), `grade n=350 QWK 0.737` (50장 재보정). 예측은 `predictions.csv`에 저장됩니다.
- 실행 시간: RTX 5070 Ti 약 10초, CPU 약 1분. 다운로드는 데이터 약 30초, 가중치 약 1분.
- 2026-12-08에 제출 ZIP을 새 폴더에 풀어 Python 3.11, PyTorch 2.8, timm 1.0.24 환경에서 위 순서대로 실행해 확인했습니다(가중치는 당시 ZIP에 포함된 파일로 확인).

## 폴더 구조

제출 ZIP 구성입니다.

```
report/결과보고서.docx   결과보고서
configs/
  experiment.yaml        실험 설정 (기관, fold, 학습 hyperparameter, 비교 방법, 재보정 설정)
  data_paths.json        데이터셋 위치 (자기 환경에 맞게 수정)
data_download/           데이터셋 다운로드 코드와 안내
src/fedruler/
  data.py                manifest 읽기, 기관별 5-fold, GPU augmentation
  model.py               backbone + head, 경계(cutpoints), cumulative logit
  federated.py           연합학습 (FedAvg, FedProx, FedAdagrad/Adam/Yogi, centralized, ordinal)
  metrics.py             QWK 등 지표, EM 비율 추정, 분위수 경계
  posthoc.py             외부 기관 평가 (raw, EM, 50장 재보정, oracle)
scripts/
  01_build_manifest_and_audit.py   전처리: 이미지 목록 생성, 디코딩 확인
  03_cache_images.py               전처리: 224×224 캐시 생성
  04_backbone_selection.py         학습: backbone 12종 비교
  05_federated_cv.py               학습: 5-fold 연합학습
  09_inference.py                  추론: 새 기관 이미지 등급 예측
README.md, requirements.txt        실행 순서, 필요한 라이브러리
```

저장소(https://github.com/HenryPark62/dr-federated-recalibration)에는 결과 CSV(`results/`), 보고서 그림(`figures/`), 발표 자료(`presentation/`), 결과 집계·그림·통계 스크립트(02, 06, 07, 08, 10번)가 더 있습니다. 모델 가중치(`best.pth`)와 이미지 캐시는 용량 때문에 git에 넣지 않았습니다(아래 [모델 가중치](#모델-가중치) 참고).

## 환경

- Python 3.14, PyTorch 2.11 (CUDA 12.8), timm 1.0.26
- GPU: RTX 5070 Ti 16GB. 5-fold 전체 학습에 약 16시간 걸렸습니다.
- RAM: 이미지 캐시(약 3GB)를 메모리에 올려 학습합니다.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 데이터 준비

데이터셋은 각자 라이선스가 있어 이 저장소에 포함하지 않았습니다. 받는 방법은 [data_download/README.md](data_download/README.md)에 정리했습니다.

```bash
python data_download/download_data.py aptos      # Kaggle API 필요
python data_download/download_data.py ddr
python data_download/download_data.py messidor2  # 이미지는 ADCIS 신청 필요, 레이블만 자동
python data_download/download_data.py idrid      # IEEE DataPort 수동 다운로드 절차 출력
python data_download/download_data.py deepdrid
```

받은 뒤 `configs/data_paths.json`의 경로를 자기 환경에 맞게 고칩니다.

## 실행 순서

| 순서 | 명령 | 내용 | ZIP |
|---|---|---|---|
| 1 | `python scripts/01_build_manifest_and_audit.py` | 이미지 목록(manifest) 생성, 전체 이미지 디코딩 확인 | O |
| 2 | `python scripts/02_dataset_figures.py` | 데이터셋 분포/샘플 그림 | 저장소 |
| 3 | `python scripts/03_cache_images.py` | 224×224 PNG 캐시 생성 | O |
| 4 | `python scripts/04_backbone_selection.py` | backbone 12종 비교 (centralized, 참여 기관 validation) | O |
| 5 | `python scripts/05_federated_cv.py --methods fedruler ordinal_shared fedavg centralized fedprox fedadagrad fedadam fedyogi` | 5-fold 학습 + 외부 기관 출력 저장 | O |
| 6 | `python scripts/07_recompute_posthoc.py` | 저장된 출력으로 외부 기관 재보정 다시 계산 (GPU 불필요) | 저장소 |
| 7 | `python scripts/06_summarize.py` | 요약표, paired t-test (Holm) | 저장소 |
| 8 | `python scripts/08_make_figures.py` | 보고서 그림 | 저장소 |
| 9 | `python scripts/10_bootstrap_ci.py` | bootstrap 95% 신뢰구간 (GPU 불필요, 약 20초) | 저장소 |

- ZIP 열이 `O`인 1·3·4·5번이 전처리와 학습, 그리고 추론(`09_inference.py`)이 제출 ZIP에 들어 있는 코드입니다. 6~9번은 결과 집계와 그림 생성이라 저장소에만 두었습니다.

- 5번이 가장 오래 걸립니다(RTX 5070 Ti에서 8개 방법 × 5-fold에 약 16시간). 끝난 fold는 건너뛰므로 중간에 멈춰도 다시 실행하면 이어서 돌아갑니다.
- 5번도 끝날 때 외부 기관 평가를 함께 계산합니다. 6번(`07_recompute_posthoc.py`)은 `configs/experiment.yaml`의 재보정 설정(레이블 수, 반복 횟수 등)을 바꿨을 때 저장된 출력 `results/*/fold_*/outputs_*.npz`로 다시 계산하는 단계입니다. GPU가 필요 없습니다.
- 6~9번은 저장된 출력과 summary만 쓰므로, 학습 없이 저장소만으로 결과표와 그림을 다시 만들 수 있습니다. 단, 그림 1(등급 분포)은 manifest와 이미지 캐시가 필요합니다.
- 스크립트 번호는 만든 순서라서, 06과 07은 실행 순서와 번호가 반대입니다.
- 빠른 동작 확인: `python scripts/05_federated_cv.py --methods fedavg --smoke` (2 round, 기관당 256장, `results_smoke/`에 저장)

## Inference (새 기관 이미지 등급 예측)

`scripts/09_inference.py`는 학습된 checkpoint 하나로 이미지 폴더의 등급을 예측합니다. 전처리는 학습과 같습니다(RGB, 224×224 bilinear resize, ImageNet 정규화).

```bash
# 1) 학습 때 경계 그대로 사용
python scripts/09_inference.py --ckpt results/fedruler/fold_1/best.pth --images path/to/new_site_images --out predictions.csv

# 2) 새 기관 이미지 약 50장의 등급으로 경계 재보정 (FedRuler 3단계)
python scripts/09_inference.py --ckpt results/fedruler/fold_1/best.pth --images path/to/new_site_images \
    --calib labelled_50.csv --out predictions.csv

# 3) 정답이 있으면 재보정에 쓰지 않은 이미지로 성능까지 출력
python scripts/09_inference.py --ckpt results/fedruler/fold_1/best.pth --images path/to/new_site_images \
    --calib labelled_50.csv --labels all_labels.csv --out predictions.csv
```

- `--images`: 이미지 폴더(하위 폴더 포함), 이미지 한 장, 또는 이미지 경로 열이 있는 CSV
- `--calib`, `--labels`: `image`와 `grade` 열이 있는 CSV. `Image name`, `Retinopathy grade`(IDRiD), `id_code`, `diagnosis`(APTOS) 같은 원래 열 이름도 읽습니다. 경로로 적으면 경로로, 파일 이름만 적으면 확장자를 뺀 이름으로 이미지를 찾습니다. IDRiD처럼 폴더마다 같은 파일 이름이 있으면 경로로 적어야 합니다.
- `--prior p0 p1 p2 p3 p4`: 등급 비율을 이미 알면 `--calib` 대신 쓸 수 있습니다.
- 재보정 경계는 입력한 이미지 전체의 점수 분위수로 정하므로, 새 기관 이미지를 한 번에 넣는 것이 좋습니다.
- 출력 CSV 열: `image`, `score`(ordinal 점수, CE 모델은 기대 등급), `grade_raw`(학습 때 경계), `p0`~`p4`, `grade`(최종 등급), `used_for_calib`
- CE 모델(FedAvg 등) checkpoint도 같은 명령으로 돌아갑니다. 기본은 기대 등급 Σ j·p_j를 점수로 보고 같은 분위수 재보정을 합니다(보고서 6.3절의 대조군과 같은 방식). `--ce-mode shift`를 주면 확률에 π̂/학습 비율을 곱하는 label shift 보정을 합니다.

확인 결과: IDRiD 516장에 fedruler fold 1 checkpoint를 돌리면 점수가 학습 때 저장한 출력과 거의 같았습니다(최대 차이 0.004, mixed precision 때문). 같은 50장으로 재보정한 QWK도 `07_recompute_posthoc.py`의 계산과 일치했습니다.

## 모델 가중치

checkpoint는 `results/<method>/fold_<k>/best.pth`에 저장되며 하나에 약 350MB입니다. 키는 `net`(state dict), `model`, `loss`, `train_prior`이고, ordinal 모델은 `theta_mean`, `theta_site`가 더 있습니다. GitHub 파일 크기 제한 때문에 저장소와 제출 ZIP에는 넣지 않았습니다. FedRuler(D) 5개 fold의 checkpoint는 [Releases](https://github.com/HenryPark62/dr-federated-recalibration/releases/tag/weights-v1)의 `weights-v1`에 `fedruler_fold1.pth` ~ `fedruler_fold5.pth`로 올려 두었습니다. 공개 저장소이므로 계정이나 로그인 없이 브라우저에서 바로 받을 수 있습니다.

- fold 1: https://github.com/HenryPark62/dr-federated-recalibration/releases/download/weights-v1/fedruler_fold1.pth
- fold 2: https://github.com/HenryPark62/dr-federated-recalibration/releases/download/weights-v1/fedruler_fold2.pth
- fold 3: https://github.com/HenryPark62/dr-federated-recalibration/releases/download/weights-v1/fedruler_fold3.pth
- fold 4: https://github.com/HenryPark62/dr-federated-recalibration/releases/download/weights-v1/fedruler_fold4.pth
- fold 5: https://github.com/HenryPark62/dr-federated-recalibration/releases/download/weights-v1/fedruler_fold5.pth

```bash
mkdir -p weights && curl -L -o weights/fedruler_fold1.pth https://github.com/HenryPark62/dr-federated-recalibration/releases/download/weights-v1/fedruler_fold1.pth
python scripts/09_inference.py --ckpt weights/fedruler_fold1.pth --images path/to/new_site_images --out predictions.csv
```

`gh` CLI가 있으면 `gh release download weights-v1 -R HenryPark62/dr-federated-recalibration -D weights`로 5개를 한 번에 받을 수 있습니다.

`07_recompute_posthoc.py`와 `08_make_figures.py`는 checkpoint 대신 fold 폴더의 `posthoc_meta.json`을 읽으므로 가중치 없이 돌아갑니다. 다른 방법(FedAvg 등)의 checkpoint는 `05_federated_cv.py`로 다시 학습해야 합니다.

## 참고

- 결과보고서: `report/결과보고서.docx`. 마크다운 원본(`report/결과보고서.md`)과 변환 스크립트(`report/build_docx.py`)는 저장소에 있습니다.
- 최종 발표 자료(`presentation/최종발표_박우진.pptx`)와 대본, 빌드 스크립트는 저장소에 있습니다. 발표 영상은 아이캠퍼스에 따로 제출했습니다.
- 제출용 ZIP: `python scripts/11_make_submission_zip.py --weights none` (공지 네 항목만, 약 1MB). `--scope full`이면 결과 CSV·그림·발표 자료·집계 스크립트까지 넣습니다. `--weights fold1`이면 FedRuler fold 1 가중치를 ZIP에 넣고(약 340MB), `--weights all`이면 5개 fold를 모두 넣습니다.
- 사용한 데이터셋과 비교 방법의 출처는 보고서 참고문헌에 정리했습니다.
- 각 데이터셋은 원래 배포처의 라이선스를 따릅니다. 저장소와 이 ZIP은 이미지를 재배포하지 않습니다.
