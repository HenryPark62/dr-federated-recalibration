# 연합학습 당뇨망막병증 등급 분류: 외부 기관 등급 경계 재보정

AI융합데이터분석 개인 프로젝트 (박우진)

연합학습으로 만든 당뇨망막병증(DR) 등급 분류 모델을 학습에 참여하지 않은 기관에 적용하면 등급 순서는 유지되어도 등급 경계가 어긋납니다. 모델은 그대로 두고 새 기관 이미지 50장의 등급으로 경계만 다시 맞추는 방법(FedRuler)을 실험했습니다.

- 참여 기관(학습): APTOS 2019, DDR, Messidor-2 / 외부 기관(평가만): IDRiD, DeepDRiD
- Backbone: ConvNeXt-Base (ImageNet pretrained, 224×224), 참여 기관별 stratified 5-fold
- 자세한 방법과 해석은 `report/결과보고서.pdf`(같은 내용의 `.docx`도 함께 넣었습니다)에 있습니다.

## 제출 자료 대조표

| 공지 항목 | 위치 |
|---|---|
| 결과보고서 | `report/결과보고서.pdf`, `report/결과보고서.docx` |
| 학습 코드 | 전처리 `scripts/01_build_manifest_and_audit.py`, `scripts/03_cache_images.py` / 학습 `scripts/04_backbone_selection.py`, `scripts/05_federated_cv.py`, `src/fedruler/` |
| 추론 코드 | `scripts/09_inference.py` ([사용법](#추론)) |
| 실행에 필요한 자료 | `실행에 필요한 자료.txt` — [모델 가중치](#모델-가중치), [필요한 라이브러리](#필요한-라이브러리), [실행 순서](#실행-순서)를 한 파일로 옮겨 둠 |

- 코드와 보고서는 공개 저장소 https://github.com/HenryPark62/dr-federated-recalibration 에도 올려 두었습니다. 학습된 가중치는 그 저장소의 Releases에서 받습니다.
- 발표 영상은 공지대로 아이캠퍼스 과제함에 따로 제출했습니다.

## 빠른 확인 (약 3분)

학습 없이, 계정 없이 받을 수 있는 DeepDRiD validation 400장으로 추론까지 확인합니다. git이 필요합니다.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU 없으면: pip install torch torchvision
pip install -r requirements.txt
python data_download/download_data.py --dest data deepdrid_val
mkdir -p weights && curl -L -o weights/fedruler_fold1.pth https://github.com/HenryPark62/dr-federated-recalibration/releases/download/weights-v1/fedruler_fold1.pth
python scripts/09_inference.py --ckpt weights/fedruler_fold1.pth --images data/DeepDRiD_val/regular_fundus_images/regular-fundus-validation/Images --labels data/DeepDRiD_val/labels.csv --calib-n 50 --out predictions.csv
```

- `--calib-n 50`: 400장 중 50장으로 경계를 재보정하고 나머지 350장으로 성능을 냅니다.
- 출력 예: `grade_raw n=350 QWK 0.628` (학습 때 경계) → `grade n=350 QWK 0.737` (50장 재보정)
- 다운로드 데이터 약 210MB·30초, 가중치 350MB·1분. 추론은 RTX 5070 Ti 10초, CPU 1분.

## 모델 가중치

checkpoint 하나가 약 350MB라 저장소와 ZIP에는 넣지 않고 GitHub Releases에 올렸습니다. 공개 저장소라 계정이나 로그인 없이 브라우저나 `curl`로 바로 받습니다.

| 릴리스 | 내용 | 자산 이름 |
|---|---|---|
| [weights-v1](https://github.com/HenryPark62/dr-federated-recalibration/releases/tag/weights-v1) | FedRuler (제안 방법) 5-fold | `fedruler_fold1.pth` ~ `fedruler_fold5.pth` |
| [weights-baselines-v1](https://github.com/HenryPark62/dr-federated-recalibration/releases/tag/weights-baselines-v1) | FedAvg, FedProx, FedAdagrad, FedAdam, FedYogi, Centralized, Ordinal 공유 경계 각 5-fold | `fedavg_fold1.pth` 형식 |
| [weights-backbone-v1](https://github.com/HenryPark62/dr-federated-recalibration/releases/tag/weights-backbone-v1) | Backbone 선택 실험 12종 | `convnext_base_best.pth` 형식 |

```bash
# 한 개만 받기
curl -L -o weights/fedruler_fold1.pth https://github.com/HenryPark62/dr-federated-recalibration/releases/download/weights-v1/fedruler_fold1.pth

# gh CLI가 있으면 릴리스 통째로
gh release download weights-v1 -R HenryPark62/dr-federated-recalibration -D weights
```

- checkpoint 키: `net`(state dict), `model`, `loss`, `train_prior`. ordinal 모델은 `theta_mean`, `theta_site`가 더 있습니다.
- 추론은 checkpoint 하나만 있으면 됩니다. 보고서의 결과표와 그림은 저장소의 `results/`(모델 출력 npz, 요약 json·csv)만으로 학습 없이 다시 만들 수 있습니다 — [실행 순서](#실행-순서) 6~9번.

## 필요한 라이브러리

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

- 학습·평가에 쓴 환경: Python 3.11.9, PyTorch 2.8.0 (CUDA 12.8), timm 1.0.24, RTX 5070 Ti 16GB
- 2026-12-08에 같은 환경에서 아래 빠른 확인 절차를 처음부터 실행해 동작을 확인함
- 학습에는 이미지 캐시 약 3GB를 메모리에 올립니다. 추론은 GPU 없이도 됩니다.

## 데이터 준비

데이터셋은 각자 라이선스가 있어 포함하지 않았습니다. 받는 방법은 `data_download/README.md`에 있습니다.

```bash
python data_download/download_data.py aptos      # Kaggle API 필요
python data_download/download_data.py ddr
python data_download/download_data.py messidor2  # 이미지는 ADCIS 신청 필요, 레이블만 자동
python data_download/download_data.py idrid      # IEEE DataPort 수동 다운로드 절차 출력
python data_download/download_data.py deepdrid
```

받은 뒤 `configs/data_paths.json`의 경로를 자기 환경에 맞게 고칩니다. 실험 설정은 `configs/experiment.yaml`에 있습니다.

## 실행 순서

| 순서 | 명령 | 내용 | ZIP |
|---|---|---|---|
| 1 | `python scripts/01_build_manifest_and_audit.py` | 전처리: 이미지 목록 생성, 디코딩 확인 | O |
| 2 | `python scripts/02_dataset_figures.py` | 데이터셋 분포/샘플 그림 | 저장소 |
| 3 | `python scripts/03_cache_images.py` | 전처리: 224×224 캐시 생성 | O |
| 4 | `python scripts/04_backbone_selection.py` | 학습: backbone 12종 비교 | O |
| 5 | `python scripts/05_federated_cv.py --methods fedruler ordinal_shared fedavg centralized fedprox fedadagrad fedadam fedyogi` | 학습: 5-fold 연합학습 + 외부 기관 출력 저장 | O |
| 6 | `python scripts/07_recompute_posthoc.py` | 저장된 출력으로 재보정 다시 계산 | 저장소 |
| 7 | `python scripts/06_summarize.py` | 요약표, paired t-test (Holm) | 저장소 |
| 8 | `python scripts/08_make_figures.py` | 보고서 그림 | 저장소 |
| 9 | `python scripts/10_bootstrap_ci.py` | bootstrap 95% 신뢰구간 | 저장소 |

- 5번이 가장 오래 걸립니다(8개 방법 × 5-fold에 약 16시간). 끝난 fold는 건너뛰므로 중간에 멈춰도 이어서 돌아갑니다. 동작만 보려면 `--methods fedavg --smoke`.
- 6~9번은 5번이 남긴 출력만 쓰므로 GPU가 필요 없고, 그 출력이 저장소의 `results/`에 들어 있어 학습을 건너뛰고 바로 돌릴 수 있습니다. 결과 집계 단계라 제출 ZIP에는 넣지 않았습니다. 그림 1만 manifest와 이미지 캐시가 필요합니다.
- 스크립트 번호는 만든 순서라서 06과 07은 실행 순서와 번호가 반대입니다.

## 추론

`scripts/09_inference.py`는 checkpoint 하나로 이미지 폴더의 등급을 예측합니다. 전처리는 학습과 같습니다(RGB, 224×224 bilinear resize, ImageNet 정규화).

```bash
# 학습 때 경계 그대로
python scripts/09_inference.py --ckpt weights/fedruler_fold1.pth --images path/to/images --out predictions.csv

# 50장 등급으로 경계 재보정
python scripts/09_inference.py --ckpt weights/fedruler_fold1.pth --images path/to/images --calib labelled_50.csv --out predictions.csv

# 정답이 있으면 재보정에 쓰지 않은 이미지로 성능까지 출력
python scripts/09_inference.py --ckpt weights/fedruler_fold1.pth --images path/to/images --calib labelled_50.csv --labels all_labels.csv --out predictions.csv
```

| 옵션 | 설명 |
|---|---|
| `--images` | 이미지 폴더(하위 폴더 포함), 이미지 한 장, 또는 이미지 경로 열이 있는 CSV |
| `--calib`, `--labels` | `image`, `grade` 열이 있는 CSV. IDRiD·APTOS의 원래 열 이름도 읽습니다 |
| `--calib-n N` | `--labels`에서 N장을 무작위로 골라 재보정에 쓰고 나머지로 평가 |
| `--prior p0 … p4` | 등급 비율을 이미 알 때 `--calib` 대신 사용 |
| `--ce-mode shift` | CE 모델에 분위수 재보정 대신 label shift 보정 적용 |

- 출력 CSV 열: `image`, `score`, `grade_raw`(학습 때 경계), `p0`~`p4`, `grade`(최종), `used_for_calib`
- 재보정 경계는 입력한 이미지 전체의 점수 분위수로 정하므로 새 기관 이미지를 한 번에 넣는 것이 좋습니다.
- CE 모델(FedAvg 등) checkpoint도 같은 명령으로 돌아갑니다. 기대 등급 Σ j·p_j를 점수로 씁니다.

## 주요 결과

외부 기관 QWK, 5-fold 평균 ± 표준편차. 50장 방식은 무작위 추출 200회 평균이고 레이블로 쓴 50장은 평가에서 뺐습니다. 굵은 값은 열별 최고(상한 제외)입니다.

| 방법 | IDRiD | DeepDRiD |
|---|---|---|
| Centralized | 0.676 ± 0.068 | 0.596 ± 0.033 |
| FedAvg | 0.660 ± 0.033 | 0.669 ± 0.071 |
| FedProx | 0.681 ± 0.010 | 0.705 ± 0.040 |
| FedAvg + 50장 label shift 보정 | 0.671 ± 0.029 | 0.689 ± 0.073 |
| FedAvg + 50장 분위수 재보정 | 0.806 ± 0.015 | **0.787 ± 0.026** |
| Ordinal, 공유 경계 | 0.679 ± 0.020 | 0.647 ± 0.038 |
| Ordinal, 기관별 경계 | 0.698 ± 0.025 | 0.662 ± 0.068 |
| Ordinal, 공유 경계 + 50장 재보정 | **0.813 ± 0.014** | 0.771 ± 0.021 |
| Ordinal, 기관별 경계 + 50장 재보정 (FedRuler) | 0.812 ± 0.014 | 0.784 ± 0.014 |
| Ordinal, 기관별 경계 + 실제 등급 비율 (상한) | 0.826 ± 0.017 | 0.807 ± 0.018 |
| Ordinal, 기관별 경계 + 레이블 없는 EM (실패) | 0.360 ± 0.051 | 0.296 ± 0.141 |

- 향상은 분위수 재보정 단계에서 나왔습니다. FedAvg의 기대 등급에 같은 50장 재보정을 해도 FedRuler와 차이가 없었습니다(IDRiD +0.006, DeepDRiD −0.003, 둘 다 p_holm = 1.0). 같은 50장을 쓴 label shift 보정은 +0.00~0.03에 그쳤습니다.
- ordinal 학습과 기관별 경계의 추가 효과는 유의하지 않았습니다(Holm 보정 p: IDRiD 1.000, DeepDRiD 0.945).
- 의뢰가 필요한 DR(2등급 이상) 판정은 재보정 후 민감도 0.91 / 특이도 0.84, 재보정 전 FedAvg는 0.98 / 0.55입니다(IDRiD).
- 전체 표, bootstrap 신뢰구간, Holm 보정 paired t-test는 결과보고서 6장에 실려 있습니다.

## 폴더 구조 (제출 ZIP)

```
report/결과보고서.pdf/.docx      결과보고서
configs/                          experiment.yaml (실험 설정), data_paths.json (데이터 경로)
data_download/                    데이터셋 다운로드 코드와 안내
src/fedruler/                     data, model, federated, metrics, posthoc
scripts/                          01·03 전처리, 04·05 학습, 09 추론
실행에 필요한 자료.txt            가중치 다운로드, 라이브러리, 실행 순서
README.md, requirements.txt       전체 안내, 라이브러리 목록
```

저장소에는 결과 집계·그림·통계 스크립트(02·06·07·08·10번), 보고서 마크다운 원본, 그리고 학습이 남긴 `results/`(모델 출력과 요약, 2.3MB)가 더 있습니다. 가중치(`*.pth`)와 이미지 캐시는 용량 때문에 Releases로 분리했습니다.

## 참고

- 제출용 ZIP 재생성: `python scripts/11_make_submission_zip.py --weights none` (네 항목만, 약 1MB). `--weights fold1|all`이면 가중치까지 넣습니다.
- 사용한 데이터셋과 비교 방법의 출처는 보고서 참고문헌에 있습니다.
- 각 데이터셋은 원래 배포처의 라이선스를 따릅니다. 저장소와 ZIP은 이미지를 재배포하지 않습니다.
