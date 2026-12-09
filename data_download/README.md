# 데이터 다운로드 안내

이 프로젝트는 당뇨망막병증(DR) 5단계 등급(ICDR 0–4)이 매겨진 공개 안저 데이터셋 5개를 사용합니다.

| 데이터셋 | 이미지 수 | 출처 | 계정/절차 | 명령 |
|---|---:|---|---|---|
| APTOS 2019 | 3,662 (train) | [Kaggle 대회](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) | Kaggle 계정 + 대회 규칙 동의 | `download_data.py aptos` |
| DDR | 12,522 | [GitHub nkicsl/DDR-dataset](https://github.com/nkicsl/DDR-dataset) → Google Drive | 없음 (`pip install gdown`) | `download_data.py ddr` |
| Messidor-2 | 1,744 | 이미지: [ADCIS](https://www.adcis.net/en/third-party/messidor2/), 레이블: [Kaggle google-brain](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades) | 이미지 사용 신청서 필요 | `download_data.py messidor2` (레이블만 자동) |
| IDRiD | 516 | [IEEE DataPort](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid) | IEEE 무료 계정 | 수동 (`download_data.py idrid`가 절차 출력) |
| DeepDRiD | 2,000 | [GitHub deepdrdoc/DeepDRiD](https://github.com/deepdrdoc/DeepDRiD) (CC BY-SA 4.0) | 없음 | `download_data.py deepdrid` |

빠른 추론 확인만 할 때는 `download_data.py deepdrid_val`로 DeepDRiD validation 400장(약 210MB)과 정답 파일 `labels.csv`만 받을 수 있습니다. 사용법은 상위 README의 "빠른 확인"을 참고하세요.

## Kaggle 설정 (APTOS, Messidor-2 레이블)

1. `pip install kaggle`
2. kaggle.com → Settings → API → *Create New Token* → 받은 `kaggle.json`을 `~/.kaggle/` (Windows: `C:\Users\<사용자>\.kaggle\`)에 저장
3. APTOS는 대회 페이지에서 *Join / I understand and accept* 를 한 번 눌러야 다운로드됩니다.

## 다운로드 후

`configs/data_paths.json`의 경로를 받은 위치로 수정한 뒤 다음을 실행합니다.

```bash
python scripts/01_build_manifest_and_audit.py   # 전체 이미지 디코딩 검사 + 매니페스트
python scripts/02_dataset_figures.py            # 레이블 분포 / 샘플 그림
```
