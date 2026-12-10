"""Build the course submission ZIP: report, training/inference code, weights, data download code, run order (README).

Usage: python scripts/11_make_submission_zip.py [--scope submission|full] [--weights fold1|all|none] [--out ...]
Weights are stored at their original paths (results/fedruler/fold_k/best.pth), so the README commands work unchanged.
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 과제 공지의 네 항목만 담는 제출용 구성
INCLUDE = [
    "README.md",                                   # 실행 순서, 가중치 다운로드 방법
    "requirements.txt",                            # 필요한 라이브러리
    "configs/experiment.yaml", "configs/data_paths.json",
    "data_download/*",                             # 데이터셋 받는 방법
    "report/결과보고서.docx", "report/결과보고서.pdf",   # 결과보고서 (docx와 PDF)
    "실행에 필요한 자료.txt",                      # 가중치 다운로드, 라이브러리, 실행 순서
    "src/__init__.py", "src/fedruler/*.py",        # 학습·추론 공용 모듈
    "scripts/01_build_manifest_and_audit.py",      # 전처리
    "scripts/03_cache_images.py",                  # 전처리
    "scripts/04_backbone_selection.py",            # 학습 (backbone 선택)
    "scripts/05_federated_cv.py",                  # 학습 (연합학습 5-fold)
    "scripts/09_inference.py",                     # 추론
]

# 결과 집계·그림·발표 자료까지 넣는 전체 구성 (--scope full)
INCLUDE_FULL = INCLUDE + [
    "report/결과보고서.md", "report/build_docx.py", "figures/*.png",
    "presentation/최종발표_박우진.pptx", "presentation/최종발표대본.md",
    "presentation/src/build_final_deck.py", "presentation/src/final_notes.json",
    "scripts/02_dataset_figures.py", "scripts/06_summarize.py", "scripts/07_recompute_posthoc.py",
    "scripts/08_make_figures.py", "scripts/10_bootstrap_ci.py", "scripts/11_make_submission_zip.py",
    "results/*.csv", "results/backbone_selection/*.csv", "results/backbone_selection/*.json",
    "results/*/fold_*/summary.json", "results/*/fold_*/history.csv", "results/*/fold_*/posthoc_meta.json",
    "results/*/fold_*/outputs_*.npz",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", choices=["fold1", "all", "none"], default="fold1")
    ap.add_argument("--scope", choices=["submission", "full"], default="submission",
                    help="submission: 공지 네 항목만, full: 결과·그림·발표 자료 포함")
    ap.add_argument("--out", default=str(ROOT / "submission" / "AI융합데이터분석_박우진.zip"))
    a = ap.parse_args()
    patterns = INCLUDE if a.scope == "submission" else INCLUDE_FULL
    files = sorted({p for pat in patterns for p in ROOT.glob(pat) if p.is_file() and "__pycache__" not in p.parts})
    if a.weights != "none":
        folds = [1] if a.weights == "fold1" else [1, 2, 3, 4, 5]
        files += [ROOT / f"results/fedruler/fold_{k}/best.pth" for k in folds]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            rel = f.relative_to(ROOT).as_posix()
            z.write(f, rel, compress_type=zipfile.ZIP_STORED if f.suffix == ".pth" else zipfile.ZIP_DEFLATED)
    print(f"wrote {out} ({len(files)} files, {out.stat().st_size / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
