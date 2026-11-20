"""Build the course submission ZIP: report, training/inference code, weights, data download code, run order (README).

Usage: python scripts/11_make_submission_zip.py [--weights fold1|all|none] [--out submission/AI융합데이터분석_박우진.zip]
Weights are stored at their original paths (results/fedruler/fold_k/best.pth), so the README commands work unchanged.
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = [
    "README.md", "requirements.txt", "configs/experiment.yaml", "configs/data_paths.json",
    "src/__init__.py", "src/fedruler/*.py", "scripts/*.py", "scripts/*.sh", "data_download/*",
    "report/결과보고서_초안.md", "report/결과보고서_초안.docx", "report/build_docx.py", "figures/*.png",
    "presentation/최종발표_박우진.pptx", "presentation/최종발표대본.md", "presentation/src/build_final_deck.py",
    "presentation/src/final_notes.json",
    "results/*.csv", "results/backbone_selection/*.csv", "results/backbone_selection/*.json",
    "results/*/fold_*/summary.json", "results/*/fold_*/history.csv", "results/*/fold_*/posthoc_meta.json",
    "results/*/fold_*/outputs_*.npz",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", choices=["fold1", "all", "none"], default="fold1")
    ap.add_argument("--out", default=str(ROOT / "submission" / "AI융합데이터분석_박우진.zip"))
    a = ap.parse_args()
    files = sorted({p for pat in INCLUDE for p in ROOT.glob(pat) if p.is_file() and "__pycache__" not in p.parts})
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
