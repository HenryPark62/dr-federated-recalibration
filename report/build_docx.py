"""Convert report/결과보고서.md to .docx (python-docx; headings, lists, tables, figures, simple LaTeX).

Usage: python report/build_docx.py [input.md] [output.docx]
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "결과보고서.md"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else SRC.with_suffix(".docx")
FONT = "맑은 고딕"
INK = RGBColor(0x34, 0x3A, 0x46)

GREEK = {r"\theta": "θ", r"\pi": "π", r"\sigma": "σ", r"\le": "≤", r"\mid": "|", r"\dots": "…", r"\cdot": "·",
         r"\sum": "Σ", r"\quad": "   ", r"\big(": "(", r"\big)": ")", r"\big": ""}


def latex_runs(expr):
    """Very small LaTeX -> [(text, 'sub'|'sup'|None)] for the formulas in the report."""
    e = expr
    e = re.sub(r"\\hat\\(theta|pi)", lambda m: {"theta": "θ̂", "pi": "π̂"}[m.group(1)], e)
    for k in sorted(GREEK, key=len, reverse=True):
        e = e.replace(k, GREEK[k])
    e = e.replace("{", "\x01").replace("}", "\x02")
    out, i = [], 0
    while i < len(e):
        c = e[i]
        if c in "_^":
            kind = "sub" if c == "_" else "sup"
            if i + 1 < len(e) and e[i + 1] == "\x01":
                depth, j = 1, i + 2
                while depth:
                    depth += {"\x01": 1, "\x02": -1}.get(e[j], 0)
                    j += 1
                out.append((e[i + 2:j - 1].replace("\x01", "").replace("\x02", ""), kind))
                i = j
            else:
                out.append((e[i + 1], kind))
                i += 2
            continue
        if c not in "\x01\x02":
            if out and out[-1][1] is None:
                out[-1] = (out[-1][0] + c, None)
            else:
                out.append((c, None))
        i += 1
    return out


def set_font(run, size=None, bold=None, italic=None, mono=False):
    run.font.name = "Consolas" if mono else FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def add_inline(p, text, size=10.5, bold=False):
    """**bold**, `code`, $math$ inside a paragraph."""
    for tok in re.split(r"(\*\*.+?\*\*|`[^`]+`|\$[^$]+\$)", text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            add_inline(p, tok[2:-2], size, True)
        elif tok.startswith("`"):
            r = p.add_run(tok[1:-1])
            set_font(r, size - 1, bold, mono=True)
        elif tok.startswith("$"):
            for t, kind in latex_runs(tok[1:-1]):
                r = p.add_run(t)
                set_font(r, size, bold, italic=kind is None and t.strip().isalpha() and len(t.strip()) <= 2)
                r.font.name = "Cambria Math"  # 결합 악센트를 글자 위에 제대로 올림
                r.font.subscript = kind == "sub"
                r.font.superscript = kind == "sup"
        else:
            tok = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", tok)  # links -> text
            r = p.add_run(tok)
            set_font(r, size, bold)


def para(doc, text="", style=None, size=10.5, align=None, space_after=4):
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.25
    if align:
        p.alignment = align
    if text:
        add_inline(p, text, size)
    return p


def table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
    n = max(len(r) for r in cells)
    t = doc.add_table(rows=len(cells), cols=n)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True  # 열 너비를 내용에 맞춤 (고정 등분이면 글자 많은 열만 줄바꿈이 심해짐)
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "autofit")
    t._tbl.tblPr.append(lay)
    for i, row in enumerate(t.rows):  # keep each row whole; repeat the header when a table breaks
        trPr = row._tr.get_or_add_trPr()
        for tag in (("w:cantSplit",) if i else ("w:cantSplit", "w:tblHeader")):
            el = OxmlElement(tag)
            el.set(qn("w:val"), "true")
            trPr.append(el)
    for i, r in enumerate(cells):
        for j in range(n):
            c = t.cell(i, j)
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            if i < 2 or (len(t.rows) <= 8 and i < len(t.rows) - 1):
                p.paragraph_format.keep_with_next = True  # 작은 표는 통째로, 큰 표는 머리행과 첫 행을 붙임
            add_inline(p, r[j] if j < len(r) else "", 9, bold=(i == 0))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def main():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.font.size = Pt(10.5)
    for lvl, size in [(1, 15), (2, 13), (3, 11.5)]:
        h = doc.styles[f"Heading {lvl}"]
        h.font.name = FONT
        h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        h.font.size = Pt(size)
        h.font.color.rgb = INK
        h.font.bold = True

    i, first_h1 = 0, True
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s or s == "---":
            i += 1
            continue
        if s.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            table(doc, block)
            continue
        m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", s)
        if m:
            img = (SRC.parent / m.group(1)).resolve()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True  # the caption follows; never split them
            p.add_run().add_picture(str(img), width=Cm(16))
            i += 1
            continue
        if s.startswith("$$") and s.endswith("$$"):
            p = para(doc, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)
            add_inline(p, "$" + s[2:-2] + "$", 11.5)
            i += 1
            continue
        h = re.match(r"(#{1,3}) (.*)", s)
        if h:
            lvl = len(h.group(1))
            if lvl == 1 and first_h1:
                p = para(doc, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
                r = p.add_run(h.group(2))
                set_font(r, 18, True)
                first_h1 = False
                i += 1
                while i < len(lines) and not lines[i].startswith("#"):  # 부제와 이름도 제목과 같은 정렬
                    s2 = lines[i].strip()
                    i += 1
                    if not s2:
                        continue
                    if s2 == "---":
                        break
                    para(doc, f"**{s2}**", align=WD_ALIGN_PARAGRAPH.CENTER, size=11)
                continue
            hp = doc.add_heading(h.group(2), level=lvl)
            hp.paragraph_format.keep_with_next = True  # 제목만 페이지 끝에 남지 않게
            i += 1
            continue
        if s.startswith("> "):
            p = para(doc, s[2:])
            p.paragraph_format.left_indent = Cm(1)
            i += 1
            continue
        b = re.match(r"(\s*)- (.*)", ln)
        if b:
            p = para(doc, b.group(2), style="List Bullet" if not b.group(1) else "List Bullet 2", space_after=2)
            i += 1
            continue
        n = re.match(r"\d+\. (.*)", s)
        if n:
            para(doc, n.group(1), style="List Number", space_after=2)
            i += 1
            continue
        cap = re.match(r"\*\*(표|그림) \d+\.\*\*", s)
        if cap:  # 표 캡션은 표 앞, 그림 캡션은 그림 뒤에 옴
            is_table = cap.group(1) == "표"
            p = para(doc, s, size=9.5, space_after=2 if is_table else 10,
                     align=None if is_table else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.keep_with_next = is_table
            if is_table:  # 10행 넘는 표는 새 페이지에서 시작해 머리행만 남는 쪽을 없앰
                nxt = i + 1
                while nxt < len(lines) and not lines[nxt].strip().startswith("|"):
                    nxt += 1
                rows = 0
                while nxt + rows < len(lines) and lines[nxt + rows].strip().startswith("|"):
                    rows += 1
                if rows > 10:  # 바로 앞이 제목이면 제목째 넘겨 제목만 남는 쪽을 없앰
                    tgt, k = p, len(doc.paragraphs) - 2
                    while k >= 0 and doc.paragraphs[k].style.name.startswith("Heading"):
                        tgt, k = doc.paragraphs[k], k - 1
                    tgt.paragraph_format.page_break_before = True
            p.paragraph_format.keep_together = True
            i += 1
            continue
        if re.match(r"\[\d+\] ", s):  # references
            para(doc, s, size=9, space_after=1)
            i += 1
            continue
        para(doc, s)
        i += 1
    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
