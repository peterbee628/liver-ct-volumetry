#!/usr/bin/env python3
"""Assemble the submission manuscript (.docx) from manuscript_source.md + generated tables and figures.

Steps: insert tables -> append embedded figure pages -> pandoc (with a journal-style reference.docx:
Times New Roman 12 pt, double spacing, 1-inch margins, page numbers) -> manuscript/Manuscript.docx
Usage: python manuscript/code/build_manuscript.py
"""
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

MS = Path(__file__).resolve().parents[1]
TAB, FIG, BUILD = MS / "tables", MS / "figures", MS / "build"
BUILD.mkdir(exist_ok=True)


def reference_docx(path: Path):
    raw = subprocess.run(["pandoc", "-o", str(path), "--print-default-data-file", "reference.docx"], check=True)
    d = Document(str(path))
    for st in d.styles:
        try:
            f = st.font
        except AttributeError:
            continue
        f.name = "Times New Roman"
        rpr = st.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts"); rpr.append(rfonts)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rfonts.get(qn(a)) is not None:
                del rfonts.attrib[qn(a)]
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(a), "Times New Roman")
        if st.name in ("Normal", "Body Text", "First Paragraph", "Compact"):
            f.size = Pt(12)
            pf = st.paragraph_format
            pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE
            pf.space_after = Pt(0)
        if st.name.startswith("Heading"):
            f.color.rgb = None; f.bold = True
            f.size = Pt({"Heading 1": 14, "Heading 2": 12, "Heading 3": 12}.get(st.name, 12))
            st.paragraph_format.space_before = Pt(12); st.paragraph_format.space_after = Pt(6)
            st.paragraph_format.keep_with_next = True
        if st.name == "Title":
            f.size = Pt(16); f.bold = True; f.color.rgb = None
    for s in d.sections:
        s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Inches(1)
        # page number in footer
        p = s.footer.paragraphs[0]; p.alignment = 1
        r = p.add_run()
        for t, txt in (("begin", None), (None, "PAGE"), ("end", None)):
            if t:
                e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t); r._r.append(e)
            else:
                e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)
    d.save(str(path))


def table_md(n: int) -> str:
    f = next(TAB.glob(f"Table{n}_*.md"))
    lines = f.read_text().strip().splitlines()
    title, body = lines[0], lines[2:]
    return f"{title}\n\n" + "\n".join(body) + "\n"


def main():
    src = (MS / "manuscript_source.md").read_text()
    for n in range(1, 6):
        src = src.replace(f"{{{{TABLE{n}}}}}", table_md(n))
    figs = [("Figure 1", "Figure1_pipeline"), ("Figure 2", "Figure2_volume_validation"),
            ("Figure 3", "Figure3_steatosis_simulation"), ("Figure 4", "Figure4_unifesp_classification"),
            ("Supplementary Figure S1", "FigureS1_fast_vs_normal")]
    src += "\n\\newpage\n\n# Figures\n\n"
    for lab, fn in figs:
        src += f"**{lab}**\n\n![]({FIG / (fn + '.png')}){{width=100%}}\n\n\\newpage\n\n"
    # pandoc: turn \newpage into a docx page break
    src = src.replace("\\newpage", '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```')
    md = BUILD / "manuscript_full.md"; md.write_text(src)
    ref = BUILD / "reference.docx"; reference_docx(ref)
    out = MS / "Manuscript.docx"
    subprocess.run(["pandoc", str(md), "-f", "markdown+superscript+pipe_tables", "-o", str(out),
                    "--reference-doc", str(ref)], check=True)
    # tidy tables: small font, single spacing, borders
    d = Document(str(out))
    for t in d.tables:
        t.style = d.styles["Table"] if "Table" in [s.name for s in d.styles] else t.style
        tblPr = t._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "bottom", "insideH"):
            e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "808080")
            borders.append(e)
        tblPr.append(borders)
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                    p.paragraph_format.space_after = Pt(0)
                    for r in p.runs:
                        r.font.size = Pt(9)
        for c in t.rows[0].cells:
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.bold = True
    d.save(str(out))
    words = len(re.findall(r"\b\w+\b", src.split("# Introduction")[1].split("# Data and code availability")[0]))
    print(f"wrote {out}  (main-text words ≈ {words})")


if __name__ == "__main__":
    main()
