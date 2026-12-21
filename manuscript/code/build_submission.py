#!/usr/bin/env python3
"""Build the submission manuscript and supplementary material: Manuscript.docx + Supplementary.docx."""
import subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from build_manuscript import reference_docx, table_md, MS, FIG, BUILD  # noqa
from docx import Document
from docx.enum.text import WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

SUB = MS / "submission"
PB = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```'


def tidy_tables(path):
    d = Document(str(path))
    for t in d.tables:
        b = OxmlElement("w:tblBorders")
        for edge in ("top", "bottom", "insideH"):
            e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "808080"); b.append(e)
        t._tbl.tblPr.append(b)
        for i, row in enumerate(t.rows):
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                    p.paragraph_format.space_after = Pt(0)
                    for r in p.runs:
                        r.font.size = Pt(9); r.font.bold = r.font.bold or i == 0
    d.save(str(path))


def build(src_md: Path, out: Path, repl: dict, figures=None):
    s = src_md.read_text()
    for k, v in repl.items():
        s = s.replace(k, v)
    if figures:
        s += f"\n{PB}\n\n# Figures\n\n"
        for lab, fn in figures:
            s += f"**{lab}**\n\n![]({FIG / (fn + '.png')}){{width=100%}}\n\n{PB}\n\n"
    s = s.replace("\\newpage", PB)
    md = BUILD / (out.stem + ".md"); md.write_text(s)
    ref = BUILD / "reference.docx"; reference_docx(ref)
    subprocess.run(["pandoc", str(md), "-f", "markdown+superscript+pipe_tables", "-o", str(out), "--reference-doc", str(ref)], check=True)
    tidy_tables(out)
    subprocess.run(["zip", "-qd", str(out), "*/"], check=False, capture_output=True)
    print("wrote", out)


ren = {"Table 3.": "Table 3", "Table 1.": "Table 1", "Table 2.": "Table 2", "Table 4.": "Table 4"}
def t(n, new_label=None):
    x = table_md(n)
    if new_label:
        x = x.replace(f"**Table {n}.", f"**{new_label}")
    return x

build(SUB / "manuscript.md", SUB / "Manuscript.docx",
      {f"{{{{TABLE{n}}}}}": t(n) for n in range(1, 5)},
      [("Fig. 1", "Figure1_pipeline"), ("Fig. 2", "Figure2_volume_validation"),
       ("Fig. 3", "Figure3_steatosis_simulation"), ("Fig. 4", "Figure4_unifesp_classification")])
def tsup(stem):
    f = MS / "tables" / f"{stem}.md"
    if not f.exists():
        return f"[{stem} pending]"
    lines = f.read_text().strip().splitlines()
    return f"{lines[0]}\n\n" + "\n".join(lines[2:]) + "\n"


build(SUB / "Supplementary.md", SUB / "Supplementary.docx",
      {"{{TABLE5}}": t(5, "Supplementary Table S1."), "FIGS1": str(FIG / "FigureS1_fast_vs_normal.png"),
       "{{TABLES2}}": tsup("TableS2_ablation_calibration"), "{{TABLES3}}": tsup("TableS3_measurement_settings"),
       "FIGS2": str(FIG / "FigureS2_calibration.png")})
