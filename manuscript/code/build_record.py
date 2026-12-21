#!/usr/bin/env python3
"""Build docs/project_record_zh.docx (CJK font) from its Markdown source."""
import subprocess, tempfile
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
MS = Path(__file__).resolve().parents[2]
ref = Path(tempfile.gettempdir()) / "reference_zh.docx"
subprocess.run(["pandoc", "-o", str(ref), "--print-default-data-file", "reference.docx"], check=True)
d = Document(str(ref))
for st in d.styles:
    try: f = st.font
    except AttributeError: continue
    rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None: rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in list(rf.attrib):
        if "heme" in a: del rf.attrib[a]
    for a in ("w:ascii", "w:hAnsi", "w:cs"): rf.set(qn(a), "Times New Roman")
    rf.set(qn("w:eastAsia"), "WenQuanYi Zen Hei")
    if st.name in ("Normal", "Body Text", "First Paragraph", "Compact"): f.size = Pt(10.5)
    if st.name.startswith("Heading"): f.color.rgb = None
for s in d.sections: s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2)
d.save(str(ref))
src = MS / "docs" / "project_record_zh.md"; out = src.with_suffix(".docx")
subprocess.run(["pandoc", str(src), "-f", "markdown+superscript+pipe_tables", "-o", str(out), "--reference-doc", str(ref)], check=True)
d = Document(str(out))
for t in d.tables:
    b = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "4"); x.set(qn("w:color"), "999999"); b.append(x)
    t._tbl.tblPr.append(b)
    for i, row in enumerate(t.rows):
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs: r.font.size = Pt(9); r.font.bold = r.font.bold or i == 0
d.save(str(out)); print("wrote", out)
