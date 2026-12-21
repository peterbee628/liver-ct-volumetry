"""Build CLAIM_checklist.docx (landscape, fixed column widths) from the Markdown source."""
import subprocess
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

SUB = Path(__file__).resolve().parents[1] / "submission"
out = SUB / "CLAIM_checklist.docx"
subprocess.run(["pandoc", str(SUB / "CLAIM_checklist.md"), "-f", "markdown+pipe_tables", "-o", str(out)], check=True)
d = Document(str(out))
for s in d.sections:
    s.orientation = WD_ORIENT.LANDSCAPE
    s.page_width, s.page_height = Inches(11), Inches(8.5)
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(s, m, Inches(0.6))
w = [0.4, 1.1, 2.5, 0.7, 2.3, 2.8]
for t in d.tables:
    t.autofit = False
    tblPr = t._tbl.tblPr
    for e in tblPr.findall(qn("w:tblW")):
        tblPr.remove(e)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(w) * 1440))); tw.set(qn("w:type"), "dxa"); tblPr.append(tw)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}"); el.set(qn("w:val"), "single"); el.set(qn("w:sz"), "4"); el.set(qn("w:color"), "999999"); b.append(el)
    tblPr.append(b)
    for gc, x in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), w):
        gc.set(qn("w:w"), str(int(x * 1440)))
    for row in t.rows:
        for c, x in zip(row.cells, w):
            c.width = Inches(x)
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8)
d.save(str(out))
print("wrote", out)
