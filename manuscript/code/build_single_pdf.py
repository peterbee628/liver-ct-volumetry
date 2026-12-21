#!/usr/bin/env python3
"""Build a single-file PDF of the manuscript (figures and tables inline, 1.15 spacing) from manuscript.md."""
import re, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from build_manuscript import reference_docx, table_md, MS, FIG, BUILD  # noqa
from build_submission import tidy_tables  # noqa  (importing build_submission also rebuilds the DOCX files)
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_LINE_SPACING

SUB = MS / "submission"; OUT = MS / "single_pdf"; OUT.mkdir(exist_ok=True)
s = (SUB / "manuscript.md").read_text()

# title page: code link instead of article type
s = s.replace("**Article type:** Original Article",
              "**Code:** https://github.com/peterbee628/liver-ct-volumetry")

# figure legends -> inline figures
leg_txt = s.split("# Figure legends", 1)[1]
s = s.split("\\newpage\n\n# Figure legends", 1)[0] if "\\newpage\n\n# Figure legends" in s else s.split("# Figure legends", 1)[0]
legs = dict(re.findall(r"\*\*(Fig\. \d)\*\* (.+)", leg_txt))
fig = lambda lab, fn: f"\n![]({FIG / (fn + '.png')}){{width=100%}}\n\n**{lab}** {legs[lab]}\n\n"
anchors = [("## Experiment 1: volumetry", "Fig. 1", "Figure1_pipeline"),
           ("## Simulated steatosis", "Fig. 2", "Figure2_volume_validation"),
           ("## Agreement with liver–spleen labels in UNIFESP", "Fig. 3", "Figure3_steatosis_simulation"),
           ("# Discussion", "Fig. 4", "Figure4_unifesp_classification")]
for a, lab, fn in anchors:
    assert s.count(a) == 1, a
    s = s.replace(a, fig(lab, fn) + a)
for n in range(1, 5):
    s = s.replace(f"{{{{TABLE{n}}}}}", table_md(n))
s = s.replace("\\newpage\n", "", 1)          # no page break after the title block
s = s.replace("\\newpage", "")
s = s.replace("Supplementary Methods", "Supplementary Methods (ESM)") if False else s

md = BUILD / "Manuscript_single.md"; md.write_text(s)
ref = BUILD / "reference.docx"; reference_docx(ref)
docx = OUT / "Manuscript_single.docx"
subprocess.run(["pandoc", str(md), "-f", "markdown+superscript+pipe_tables", "-o", str(docx), "--reference-doc", str(ref)], check=True)
tidy_tables(docx)
d = Document(str(docx))
for p in d.paragraphs:
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE; pf.line_spacing = 1.15; pf.space_after = Pt(6)
d.save(str(docx))
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT), str(docx)], check=True, capture_output=True)
print("wrote", OUT / "Manuscript_single.pdf")
