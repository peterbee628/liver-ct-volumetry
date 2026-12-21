"""Word-level before/after comparison (red strikethrough = deleted, blue underline = inserted) as DOCX."""
import difflib, re, sys
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.section import WD_ORIENT

def paras(path):
    t = open(path, encoding="utf-8").read()
    t = t.split("# References")[0] if "# References" in t else t
    t = re.sub(r"^---.*?---\n", "", t, flags=re.S)
    return [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip() and p.strip() != "\\newpage"]

def clean(s):
    s = re.sub(r"^#+ ", "", s, flags=re.M)
    return re.sub(r"\*\*|\*|`|\^|\\", "", s)

def add_diff(doc, a, b):
    p = doc.add_paragraph()
    aw, bw = re.findall(r"\S+|\s+", clean(a)), re.findall(r"\S+|\s+", clean(b))
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw, autojunk=False).get_opcodes():
        if op == "equal":
            p.add_run("".join(aw[i1:i2]))
            continue
        if op in ("delete", "replace"):
            r = p.add_run("".join(aw[i1:i2])); r.font.strike = True; r.font.color.rgb = RGBColor(0xC0, 0, 0)
        if op in ("insert", "replace"):
            r = p.add_run("".join(bw[j1:j2])); r.font.underline = True; r.font.color.rgb = RGBColor(0, 0x40, 0xC0)

def build(pairs, out):
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10.5)
    doc.add_heading("Before/after comparison of English editing", 0)
    doc.add_paragraph("Red strikethrough = deleted; blue underline = inserted; black = unchanged. "
                      "References are unchanged and omitted. Tables 1–4 are inserted at build time; only the Table 2–4 title changes are listed at the end.")
    for title, old, new in pairs:
        doc.add_heading(title, 1)
        A, B = paras(old), paras(new)
        sm = difflib.SequenceMatcher(None, A, B, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                for x in A[i1:i2]:
                    doc.add_paragraph(clean(x))
            elif op == "replace":
                n = max(i2 - i1, j2 - j1)
                for k in range(n):
                    a = A[i1 + k] if i1 + k < i2 else ""
                    b = B[j1 + k] if j1 + k < j2 else ""
                    add_diff(doc, a, b)
            elif op == "delete":
                for x in A[i1:i2]: add_diff(doc, x, "")
            else:
                for x in B[j1:j2]: add_diff(doc, "", x)
    doc.add_heading("Table titles", 1)
    for a, b in [
        ("Table 2. PDFF estimation and grading on simulated steatosis (20 CTs × 11 PDFF levels per scenario)",
         "Table 2. PDFF estimation and grading in simulated steatosis (20 CTs × 11 PDFF levels per scenario)"),
        ("Table 3. Characteristics of the UNIFESP training cohort (patient level; values are median (IQR) unless stated)",
         "Table 3. Characteristics of the UNIFESP training cohort (patient level; values are median (IQR) unless otherwise stated)"),
        ("Table 4. Agreement with the label liver attenuation lower than spleen in 226 UNIFESP patients",
         "Table 4. Agreement of fixed rules and learned models with the liver-lower-than-spleen label in 226 UNIFESP patients")]:
        add_diff(doc, a, b)
    doc.save(out)

if __name__ == "__main__":
    S, E, O = sys.argv[1], sys.argv[2], sys.argv[3]
    build([("Manuscript", f"{S}/manuscript_prepolish.md", f"{E}/manuscript.md"),
           ("Supplementary Material", f"{S}/Supplementary_prepolish.md", f"{E}/Supplementary.md"),
           ("Cover letter", f"{S}/Cover_prepolish.md", f"{E}/Cover_Letter.md")], O)
    print("wrote", O)
