"""Convert REPORT.md into REPORT.docx (Word), with its tables and figures.

    python tools/report_to_docx.py

Handles the Markdown the report uses: headings, paragraphs, bullet / numbered lists,
tables, images, code blocks, and **bold**, *italic* and `code` inline.
"""
import os
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, DST = os.path.join(ROOT, "REPORT.md"), os.path.join(ROOT, "REPORT.docx")
FONT, MONO = "Calibri", "Consolas"
DARK = RGBColor(0x1F, 0x2A, 0x44)
INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|(?<![\w*])\*(?!\s).+?(?<!\s)\*(?![\w*]))")


def add_inline(par, text, size=None, bold=False):
    text = text.replace("\\*", "*")
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = par.add_run(part[2:-2]); run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1]); run.font.name = MONO; run.font.size = Pt(9.5)
            continue
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = par.add_run(part[1:-1]); run.italic = True
        else:
            run = par.add_run(part)
        if bold:
            run.bold = True
        if size:
            run.font.size = Pt(size)


def shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def add_table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    header, body = cells[0], [r for r in cells[1:] if not set("".join(r)) <= set("-: ")]
    ncols = len(header)
    size = 9 if ncols >= 6 or any(len(c) > 60 for r in body for c in r) else 10
    table = doc.add_table(rows=1 + len(body), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate([header] + body):
        tr_pr = table.rows[i]._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))  # keep each row on one page
        for j in range(ncols):
            cell = table.rows[i].cells[j]
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            add_inline(p, row[j] if j < len(row) else "", size=size, bold=(i == 0))
            if i == 0:
                shade(cell, "DCE6F2")
    if ncols == 2 and max(len(r[0]) for r in body) <= 30:  # short labels: give the text the room
        table.autofit = False
        for col, width in zip(table.columns, (Cm(4), Cm(12))):
            col.width = width
            for cell in col.cells:
                cell.width = width
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_image(doc, alt, path):
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        doc.add_paragraph(f"[missing figure: {path}]")
        return
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(full, width=Cm(16))
    cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(alt); r.italic = True; r.font.size = Pt(9)


def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.5))
    st = doc.styles["Normal"]
    st.font.name = FONT; st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.15
    for name, size in (("Title", 22), ("Heading 1", 15), ("Heading 2", 12.5)):
        s = doc.styles[name]
        s.font.name = FONT; s.font.size = Pt(size); s.font.bold = True; s.font.color.rgb = DARK
        rfonts = s.element.rPr.find(qn("w:rFonts"))
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rfonts is not None and rfonts.get(qn(attr)) is not None:
                del rfonts.attrib[qn(attr)]
        s.paragraph_format.space_before = Pt(14 if name != "Title" else 0)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.keep_with_next = True


def main():
    with open(SRC, encoding="utf-8") as f:
        lines = f.read().splitlines()
    doc = Document()
    setup(doc)
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1; continue
        if line.startswith("```"):
            i += 1; code = []
            while i < n and not lines[i].startswith("```"):
                code.append(lines[i]); i += 1
            i += 1
            for c in code:
                p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.left_indent = Cm(0.5)
                r = p.add_run(c); r.font.name = MONO; r.font.size = Pt(8.5)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue
        if line.startswith("# "):
            doc.add_paragraph(line[2:].strip(), style="Title"); i += 1; continue
        if line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1); i += 1; continue
        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2); i += 1; continue
        m = re.match(r"!\[(.*?)\]\((.*?)\)", line.strip())
        if m:
            add_image(doc, m.group(1), m.group(2)); i += 1; continue
        if line.lstrip().startswith("|"):
            rows = []
            while i < n and lines[i].lstrip().startswith("|"):
                rows.append(lines[i]); i += 1
            add_table(doc, rows); continue
        lm = re.match(r"(\s*)(- |\d+\. )(.*)", line)
        if lm:
            style = "List Bullet" if lm.group(2) == "- " else "List Number"
            text = lm.group(3); i += 1
            while i < n and lines[i].startswith("  ") and not re.match(r"\s*(- |\d+\. )", lines[i]) and lines[i].strip():
                text += " " + lines[i].strip(); i += 1
            p = doc.add_paragraph(style=style); p.paragraph_format.space_after = Pt(3)
            add_inline(p, text); continue
        # plain paragraph: join lines until a blank line or another block
        indented = line.startswith("  ")
        text = line.strip(); i += 1
        while i < n and lines[i].strip() and not re.match(r"\s*(#|\||- |\d+\. |!\[|```)", lines[i]):
            text += " " + lines[i].strip(); i += 1
        p = doc.add_paragraph()
        if indented:
            p.paragraph_format.left_indent = Cm(1)
            r = p.add_run(text); r.font.name = "Cambria Math"
        else:
            add_inline(p, text)
    doc.save(DST)
    print("wrote", DST)


if __name__ == "__main__":
    main()
