"""
export_docx.py
--------------
Chuyển REPORT_FINAL.md thành BaoCao_CuoiKy_CS188.docx: trang bìa, mục lục, danh mục hình và bảng,
tiêu đề dùng style Heading, bảng kẻ ngang tối giản không bị tách trang, A4 lề 3/2/2/2 cm.
Số trang trong mục lục được lấy bằng cách dựng thử qua LibreOffice (nếu có).
"""

import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent
INPUT_MD = BASE_DIR / "REPORT_FINAL.md"
OUTPUT_DOCX = BASE_DIR / "BaoCao_CuoiKy_CS188.docx"

NAVY = RGBColor(0, 0, 0)
SUB_NAVY = RGBColor(0, 0, 0)
BLACK = RGBColor(0, 0, 0)
DARK_TEXT = RGBColor(0, 0, 0)
CAPTION_GRAY = RGBColor(0x33, 0x33, 0x33)


def set_run_font(run, font_name="Times New Roman", size_pt=12, bold=None, italic=None, color=None):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)
    rFonts.set(qn("w:cs"), font_name)
    rFonts.set(qn("w:eastAsia"), font_name)


NBSP = "\u00a0"


def clean_latex_math(text: str) -> str:
    """Chuyển đổi các biểu thức LaTeX inline gọn sang ký hiệu toán học Unicode đẹp cho Word."""
    # Loại bỏ dấu thoát Markdown \* thành *
    text = text.replace(r"\*", "*")

    def _replace_math(match):
        expr = match.group(1)
        replacements = [
            (r"\times", "×"),
            (r"\le", "≤"),
            (r"\ge", "≥"),
            (r"\to", "→"),
            (r"\epsilon", "ε"),
            (r"\alpha", "α"),
            (r"\gamma", "γ"),
            (r"\theta", "θ"),
            (r"\ell", "ℓ"),
            (r"\in", "∈"),
            (r"\sum", "∑"),
            (r"\max", "max"),
            (r"\min", "min"),
            (r"\sin", "sin"),
            (r"\text{maze}", "maze"),
            (r"\text{ALT}", "ALT"),
            (r"\big(", "("),
            (r"\big)", ")"),
            (r"\,", " "),
            ("^{25}", "²⁵"),
            ("^{k+1}", "^(k+1)"),
            ("^{m/2}", "^(m/2)"),
        ]
        for old, new in replacements:
            expr = expr.replace(old, new)
        expr = re.sub(r"([_^])\{([^}]*)\}", lambda mm: mm.group(1) + "\x02" + mm.group(2) + "\x03", expr)
        expr = expr.replace("{", "").replace("}", "").replace("\x02", "{").replace("\x03", "}")
        return expr.replace(" ", NBSP)

    text = re.sub(r"\$([^$]+)\$", _replace_math, text)
    # Bỏ link anchor trong Mục lục: [Tiêu đề](#anchor) -> Tiêu đề
    text = re.sub(r"\[([^\]]+)\]\(#[^)]+\)", r"\1", text)
    return text


def add_formatted_runs(paragraph, text: str, size_pt=12, base_color=DARK_TEXT, base_bold=False, base_italic=False):
    """Phân tích **đậm**, *nghiêng* và `mã` (cho phép mã nằm trong chữ đậm)."""
    text = clean_latex_math(text.replace(r"\*", "\u0001"))
    token_pattern = re.compile(r"(\*\*.+?\*\*|`[^`]+`|[_^]\{[^}]+\}|\*[^*\s][^*]*\*)")

    def emit(chunk, bold, italic, code=False, script=None):
        if chunk:
            chunk = chunk.replace("\u0001", "*")
            if code:  # đoạn mã không bị ngắt dòng, trừ chỗ có mũi tên ->
                chunk = re.sub(r"(?<!->) (?!->)", NBSP, chunk)
            r = paragraph.add_run(chunk)
            if script:
                r.font.subscript, r.font.superscript = script == "sub", script == "sup"
            if code:
                set_run_font(r, "Consolas", max(size_pt - 1, 9), bold=bold, italic=False, color=base_color)
            else:
                set_run_font(r, "Times New Roman", size_pt, bold=bold, italic=italic, color=base_color)

    def walk(chunk, bold, italic):
        pos = 0
        for m in token_pattern.finditer(chunk):
            emit(chunk[pos : m.start()], bold, italic)
            tok = m.group(0)
            if tok.startswith("**"):
                walk(tok[2:-2], bold, italic)  # không in đậm trong nội dung
            elif tok[0] in "_^" and tok[1] == "{":
                emit(tok[2:-1], bold, italic, script="sub" if tok[0] == "_" else "sup")
            elif tok.startswith("`"):
                emit(tok[1:-1], bold, italic, code=True)
            else:
                walk(tok[1:-1], bold, True)
            pos = m.end()
        emit(chunk[pos:], bold, italic)

    walk(text, base_bold, base_italic)


def add_page_number_footer(section):
    """Chân trang chỉ gồm số trang, căn giữa."""
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        fonts.set(qn(f"w:{attr}"), "Times New Roman")
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "22")
    rpr.append(fonts)
    rpr.append(size)
    run.append(rpr)
    field.append(run)
    p._p.append(field)


def el(tag, **attrs):
    node = OxmlElement(f"w:{tag}")
    for k, v in attrs.items():
        node.set(qn(f"w:{k}"), str(v))
    return node


def style_font(style, size, color=DARK_TEXT, bold=False, italic=False):
    style.font.name, style.font.size, style.font.bold, style.font.italic = "Times New Roman", Pt(size), bold, italic
    style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    old = rpr.find(qn("w:rFonts"))
    if old is not None:
        rpr.remove(old)
    rpr.insert(0, el("rFonts", ascii="Times New Roman", hAnsi="Times New Roman", cs="Times New Roman", eastAsia="Times New Roman"))


def setup_styles(doc):
    from docx.enum.style import WD_STYLE_TYPE

    st = doc.styles
    style_font(st["Normal"], 12)
    st["Normal"].paragraph_format.line_spacing = 1.3
    st["Normal"].paragraph_format.space_after = Pt(6)
    for name, size, before, after in (("Heading 1", 16, 0, 18), ("Heading 2", 13.5, 16, 8), ("Heading 3", 12, 10, 4)):
        style_font(st[name], size, NAVY, bold=True, italic=name == "Heading 3")
        f = st[name].paragraph_format
        f.space_before, f.space_after, f.keep_with_next = Pt(before), Pt(after), True
    style_font(st["Caption"], 10.5, CAPTION_GRAY, italic=True)
    for level, indent in ((1, 0), (2, 0.6)):
        s = st.add_style(f"toc {level}", WD_STYLE_TYPE.PARAGRAPH)
        style_font(s, 12 if level == 1 else 11.5, bold=level == 1)
        f = s.paragraph_format
        f.left_indent, f.space_after, f.space_before, f.line_spacing = Cm(indent), Pt(2), Pt(6 if level == 1 else 0), 1.15
        f.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)


def text_paragraph(doc, text, align=WD_ALIGN_PARAGRAPH.LEFT, size=12, style=None, color=DARK_TEXT, bold=False, before=0, after=6):
    p = doc.add_paragraph(style=style)
    p.alignment = align
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
    add_formatted_runs(p, text, size_pt=size, base_color=color, base_bold=bold)
    return p


def heading(doc, text, level, new_page=False):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.page_break_before = new_page
    p.add_run(clean_latex_math(text).replace("`", ""))
    return p


# Bìa theo mẫu "Báo cáo thực hành" của khoa: khung viền, logo, khối thông tin ở dưới.
COVER = {
    "faculty": "Khoa Điện tử Viễn thông",
    "title": ["BÁO CÁO CUỐI KỲ", "CS 188 PAC-MAN"],
    "course": "Nhập môn Trí tuệ nhân tạo",
    "class": "AIT2004_7",
    "members": [
        ("Nguyễn Thành Đạt", "24020436"),
        ("Khuất Mạnh Hiểu", "24020500"),
        ("Phạm Ngọc Công", "24020420"),
    ],
}


def cover(doc):
    center = WD_ALIGN_PARAGRAPH.CENTER
    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Cm(3.2)
    border = el("pgBorders", offsetFrom="text")
    for side in ("top", "left", "bottom", "right"):
        border.append(el(side, val="single", sz=8, space=19, color="auto"))
    sec._sectPr.find(qn("w:pgMar")).addnext(border)

    text_paragraph(doc, COVER["faculty"], center, 24, color=BLACK, before=28, after=40)
    for n, line in enumerate(COVER["title"]):
        p = text_paragraph(doc, line, center, 26, color=BLACK, after=0 if n < len(COVER["title"]) - 1 else 30)
        p.paragraph_format.line_spacing = 1.15
    p = doc.add_paragraph()
    p.alignment = center
    p.paragraph_format.space_after = Pt(36)
    p.add_run().add_picture(str(BASE_DIR / "report_assets" / "cover_logo.png"), width=Cm(5.35))

    def info(label, value, extra=""):
        q = text_paragraph(doc, "", WD_ALIGN_PARAGRAPH.LEFT, after=4, color=BLACK)
        f = q.paragraph_format
        f.left_indent, f.line_spacing = Cm(1.0), 1.15
        f.tab_stops.add_tab_stop(Cm(4.2))
        f.tab_stops.add_tab_stop(Cm(9.4))
        for part, bold in ((label, False), ("\t" + value, False), ("\t" + extra if extra else "", False)):
            if part:
                set_run_font(q.add_run(part), "Times New Roman", 12, color=BLACK)

    info("Học phần:", COVER["course"])
    info("Lớp:", COVER["class"])
    for n, (name, msv) in enumerate(COVER["members"]):
        info("Thành viên:" if n == 0 else "", name, f"MSSV: {msv}")
    doc.add_section(WD_SECTION.NEW_PAGE)
    body = doc.sections[1]
    pg = body._sectPr.find(qn("w:pgBorders"))
    body._sectPr.remove(pg)
    body.top_margin = body.bottom_margin = body.right_margin = Cm(2.0)
    body.left_margin = Cm(3.0)


def set_borders(cell, **edges):
    borders = el("tcBorders")
    for side in ("top", "left", "bottom", "right"):
        size = edges.get(side)
        borders.append(el(side, val="single", sz=size, color="000000") if size else el(side, val="nil"))
    cell._tc.get_or_add_tcPr().append(borders)


def column_widths(rows, total_cm=16.0):
    """Chia bề rộng theo nội dung, không để cột nào hẹp hơn từ dài nhất của nó."""
    plain = [[clean_latex_math(c).replace("*", "").replace("`", "") for c in r] for r in rows]
    need = [max(max((len(w) for w in r[i].split(" ")), default=1) for r in plain) * 0.19 + 0.55 for i in range(len(plain[0]))]
    want = [max(min(max(len(r[i]) for r in plain), 110) * 0.19 + 0.35, need[i]) for i in range(len(plain[0]))]
    if sum(want) <= total_cm:
        return [w * total_cm / sum(want) for w in want]
    spare, extra = total_cm - sum(need), sum(w - n for w, n in zip(want, need))
    if spare <= 0 or extra == 0:
        return [n * total_cm / sum(need) for n in need]
    return [n + (w - n) * spare / extra for n, w in zip(need, want)]


def render_markdown_table(doc, table_lines):
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in table_lines]
    marks, rows = rows[1], [rows[0]] + rows[2:]
    align = [WD_ALIGN_PARAGRAPH.CENTER if m.startswith(":") and m.endswith(":") else WD_ALIGN_PARAGRAPH.LEFT for m in marks]
    widths = column_widths(rows)
    size = 9.5 if len(widths) >= 6 else 10.5
    table = doc.add_table(rows=len(rows), cols=len(widths))
    table.alignment, table.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    for col, width in zip(table._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        col.set(qn("w:w"), str(int(width * 567)))
    for r, data in enumerate(rows):
        row = table.rows[r]
        trpr = row._tr.get_or_add_trPr()
        trpr.append(el("cantSplit"))
        if r == 0:
            trpr.append(el("tblHeader"))
        total = "Tổng cộng" in "".join(data)
        for c, cell in enumerate(row.cells):
            cell.width = Cm(widths[c])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            edges = {"top": 12, "bottom": 6} if r == 0 else {"bottom": 12} if r == len(rows) - 1 else {"bottom": 2}
            set_borders(cell, **edges)
            if r == 0:
                cell._tc.get_or_add_tcPr().append(el("shd", val="clear", fill="EDEDED"))
            p = cell.paragraphs[0]
            f = p.paragraph_format
            f.space_before, f.space_after, f.line_spacing = Pt(2), Pt(2), 1.1
            # bảng ngắn giữ trọn trên một trang
            f.keep_with_next = r < len(rows) - 1 and (len(rows) <= 20 or r == 0)
            p.alignment = align[c]
            add_formatted_runs(p, data[c] if c < len(data) else "", size_pt=size, base_bold=r == 0 or total)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def parse(md):
    """Tách markdown thành các khối; đánh số hình và bảng."""
    lines, blocks, i, count = md.splitlines(), [], 0, {"Hình": 0, "Bảng": 0}
    while i < len(lines):
        s = lines[i].strip()
        cap = re.match(r"^(Hình|Bảng): (.*)$", s)
        if not s or s == "---":
            pass
        elif s.startswith("|"):
            tbl = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl.append(lines[i])
                i += 1
            blocks.append(("table", tbl))
            continue
        elif cap:
            count[cap[1]] += 1
            blocks.append(("cap_" + cap[1], f"{cap[1]} {count[cap[1]]}. {cap[2]}"))
        elif s.startswith(":: "):
            blocks.append(("formula", s[3:]))
        elif s.startswith("!["):
            blocks.append(("image", re.match(r"^!\[[^\]]*\]\(([^)]+)\)$", s)[1]))
        elif s.startswith("#"):
            marks, text = s.split(" ", 1)
            blocks.append((f"h{len(marks)}", text))
        else:
            blocks.append(("text", lines[i]))
        i += 1
    return blocks


def field_toc(doc, entries, instr, pages):
    """Mục lục dạng trường Word (bấm F9 để cập nhật), có sẵn nội dung hiển thị."""
    for n, (level, text) in enumerate(entries):
        p = doc.add_paragraph(style=f"toc {level}")
        if n == 0:
            for kind in ("begin", None, "separate"):
                run = el("r")
                if kind:
                    run.append(el("fldChar", fldCharType=kind))
                else:
                    t = el("instrText")
                    t.text = instr
                    run.append(t)
                p._p.append(run)
        p.add_run(f"{clean_latex_math(text).replace('`', '')}\t{pages.get(text, '')}")
        if n == len(entries) - 1:
            run = el("r")
            run.append(el("fldChar", fldCharType="end"))
            p._p.append(run)


def build_docx(pages, out):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    doc.settings.element.find(qn("w:zoom")).set(qn("w:percent"), "100")
    setup_styles(doc)

    blocks = parse(INPUT_MD.read_text(encoding="utf-8"))
    title = blocks.pop(0)[1]
    blocks.pop(0)  # dòng Đề tài: đã nằm trong phần Tóm tắt
    cover(doc)
    body_section = doc.sections[1]
    body_section.footer.is_linked_to_previous = False
    add_page_number_footer(body_section)

    heads = [(1 if k == "h2" else 2, t) for k, t in blocks if k in ("h2", "h3")]
    first_h2 = next(i for i, (k, t) in enumerate(blocks) if k == "h2")
    assert blocks[first_h2][1] == "Tóm tắt"
    first_chapter = next(i for i, (k, t) in enumerate(blocks) if k == "h2" and t.startswith("Chương"))

    def front_matter():
        p = text_paragraph(doc, "Mục lục", WD_ALIGN_PARAGRAPH.LEFT, 16, color=NAVY, bold=True, after=10)
        p.paragraph_format.page_break_before = True
        field_toc(doc, [h for h in heads if h[1] != "Tóm tắt"], 'TOC \\o "1-2" \\h', pages)
        for n, (name, kind) in enumerate((("Danh mục hình", "cap_Hình"), ("Danh mục bảng", "cap_Bảng"))):
            p = text_paragraph(doc, name, WD_ALIGN_PARAGRAPH.LEFT, 16, color=NAVY, bold=True, before=0 if n == 0 else 18, after=10)
            p.paragraph_format.page_break_before = n == 0
            for k, t in blocks:
                if k == kind:
                    q = doc.add_paragraph(style="toc 2")
                    q.paragraph_format.left_indent = Cm(0)
                    q.add_run(f"{clean_latex_math(t).replace('`', '')}\t{pages.get(t, '')}")

    last = None
    for i, (kind, value) in enumerate(blocks):
        if i == first_chapter:
            front_matter()
        if kind in ("h2", "h3", "h4"):
            level = int(kind[1]) - 1
            heading(doc, value, level, new_page=level == 1)
        elif kind == "table":
            render_markdown_table(doc, value)
        elif kind == "formula":
            if last is not None:
                last.paragraph_format.keep_with_next = True
            p = text_paragraph(doc, value.replace(" ", NBSP), WD_ALIGN_PARAGRAPH.LEFT, after=4)
            p.paragraph_format.left_indent = Cm(1.4)
            p.paragraph_format.keep_together = True
        elif kind == "image":
            path = BASE_DIR / value
            assert path.exists(), f"Không tìm thấy ảnh: {path}"
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next, p.paragraph_format.line_spacing = True, 1.0
            p.add_run().add_picture(str(path), width=Cm(16.0))
        elif kind.startswith("cap_"):
            p = text_paragraph(doc, value, WD_ALIGN_PARAGRAPH.CENTER if kind == "cap_Hình" else WD_ALIGN_PARAGRAPH.LEFT,
                               10.5, style="Caption", color=CAPTION_GRAY, after=10 if kind == "cap_Hình" else 4, before=0 if kind == "cap_Hình" else 6)
            p.paragraph_format.keep_with_next = kind == "cap_Bảng"
        else:
            bullet = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", value)
            if bullet:
                nested = len(bullet[1]) >= 2
                mark = bullet[2] if bullet[2][0].isdigit() else "–"
                p = text_paragraph(doc, f"{mark}\t{bullet[3]}", after=3)
                f = p.paragraph_format
                f.left_indent, f.first_line_indent = Cm(1.3 if nested else 0.7), Cm(-0.5)
                f.tab_stops.add_tab_stop(f.left_indent)
            else:
                ref = re.match(r"^\[\d+\]", value)
                text_paragraph(doc, value.strip(), WD_ALIGN_PARAGRAPH.LEFT)
        last = doc.paragraphs[-1] if kind in ("text", "formula") else None
    doc.save(str(out))
    return blocks


def page_numbers(path, blocks):
    """Dựng PDF bằng LibreOffice rồi tìm trang chứa từng tiêu đề và chú thích."""
    if not shutil.which("soffice"):
        return {}
    squash = lambda t: re.sub(r"\s+", "", unicodedata.normalize("NFC", clean_latex_math(t).replace("`", "").replace("*", "")))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(path)], check=True, capture_output=True)
        pdf = next(Path(tmp).glob("*.pdf"))
        text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    sheets = [squash(t) for t in text.split("\f")]
    start = next(i for i, s in enumerate(sheets) if "Chương1:" in s and "...." not in s)
    found = {}
    for kind, value in blocks:
        if kind in ("h2", "h3") or kind.startswith("cap_"):
            hit = next((n for n in range(start, len(sheets)) if squash(value)[:35] in sheets[n]), None)
            if hit is not None:
                found[value] = hit + 1
    return found


def main():
    with tempfile.TemporaryDirectory() as tmp:
        draft = Path(tmp) / "draft.docx"
        blocks = build_docx({}, draft)
        pages = page_numbers(draft, blocks)
    build_docx(pages, OUTPUT_DOCX)
    wanted = [t for k, t in blocks if (k in ("h2", "h3") and t != "Tóm tắt") or k.startswith("cap_")]
    print(f"[OK] {OUTPUT_DOCX.name}; mục thiếu số trang: {[t for t in wanted if t not in pages]}")


if __name__ == "__main__":
    main()
