"""Utilitas pemformatan Microsoft Word (.docx) gaya skripsi akademik untuk Laporan Project.

Standar format yang diterapkan secara ketat:
- Kertas A4 (21,0 cm x 29,7 cm), margin kiri 4 cm, atas/kanan/bawah 3 cm.
- Font isi Times New Roman 12 pt, spasi 1,5, rata kanan-kiri (justify), warna hitam murni.
- Heading 1 = BAB, Heading 2 = Sub-bab, Heading 3 = Sub-sub-bab (Daftar Isi otomatis Word).
- Nomor halaman: romawi kecil (i, ii, iii, ...) pada Bagian Awal (tanpa nomor di sampul),
  angka Arab (1, 2, 3, ...) mulai BAB I.
- Tabel: HITAM-PUTIH MURNI (tanpa warna latar/font), border hitam tipis, header bold,
  caption di ATAS tabel ("Tabel X.Y Judul").
- Gambar: caption di BAWAH gambar, rata tengah ("Gambar X.Y Judul").
- Blok kode: Consolas 10 pt, border hitam tipis tanpa warna latar, caption "Kode X.Y Judul".
"""

from pathlib import Path
import re
from typing import List, Optional, Sequence

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image as PILImage


BLACK = RGBColor(0x00, 0x00, 0x00)


def configure_page_setup(section) -> None:
    """Mengatur ukuran kertas A4 dan margin kiri 4 cm, atas/kanan/bawah 3 cm."""
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(4.0)
    section.top_margin = Cm(3.0)
    section.right_margin = Cm(3.0)
    section.bottom_margin = Cm(3.0)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.5)


def set_section_page_numbering(section, fmt: str = "decimal", start: Optional[int] = 1) -> None:
    """Mengatur format nomor halaman section Word ('lowerRoman' atau 'decimal')."""
    sectPr = section._sectPr
    for old in sectPr.findall(qn("w:pgNumType")):
        sectPr.remove(old)
    pgNumType = OxmlElement("w:pgNumType")
    pgNumType.set(qn("w:fmt"), fmt)
    if start is not None:
        pgNumType.set(qn("w:start"), str(start))
    sectPr.append(pgNumType)


def add_bookmark_to_paragraph(paragraph, bookmark_id: int, bookmark_name: str) -> None:
    """Membungkus isi paragraf dengan bookmark Word agar dapat dirujuk dinamis oleh PAGEREF."""
    p_el = paragraph._p
    bm_start = OxmlElement("w:bookmarkStart")
    bm_start.set(qn("w:id"), str(bookmark_id))
    bm_start.set(qn("w:name"), bookmark_name)
    bm_end = OxmlElement("w:bookmarkEnd")
    bm_end.set(qn("w:id"), str(bookmark_id))
    p_el.insert(0, bm_start)
    p_el.append(bm_end)


def insert_pageref_list_entry_before(anchor_paragraph, label_text: str, bookmark_name: str, tab_pos_cm: float = 13.8) -> None:
    """Menyisipkan satu baris Daftar Gambar / Daftar Tabel dengan titik-titik (dot leader) dan field PAGEREF hidup."""
    p = anchor_paragraph.insert_paragraph_before()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.left_indent = Cm(0.0)
    p.paragraph_format.right_indent = Cm(0.0)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(tab_pos_cm), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)

    r_txt = p.add_run(label_text)
    r_txt.font.name = "Times New Roman"
    r_txt.font.size = Pt(11)
    r_txt.font.color.rgb = BLACK

    r_tab = p.add_run("\t")
    r_tab.font.name = "Times New Roman"
    r_tab.font.size = Pt(11)
    r_tab.font.color.rgb = BLACK

    # Sisipkan field PAGEREF <bookmark_name> \h agar nomor halaman dinamis & dapat diklik
    r_beg = p.add_run()
    r_beg.font.name = "Times New Roman"
    r_beg.font.size = Pt(11)
    r_beg.font.color.rgb = BLACK
    fb = OxmlElement("w:fldChar")
    fb.set(qn("w:fldCharType"), "begin")
    r_beg._r.append(fb)

    r_ins = p.add_run()
    r_ins.font.name = "Times New Roman"
    r_ins.font.size = Pt(11)
    r_ins.font.color.rgb = BLACK
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" PAGEREF {bookmark_name} \\h "
    r_ins._r.append(it)

    r_sep = p.add_run()
    r_sep.font.name = "Times New Roman"
    r_sep.font.size = Pt(11)
    r_sep.font.color.rgb = BLACK
    fs = OxmlElement("w:fldChar")
    fs.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fs)

    r_val = p.add_run("?")
    r_val.font.name = "Times New Roman"
    r_val.font.size = Pt(11)
    r_val.font.color.rgb = BLACK

    r_end = p.add_run()
    r_end.font.name = "Times New Roman"
    r_end.font.size = Pt(11)
    r_end.font.color.rgb = BLACK
    fe = OxmlElement("w:fldChar")
    fe.set(qn("w:fldCharType"), "end")
    r_end._r.append(fe)


def add_field_to_paragraph(paragraph, field_instr: str, font_name: str = "Times New Roman", font_size: float = 11.0, italic: bool = False) -> None:
    """Menyisipkan field XML Word (misal PAGE, TOC) ke dalam paragraf."""
    run_begin = paragraph.add_run()
    run_begin.font.name = font_name
    run_begin.font.size = Pt(font_size)
    run_begin.font.color.rgb = BLACK
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld_begin)

    run_instr = paragraph.add_run()
    run_instr.font.name = font_name
    run_instr.font.size = Pt(font_size)
    run_instr.font.color.rgb = BLACK
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = f" {field_instr} "
    run_instr._r.append(instr_text)

    run_sep = paragraph.add_run()
    run_sep.font.name = font_name
    run_sep.font.size = Pt(font_size)
    run_sep.font.color.rgb = BLACK
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    run_placeholder = paragraph.add_run("Klik kanan lalu pilih 'Update Field' (atau tekan Ctrl+A lalu F9 di Word) untuk memperbarui nomor halaman otomatis.")
    run_placeholder.font.name = font_name
    run_placeholder.font.size = Pt(font_size)
    run_placeholder.font.italic = italic
    run_placeholder.font.color.rgb = BLACK

    run_end = paragraph.add_run()
    run_end.font.name = font_name
    run_end.font.size = Pt(font_size)
    run_end.font.color.rgb = BLACK
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)


def add_page_number_footer(section) -> None:
    """Menambahkan nomor halaman otomatis (rata tengah) di footer section."""
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0

    # Hapus run default bila ada
    for r in list(p.runs):
        r.text = ""

    run_begin = p.add_run()
    run_begin.font.name = "Times New Roman"
    run_begin.font.size = Pt(11)
    run_begin.font.color.rgb = BLACK
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld_begin)

    run_instr = p.add_run()
    run_instr.font.name = "Times New Roman"
    run_instr.font.size = Pt(11)
    run_instr.font.color.rgb = BLACK
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    run_instr._r.append(instr)

    run_sep = p.add_run()
    run_sep.font.name = "Times New Roman"
    run_sep.font.size = Pt(11)
    run_sep.font.color.rgb = BLACK
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    run_end = p.add_run()
    run_end.font.name = "Times New Roman"
    run_end.font.size = Pt(11)
    run_end.font.color.rgb = BLACK
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)


def set_update_fields_on_open(doc: Document) -> None:
    """Mengaktifkan pengaturan updateFields Word agar Daftar Isi otomatis diperbarui saat dibuka."""
    settings_el = doc.settings.element
    update_el = OxmlElement("w:updateFields")
    update_el.set(qn("w:val"), "true")
    settings_el.append(update_el)


def init_academic_document() -> Document:
    """Inisialisasi dokumen Word kosong dengan seluruh style skripsi standar."""
    doc = Document()
    set_update_fields_on_open(doc)

    # Atur section pertama (BAGIAN AWAL: romawi kecil, halaman sampul tanpa nomor)
    sec0 = doc.sections[0]
    configure_page_setup(sec0)
    sec0.different_first_page_header_footer = True
    set_section_page_numbering(sec0, fmt="lowerRoman", start=1)
    add_page_number_footer(sec0)

    # Normal style: Times New Roman 12 pt, spasi 1,5, justify, hitam
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK
    rpr = normal._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), "Times New Roman")

    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)

    # Heading 1 = BAB
    h1 = doc.styles["Heading 1"]
    h1.font.name = "Times New Roman"
    h1.font.size = Pt(14)
    h1.font.bold = True
    h1.font.color.rgb = BLACK
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.line_spacing = 1.5
    h1.paragraph_format.space_before = Pt(0)
    h1.paragraph_format.space_after = Pt(12)
    h1.paragraph_format.keep_with_next = True
    _set_style_rfonts(h1, "Times New Roman")

    # Heading 2 = Sub-bab
    h2 = doc.styles["Heading 2"]
    h2.font.name = "Times New Roman"
    h2.font.size = Pt(12)
    h2.font.bold = True
    h2.font.color.rgb = BLACK
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.line_spacing = 1.5
    h2.paragraph_format.space_before = Pt(12)
    h2.paragraph_format.space_after = Pt(6)
    h2.paragraph_format.keep_with_next = True
    _set_style_rfonts(h2, "Times New Roman")

    # Heading 3 = Sub-sub-bab
    h3 = doc.styles["Heading 3"]
    h3.font.name = "Times New Roman"
    h3.font.size = Pt(12)
    h3.font.bold = True
    h3.font.color.rgb = BLACK
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3.paragraph_format.line_spacing = 1.5
    h3.paragraph_format.space_before = Pt(8)
    h3.paragraph_format.space_after = Pt(4)
    h3.paragraph_format.keep_with_next = True
    _set_style_rfonts(h3, "Times New Roman")

    # Style khusus CaptionTabel dan CaptionGambar agar Daftar Tabel & Daftar Gambar otomatis via TOC \t
    from docx.enum.style import WD_STYLE_TYPE

    cap_tbl = doc.styles.add_style("CaptionTabel", WD_STYLE_TYPE.PARAGRAPH)
    cap_tbl.font.name = "Times New Roman"
    cap_tbl.font.size = Pt(11)
    cap_tbl.font.color.rgb = BLACK
    cap_tbl.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cap_tbl.paragraph_format.line_spacing = 1.15
    cap_tbl.paragraph_format.space_before = Pt(8)
    cap_tbl.paragraph_format.space_after = Pt(4)
    cap_tbl.paragraph_format.keep_with_next = True
    _set_style_rfonts(cap_tbl, "Times New Roman")

    cap_fig = doc.styles.add_style("CaptionGambar", WD_STYLE_TYPE.PARAGRAPH)
    cap_fig.font.name = "Times New Roman"
    cap_fig.font.size = Pt(11)
    cap_fig.font.color.rgb = BLACK
    cap_fig.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_fig.paragraph_format.line_spacing = 1.15
    cap_fig.paragraph_format.space_before = Pt(2)
    cap_fig.paragraph_format.space_after = Pt(8)
    _set_style_rfonts(cap_fig, "Times New Roman")

    return doc


def _set_style_rfonts(style, font_name: str) -> None:
    rpr = style._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), font_name)


def start_arabic_body_section(doc: Document) -> None:
    """Memulai section baru untuk BAB I dst. dengan nomor halaman angka Arab mulai 1."""
    new_sec = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_page_setup(new_sec)
    new_sec.different_first_page_header_footer = False
    set_section_page_numbering(new_sec, fmt="decimal", start=1)
    add_page_number_footer(new_sec)


# Tokenisasi inline ringan: **bold**, *italic*, `code`
_INLINE_TOKEN_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")


def _append_formatted_runs(
    paragraph,
    text: str,
    font_name: str = "Times New Roman",
    font_size: float = 12.0,
    base_bold: bool = False,
    base_italic: bool = False,
) -> None:
    """Menambahkan run terformat (bold/italic/code inline) dengan warna hitam murni."""
    parts = _INLINE_TOKEN_RE.split(text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            run.bold = True
            run.italic = base_italic
            run.font.name = font_name
            run.font.size = Pt(font_size)
            run.font.color.rgb = BLACK
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            run.bold = base_bold
            run.italic = True
            run.font.name = font_name
            run.font.size = Pt(font_size)
            run.font.color.rgb = BLACK
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            run.bold = base_bold
            run.italic = base_italic
            run.font.name = "Consolas"
            run.font.size = Pt(max(font_size - 1.5, 9.0))
            run.font.color.rgb = BLACK
        else:
            run = paragraph.add_run(part)
            run.bold = base_bold
            run.italic = base_italic
            run.font.name = font_name
            run.font.size = Pt(font_size)
            run.font.color.rgb = BLACK


def add_body_paragraph(
    doc: Document,
    text: str,
    alignment=WD_ALIGN_PARAGRAPH.JUSTIFY,
    first_line_indent_cm: float = 0.0,
    space_after_pt: float = 6.0,
    line_spacing: float = 1.5,
    font_size: float = 12.0,
    bold: bool = False,
    italic: bool = False,
):
    """Menambahkan paragraf isi standar Times New Roman 12 pt spasi 1,5."""
    p = doc.add_paragraph()
    p.alignment = alignment
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after_pt)
    if first_line_indent_cm > 0:
        p.paragraph_format.first_line_indent = Cm(first_line_indent_cm)
    _append_formatted_runs(p, text, font_size=font_size, base_bold=bold, base_italic=italic)
    return p


def add_bullet_item(doc: Document, text: str, level: int = 0) -> None:
    """Menambahkan item daftar bernomor/poin rapi dengan spasi 1,5."""
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    if level > 0:
        p.paragraph_format.left_indent = Cm(1.25 + 0.6 * level)
    _append_formatted_runs(p, text, font_size=12.0)


def add_numbered_item(doc: Document, prefix: str, text: str) -> None:
    """Menambahkan poin bernomor eksplisit (misal '1. ...') dengan indentasi gantung rapi."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Cm(0.85)
    p.paragraph_format.first_line_indent = Cm(-0.85)
    r_pref = p.add_run(f"{prefix} ")
    r_pref.font.name = "Times New Roman"
    r_pref.font.size = Pt(12)
    r_pref.font.bold = False
    r_pref.font.color.rgb = BLACK
    _append_formatted_runs(p, text, font_size=12.0)


def add_chapter_heading(doc: Document, title: str, page_break: bool = True) -> None:
    """Menambahkan Heading 1 (BAB / DAFTAR PUSTAKA / LAMPIRAN / Bagian Awal)."""
    if page_break:
        doc.add_page_break()
    p = doc.add_heading(title, level=1)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(12)
    for r in p.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)
        r.font.bold = True
        r.font.color.rgb = BLACK


def add_sub_heading(doc: Document, title: str) -> None:
    """Menambahkan Heading 2 (sub-bab, misal '4.1 Data Collection dan Data Understanding')."""
    p = doc.add_heading(title, level=2)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    for r in p.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.font.bold = True
        r.font.color.rgb = BLACK


def add_sub_sub_heading(doc: Document, title: str) -> None:
    """Menambahkan Heading 3 (sub-sub-bab)."""
    p = doc.add_heading(title, level=3)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    for r in p.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.font.bold = True
        r.font.color.rgb = BLACK


def _set_table_bw_borders(table) -> None:
    """Menerapkan border hitam tipis seragam (0,5 pt) tanpa warna latar sama sekali."""
    tblPr = table._tbl.tblPr
    for existing in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(existing)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '  <w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '  <w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_cell_margins(cell, top_dxa: int = 55, bottom_dxa: int = 55, left_dxa: int = 85, right_dxa: int = 85) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for existing in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(existing)
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'  <w:top w:w="{top_dxa}" w:type="dxa"/>'
        f'  <w:left w:w="{left_dxa}" w:type="dxa"/>'
        f'  <w:bottom w:w="{bottom_dxa}" w:type="dxa"/>'
        f'  <w:right w:w="{right_dxa}" w:type="dxa"/>'
        "</w:tcMar>"
    )
    tcPr.append(tcMar)


def _set_row_header_and_cant_split(row, is_header: bool = False) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))
    if is_header:
        trPr.append(OxmlElement("w:tblHeader"))


def add_bw_table(
    doc: Document,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_cm: Optional[Sequence[float]] = None,
    right_align_cols: Optional[Sequence[int]] = None,
    center_align_cols: Optional[Sequence[int]] = None,
    font_size: float = 9.5,
    footnote: Optional[str] = None,
    bookmark_id: Optional[int] = None,
    bookmark_name: Optional[str] = None,
) -> None:
    """Menambahkan tabel HITAM-PUTIH murni dengan caption DI ATAS tabel.

    Tanpa warna latar (shading), tanpa warna font selain hitam, border hitam tipis,
    header cukup bold, dan repeat-header aktif jika tabel melintasi halaman.
    """
    # Caption DI ATAS tabel (gunakan style CaptionTabel hanya jika diawali 'Tabel ')
    if caption:
        use_cap_style = caption.startswith("Tabel ")
        p_cap = doc.add_paragraph(style="CaptionTabel") if use_cap_style else doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_cap.paragraph_format.line_spacing = 1.15
        p_cap.paragraph_format.space_before = Pt(8)
        p_cap.paragraph_format.space_after = Pt(4)
        p_cap.paragraph_format.keep_with_next = True
        m = re.match(r"^(Tabel\s+[A-Za-z0-9.]+)\s+(.*)$", caption)
        if m:
            r1 = p_cap.add_run(m.group(1) + " ")
            r1.font.name = "Times New Roman"
            r1.font.size = Pt(11)
            r1.font.bold = True
            r1.font.color.rgb = BLACK
            _append_formatted_runs(p_cap, m.group(2), font_size=11.0, base_bold=False)
        else:
            _append_formatted_runs(p_cap, caption, font_size=11.0, base_bold=True)
        if bookmark_id is not None and bookmark_name:
            add_bookmark_to_paragraph(p_cap, bookmark_id, bookmark_name)

    ncols = len(headers)
    table = doc.add_table(rows=1 + len(rows), cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = col_widths_cm is None
    _set_table_bw_borders(table)

    right_set = set(right_align_cols or [])
    center_set = set(center_align_cols or [])

    # Baris Header (Bold, rata tengah, hitam murni, tanpa shading)
    hdr_row = table.rows[0]
    _set_row_header_and_cant_split(hdr_row, is_header=True)
    for j, h_text in enumerate(headers):
        cell = hdr_row.cells[j]
        if col_widths_cm is not None:
            cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_margins(cell, top_dxa=65, bottom_dxa=65, left_dxa=75, right_dxa=75)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.05
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h_text))
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = BLACK

    # Baris Data
    for i, row_vals in enumerate(rows):
        row = table.rows[i + 1]
        _set_row_header_and_cant_split(row, is_header=False)
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            if col_widths_cm is not None:
                cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top_dxa=48, bottom_dxa=48, left_dxa=75, right_dxa=75)
            p = cell.paragraphs[0]
            if j in right_set:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            elif j in center_set:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = BLACK

    if footnote:
        p_fn = doc.add_paragraph()
        p_fn.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_fn.paragraph_format.line_spacing = 1.15
        p_fn.paragraph_format.space_before = Pt(3)
        p_fn.paragraph_format.space_after = Pt(6)
        _append_formatted_runs(p_fn, footnote, font_size=9.5, base_italic=True)
    else:
        p_sp = doc.add_paragraph()
        p_sp.paragraph_format.space_before = Pt(0)
        p_sp.paragraph_format.space_after = Pt(4)
        p_sp.paragraph_format.line_spacing = 1.0


def add_figure_from_file(
    doc: Document,
    image_path: Path,
    caption: str,
    max_width_cm: float = 13.6,
    max_height_cm: float = 11.5,
    bookmark_id: Optional[int] = None,
    bookmark_name: Optional[str] = None,
) -> None:
    """Menyisipkan gambar PNG nyata ke dokumen Word dengan caption rata tengah DI BAWAH."""
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.line_spacing = 1.0
    p_img.paragraph_format.keep_with_next = True

    with PILImage.open(image_path) as im:
        w_px, h_px = im.size
    aspect = h_px / float(w_px)
    target_w = max_width_cm
    if target_w * aspect > max_height_cm:
        target_w = max_height_cm / aspect

    run = p_img.add_run()
    run.add_picture(str(image_path), width=Cm(target_w))

    # Caption DI BAWAH, rata tengah (style CaptionGambar + bookmark untuk Daftar Gambar PAGEREF)
    p_cap = doc.add_paragraph(style="CaptionGambar")
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.line_spacing = 1.15
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(8)
    m = re.match(r"^(Gambar\s+[A-Za-z0-9.]+)\s+(.*)$", caption)
    if m:
        r1 = p_cap.add_run(m.group(1) + " ")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(11)
        r1.font.bold = True
        r1.font.color.rgb = BLACK
        _append_formatted_runs(p_cap, m.group(2), font_size=11.0, base_bold=False)
    else:
        _append_formatted_runs(p_cap, caption, font_size=11.0, base_bold=True)
    if bookmark_id is not None and bookmark_name:
        add_bookmark_to_paragraph(p_cap, bookmark_id, bookmark_name)


def add_screenshot_placeholder(doc: Document, placeholder_text: str, caption: str) -> None:
    """Menambahkan kotak placeholder hitam-putih untuk screenshot yang harus diambil pengguna."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_bw_borders(tbl)
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(13.6)
    _set_cell_margins(cell, top_dxa=340, bottom_dxa=340, left_dxa=200, right_dxa=200)
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(placeholder_text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r.font.italic = True
    r.font.color.rgb = BLACK

    if caption:
        use_cap_style = caption.startswith("Gambar ")
        p_cap = doc.add_paragraph(style="CaptionGambar") if use_cap_style else doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.line_spacing = 1.15
        p_cap.paragraph_format.space_before = Pt(4)
        p_cap.paragraph_format.space_after = Pt(8)
        m = re.match(r"^(Gambar\s+[A-Za-z0-9.]+)\s+(.*)$", caption)
        if m:
            r1 = p_cap.add_run(m.group(1) + " ")
            r1.font.name = "Times New Roman"
            r1.font.size = Pt(11)
            r1.font.bold = True
            r1.font.color.rgb = BLACK
            _append_formatted_runs(p_cap, m.group(2), font_size=11.0, base_bold=False)
        else:
            _append_formatted_runs(p_cap, caption, font_size=11.0, base_bold=True)
    else:
        p_sp = doc.add_paragraph()
        p_sp.paragraph_format.space_before = Pt(0)
        p_sp.paragraph_format.space_after = Pt(8)
        p_sp.paragraph_format.line_spacing = 1.0


def add_code_block(doc: Document, caption: str, code_text: str) -> None:
    """Menambahkan blok kode Consolas 10 pt berborder hitam tipis dengan caption 'Kode X.Y Judul'."""
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_cap.paragraph_format.line_spacing = 1.15
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(3)
    p_cap.paragraph_format.keep_with_next = True
    m = re.match(r"^(Kode\s+[A-Za-z0-9.]+)\s+(.*)$", caption)
    if m:
        r1 = p_cap.add_run(m.group(1) + " ")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(11)
        r1.font.bold = True
        r1.font.color.rgb = BLACK
        _append_formatted_runs(p_cap, m.group(2), font_size=11.0, base_bold=False)
    else:
        _append_formatted_runs(p_cap, caption, font_size=11.0, base_bold=True)

    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_bw_borders(tbl)
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(13.8)
    _set_cell_margins(cell, top_dxa=90, bottom_dxa=90, left_dxa=120, right_dxa=120)

    lines = code_text.rstrip("\n").splitlines()
    for idx, line in enumerate(lines):
        p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.05
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(10)
        r.font.color.rgb = BLACK

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(4)
    p_sp.paragraph_format.line_spacing = 1.0


def add_borderless_signature_block(doc: Document, left_top: str, left_bottom: str, right_top: str, right_bottom: str) -> None:
    """Menambahkan blok tanda tangan 2 kolom tanpa border untuk Lembar Pengesahan."""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '  <w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)
    for idx, (top_txt, bot_txt) in enumerate([(left_top, left_bottom), (right_top, right_bottom)]):
        cell = tbl.rows[0].cells[idx]
        cell.width = Cm(6.9)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        r1 = p.add_run(top_txt + "\n\n\n\n")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(11.5)
        r1.font.color.rgb = BLACK
        r2 = p.add_run(bot_txt)
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(11.5)
        r2.font.bold = True
        r2.font.color.rgb = BLACK


def add_equation_line(doc: Document, formula_text: str, eq_number: str) -> None:
    """Menambahkan baris persamaan matematis rata tengah dengan nomor persamaan di kanan (tabel tanpa border)."""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Hilangkan semua border
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '  <w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    c0.width = Cm(12.2)
    c1.width = Cm(1.6)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(3)
    p0.paragraph_format.space_after = Pt(3)
    p0.paragraph_format.line_spacing = 1.15
    r0 = p0.add_run(formula_text)
    r0.font.name = "Times New Roman"
    r0.font.size = Pt(11.5)
    r0.font.italic = True
    r0.font.color.rgb = BLACK

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(3)
    p1.paragraph_format.space_after = Pt(3)
    p1.paragraph_format.line_spacing = 1.15
    r1 = p1.add_run(f"({eq_number})")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(11.5)
    r1.font.color.rgb = BLACK
