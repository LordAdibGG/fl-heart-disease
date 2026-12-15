"""Builder konten Bagian Awal, Bab I, Bab II, Bab III, Bab V, Daftar Pustaka, Lampiran,
dan Output Tambahan (Daftar Bukti & Checklist Final) untuk Laporan Project.

Seluruh metode menuliskan konten secara sinkron ke dokumen Word (.docx) dan berkas Markdown (.md).
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt
import pandas as pd

from src.config import DOCS_DATA_DIR, FIGURES_DIR, SRC_DIR
from src.report_docx_utils import (
    BLACK,
    add_body_paragraph,
    add_borderless_signature_block,
    add_bullet_item,
    add_bw_table,
    add_chapter_heading,
    add_code_block,
    add_equation_line,
    add_field_to_paragraph,
    add_figure_from_file,
    add_numbered_item,
    add_screenshot_placeholder,
    add_sub_heading,
    add_sub_sub_heading,
    insert_pageref_list_entry_before,
    start_arabic_body_section,
)


def fmt_id(val: float, decimals: int = 4) -> str:
    """Memformat angka float ke konvensi desimal koma bahasa Indonesia."""
    if pd.isna(val):
        return "-"
    s = f"{float(val):,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_int_id(val: int) -> str:
    """Memformat bilangan bulat dengan pemisah ribuan titik bahasa Indonesia."""
    if pd.isna(val):
        return "-"
    return f"{int(val):,}".replace(",", ".")


def fmt_pm_id(text: str) -> str:
    """Mengubah pemisah desimal titik pada string '0.8187 ± 0.0303' menjadi koma Indonesia."""
    if pd.isna(text):
        return "-"
    return str(text).replace(".", ",")


class DualReportWriter:
    """Penulis sinkron ke satu dokumen Word (.docx) dan kumpulan berkas Markdown (.md) per bab."""

    def __init__(self, doc) -> None:
        self.doc = doc
        self.md_sections: Dict[str, List[str]] = {}
        self.current_md_key: str = "00_bagian_awal"
        self.md_sections[self.current_md_key] = []
        self.figures_registry: List[Tuple[str, str, str]] = []
        self.tables_registry: List[Tuple[str, str, str]] = []
        self._bm_counter: int = 100
        self.daftar_gambar_anchor = None
        self.daftar_tabel_anchor = None

    def _next_bm_id(self) -> int:
        self._bm_counter += 1
        return self._bm_counter

    def populate_daftar_gambar_and_tabel(self) -> None:
        """Mengisi Daftar Gambar dan Daftar Tabel di Bagian Awal dengan dot leader & PAGEREF dinamis."""
        if self.daftar_gambar_anchor is not None:
            for num, title, bm_name in self.figures_registry:
                insert_pageref_list_entry_before(
                    self.daftar_gambar_anchor,
                    f"{num} {title}".strip(),
                    bm_name,
                    tab_pos_cm=13.8,
                )
            p_el = self.daftar_gambar_anchor._p
            p_el.getparent().remove(p_el)

        if self.daftar_tabel_anchor is not None:
            for num, title, bm_name in self.tables_registry:
                insert_pageref_list_entry_before(
                    self.daftar_tabel_anchor,
                    f"{num} {title}".strip(),
                    bm_name,
                    tab_pos_cm=13.8,
                )
            p_el = self.daftar_tabel_anchor._p
            p_el.getparent().remove(p_el)

    def switch_md(self, key: str) -> None:
        self.current_md_key = key
        if key not in self.md_sections:
            self.md_sections[key] = []

    def _md(self, line: str) -> None:
        self.md_sections[self.current_md_key].append(line)

    def h1(self, title: str, page_break: bool = True) -> None:
        add_chapter_heading(self.doc, title, page_break=page_break)
        self._md(f"# {title}\n")

    def h2(self, title: str) -> None:
        add_sub_heading(self.doc, title)
        self._md(f"## {title}\n")

    def h3(self, title: str) -> None:
        add_sub_sub_heading(self.doc, title)
        self._md(f"### {title}\n")

    def p(self, text: str, alignment=WD_ALIGN_PARAGRAPH.JUSTIFY, bold: bool = False, italic: bool = False, space_after: float = 6.0) -> None:
        add_body_paragraph(self.doc, text, alignment=alignment, bold=bold, italic=italic, space_after_pt=space_after)
        self._md(f"{text}\n")

    def bullet(self, text: str) -> None:
        add_bullet_item(self.doc, text)
        self._md(f"- {text}")

    def numbered(self, prefix: str, text: str) -> None:
        add_numbered_item(self.doc, prefix, text)
        self._md(f"{prefix} {text}")

    def md_blank(self) -> None:
        self._md("")

    def eq(self, formula_text: str, eq_number: str) -> None:
        add_equation_line(self.doc, formula_text, eq_number)
        self._md(f"\n> *{formula_text}*  **({eq_number})**\n")

    def table(
        self,
        caption: str,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        col_widths_cm: Optional[Sequence[float]] = None,
        right_align_cols: Optional[Sequence[int]] = None,
        center_align_cols: Optional[Sequence[int]] = None,
        font_size: float = 9.2,
        footnote: Optional[str] = None,
    ) -> None:
        parts = caption.split(" ", 2)
        t_num = " ".join(parts[:2]) if len(parts) >= 2 else caption
        t_title = parts[2] if len(parts) >= 3 else ""
        bm_id = self._next_bm_id()
        bm_name = f"bm_tbl_{len(self.tables_registry) + 1}"
        self.tables_registry.append((t_num, t_title, bm_name))

        add_bw_table(
            self.doc,
            caption=caption,
            headers=headers,
            rows=rows,
            col_widths_cm=col_widths_cm,
            right_align_cols=right_align_cols,
            center_align_cols=center_align_cols,
            font_size=font_size,
            footnote=footnote,
            bookmark_id=bm_id,
            bookmark_name=bm_name,
        )

        # Markdown table
        self._md(f"\n**{caption}**\n")
        self._md("| " + " | ".join(str(h) for h in headers) + " |")
        right_set = set(right_align_cols or [])
        center_set = set(center_align_cols or [])
        aligns = []
        for idx in range(len(headers)):
            if idx in right_set:
                aligns.append("---:")
            elif idx in center_set:
                aligns.append(":---:")
            else:
                aligns.append("---")
        self._md("| " + " | ".join(aligns) + " |")
        for r in rows:
            escaped = [str(v).replace("|", "\\|").replace("\n", " ") for v in r]
            self._md("| " + " | ".join(escaped) + " |")
        if footnote:
            self._md(f"\n*{footnote}*\n")
        else:
            self._md("")

    def figure(
        self,
        image_path: Path,
        caption: str,
        what_is_shown: str,
        rel_path_str: str,
        max_width_cm: float = 13.6,
        max_height_cm: float = 11.2,
        mermaid_code: Optional[str] = None,
    ) -> None:
        parts = caption.split(" ", 2)
        f_num = " ".join(parts[:2]) if len(parts) >= 2 else caption
        f_title = parts[2] if len(parts) >= 3 else ""
        bm_id = self._next_bm_id()
        bm_name = f"bm_fig_{len(self.figures_registry) + 1}"
        self.figures_registry.append((f_num, f_title, bm_name))

        add_figure_from_file(
            self.doc,
            image_path=image_path,
            caption=caption,
            max_width_cm=max_width_cm,
            max_height_cm=max_height_cm,
            bookmark_id=bm_id,
            bookmark_name=bm_name,
        )

        if mermaid_code:
            self._md(f"\n`[GAMBAR DIAGRAM]` *(File hitam-putih siap pakai: `{rel_path_str}`)*\n")
            self._md("```mermaid")
            self._md(mermaid_code.strip())
            self._md("```\n")
        self._md(f"`[TEMPEL GAMBAR: {rel_path_str}, {what_is_shown}]`\n")
        self._md(f"<p align=\"center\"><strong>{caption}</strong></p>\n")

    def screenshot(self, caption: str, placeholder_desc: str) -> None:
        parts = caption.split(" ", 2)
        f_num = " ".join(parts[:2]) if len(parts) >= 2 else caption
        f_title = parts[2] if len(parts) >= 3 else ""
        bm_name = f"bm_fig_{len(self.figures_registry) + 1}"
        self.figures_registry.append((f_num, f_title, bm_name))

        placeholder_str = f"[TEMPEL SCREENSHOT: {placeholder_desc}]"
        add_screenshot_placeholder(self.doc, placeholder_str, caption)
        self._md(f"\n`{placeholder_str}`\n")
        self._md(f"<p align=\"center\"><strong>{caption}</strong></p>\n")

    def code(self, caption: str, code_text: str, lang: str = "python") -> None:
        add_code_block(self.doc, caption, code_text)
        self._md(f"\n**{caption}**\n")
        self._md(f"```{lang}")
        self._md(code_text.rstrip("\n"))
        self._md("```\n")


# ==============================================================================
# BAGIAN AWAL (HALAMAN ROMAWI KECIL)
# ==============================================================================
def build_bagian_awal(w: DualReportWriter) -> None:
    w.switch_md("00_bagian_awal")

    # 1. HALAMAN SAMPUL
    add_body_paragraph(w.doc, "LAPORAN PROJECT", alignment=WD_ALIGN_PARAGRAPH.CENTER, font_size=16, bold=True, space_after_pt=6, line_spacing=1.15)
    add_body_paragraph(
        w.doc,
        "PREDIKSI PENYAKIT JANTUNG PADA EMPAT INSTITUSI MEDIS MENGGUNAKAN FEDERATED LEARNING (FEDAVG) PADA DATA NON-IID",
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        font_size=14,
        bold=True,
        space_after_pt=14,
        line_spacing=1.3,
    )
    add_body_paragraph(
        w.doc,
        "Disusun untuk Memenuhi Tugas Studi Kasus Kelompok (*Case Based Method*)\n"
        "Mata Kuliah Pembelajaran Mesin (INF11123)\n"
        "Dosen Pengampu: Marisha Pertiwi, S.Tr.Kom., M.Kom [tambahkan dosen lain jika ada]",
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        font_size=12,
        space_after_pt=18,
        line_spacing=1.35,
    )

    # Kotak placeholder LOGO UMRAH hitam-putih
    add_screenshot_placeholder(
        w.doc,
        "[TEMPEL LOGO UMRAH]\n(Ukuran disarankan: lebar 4,5 cm, rata tengah)",
        "",
    )
    # Hapus caption kosong yang ditambahkan helper agar tidak ada spasi ekstra
    w.doc.paragraphs[-1].paragraph_format.space_after = Pt(12)

    add_body_paragraph(
        w.doc,
        "Disusun oleh:\n"
        "**[NAMA KELOMPOK]**\n"
        "[NAMA ANGGOTA 1] – [NIM 1]\n"
        "[NAMA ANGGOTA 2] – [NIM 2]\n"
        "[NAMA ANGGOTA 3] – [NIM 3]\n"
        "[NAMA ANGGOTA 4] – [NIM 4]\n"
        "[NAMA ANGGOTA 5] – [NIM 5]\n"
        "[NAMA ANGGOTA 6] – [NIM 6]\n"
        "*(hapus baris anggota yang tidak terpakai)*",
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        font_size=12,
        space_after_pt=20,
        line_spacing=1.3,
    )
    add_body_paragraph(
        w.doc,
        "**PROGRAM STUDI INFORMATIKA**\n"
        "**JURUSAN TEKNIK ELEKTRO DAN INFORMATIKA**\n"
        "**FAKULTAS TEKNIK DAN TEKNOLOGI KEMARITIMAN**\n"
        "**UNIVERSITAS MARITIM RAJA ALI HAJI**\n"
        "**[KOTA]**\n"
        "**[TAHUN]**",
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        font_size=12,
        space_after_pt=0,
        line_spacing=1.3,
    )

    # Markdown Sampul
    w._md(
        "# HALAMAN SAMPUL\n\n"
        "**LAPORAN PROJECT**\n\n"
        "**PREDIKSI PENYAKIT JANTUNG PADA EMPAT INSTITUSI MEDIS MENGGUNAKAN FEDERATED LEARNING (FEDAVG) PADA DATA NON-IID**\n\n"
        "Disusun untuk Memenuhi Tugas Studi Kasus Kelompok (*Case Based Method*)  \n"
        "Mata Kuliah Pembelajaran Mesin (INF11123)  \n"
        "Dosen Pengampu: Marisha Pertiwi, S.Tr.Kom., M.Kom [tambahkan dosen lain jika ada]\n\n"
        "`[TEMPEL LOGO UMRAH]`\n\n"
        "Disusun oleh:  \n"
        "**[NAMA KELOMPOK]**  \n"
        "[NAMA ANGGOTA 1] – [NIM 1]  \n"
        "[NAMA ANGGOTA 2] – [NIM 2]  \n"
        "[NAMA ANGGOTA 3] – [NIM 3]  \n"
        "[NAMA ANGGOTA 4] – [NIM 4]  \n"
        "[NAMA ANGGOTA 5] – [NIM 5]  \n"
        "[NAMA ANGGOTA 6] – [NIM 6] *(hapus yang tidak terpakai)*\n\n"
        "**PROGRAM STUDI INFORMATIKA**  \n"
        "**JURUSAN TEKNIK ELEKTRO DAN INFORMATIKA**  \n"
        "**FAKULTAS TEKNIK DAN TEKNOLOGI KEMARITIMAN**  \n"
        "**UNIVERSITAS MARITIM RAJA ALI HAJI**  \n"
        "**[KOTA]**  \n"
        "**[TAHUN]**\n\n---\n"
    )

    # 2. LEMBAR PENGESAHAN
    w.h1("LEMBAR PENGESAHAN", page_break=True)
    w.p(
        "Laporan *Project* Studi Kasus Kelompok (*Case Based Method*) dengan judul **\"Prediksi Penyakit Jantung pada Empat Institusi Medis Menggunakan Federated Learning (FedAvg) pada Data Non-IID\"** telah disusun dan disahkan untuk memenuhi persyaratan evaluasi pada Mata Kuliah Pembelajaran Mesin (INF11123), Program Studi Informatika, Jurusan Teknik Elektro dan Informatika, Fakultas Teknik dan Teknologi Kemaritiman, Universitas Maritim Raja Ali Haji."
    )
    add_bw_table(
        w.doc,
        caption="",
        headers=["Keterangan", "Isian"],
        rows=[
            ["Nama Kelompok", "[NAMA KELOMPOK]"],
            ["Anggota 1", "[NAMA ANGGOTA 1] – [NIM 1]"],
            ["Anggota 2", "[NAMA ANGGOTA 2] – [NIM 2]"],
            ["Anggota 3", "[NAMA ANGGOTA 3] – [NIM 3]"],
            ["Anggota 4", "[NAMA ANGGOTA 4] – [NIM 4]"],
            ["Anggota 5", "[NAMA ANGGOTA 5] – [NIM 5]"],
            ["Anggota 6", "[NAMA ANGGOTA 6] – [NIM 6] (hapus yang tidak terpakai)"],
            ["Mata Kuliah", "Pembelajaran Mesin (INF11123)"],
            ["Program Studi", "Informatika, Universitas Maritim Raja Ali Haji"],
        ],
        col_widths_cm=[4.2, 9.6],
        font_size=10.5,
    )
    w._md(
        "| Keterangan | Isian |\n"
        "|---|---|\n"
        "| Nama Kelompok | [NAMA KELOMPOK] |\n"
        "| Anggota 1 | [NAMA ANGGOTA 1] – [NIM 1] |\n"
        "| Anggota 2 | [NAMA ANGGOTA 2] – [NIM 2] |\n"
        "| Anggota 3 | [NAMA ANGGOTA 3] – [NIM 3] |\n"
        "| Anggota 4 | [NAMA ANGGOTA 4] – [NIM 4] |\n"
        "| Anggota 5 | [NAMA ANGGOTA 5] – [NIM 5] |\n"
        "| Anggota 6 | [NAMA ANGGOTA 6] – [NIM 6] *(hapus yang tidak terpakai)* |\n"
        "| Mata Kuliah | Pembelajaran Mesin (INF11123) |\n"
        "| Program Studi | Informatika, Universitas Maritim Raja Ali Haji |\n\n"
    )
    w.p("[KOTA], [TAHUN]", alignment=WD_ALIGN_PARAGRAPH.RIGHT, space_after=10)
    add_borderless_signature_block(
        w.doc,
        left_top="Mengetahui / Mengesahkan,\nDosen Pengampu Mata Kuliah",
        left_bottom="Marisha Pertiwi, S.Tr.Kom., M.Kom\n[tambahkan dosen lain jika ada]",
        right_top="Perwakilan Kelompok Penyusun,\n[NAMA KELOMPOK]",
        right_bottom="[NAMA ANGGOTA 1]\nNIM. [NIM 1]",
    )
    w._md(
        "**Mengetahui / Mengesahkan,**  \n"
        "Dosen Pengampu Mata Kuliah: **Marisha Pertiwi, S.Tr.Kom., M.Kom** [tambahkan dosen lain jika ada]  \n"
        "Perwakilan Kelompok: **[NAMA ANGGOTA 1] – [NIM 1]** (`[NAMA KELOMPOK]`)\n\n---\n"
    )

    # 3. KATA PENGANTAR
    w.h1("KATA PENGANTAR", page_break=True)
    w.p(
        "Puji dan syukur dipanjatkan ke hadirat Tuhan Yang Maha Esa karena atas rahmat dan karunia-Nya, Laporan *Project* studi kasus kelompok (*Case Based Method*) berjudul **\"Prediksi Penyakit Jantung pada Empat Institusi Medis Menggunakan Federated Learning (FedAvg) pada Data Non-IID\"** dapat diselesaikan dengan baik dan tepat waktu. Laporan ini disusun sebagai salah satu dari empat produk akhir wajib pada Mata Kuliah Pembelajaran Mesin (INF11123), Program Studi Informatika, Fakultas Teknik dan Teknologi Kemaritiman, Universitas Maritim Raja Ali Haji."
    )
    w.p(
        "Pelaksanaan proyek ini mengintegrasikan sepuluh tahapan alur kerja *Data Science* dan *Machine Learning* secara sistematis, mulai dari pengumpulan dan validasi data mentah empat rumah sakit dari repositori UCI, pembuktian kuantitatif sifat *Non-IID* lintas institusi, pembersihan dan prapemrosesan data terdesentralisasi yang menjaga privasi pasien, pelatihan serta evaluasi komparatif tiga skenario eksperimen (*Local-only*, *Centralized*, serta *Federated Learning* berbasis *FedAvg* dan *FedProx*), hingga penerapan aplikasi web interaktif berbasis Streamlit."
    )
    w.p(
        "Tim penyusun menyampaikan terima kasih yang sebesar-besarnya kepada Ibu **Marisha Pertiwi, S.Tr.Kom., M.Kom** [tambahkan dosen lain jika ada] selaku Dosen Pengampu Mata Kuliah Pembelajaran Mesin (INF11123) atas arahan, bimbingan metodologis, dan kerangka evaluasi yang diberikan selama perkuliahan berlangsung. Ucapan terima kasih juga disampaikan kepada para peneliti utama pengumpul dataset *Heart Disease* UCI (Andras Janosi, M.D.; William Steinbrunn, M.D.; Matthias Pfisterer, M.D.; dan Robert Detrano, M.D., Ph.D.) yang telah menyediakan data terbuka berlisensi CC BY 4.0 bagi komunitas akademik."
    )
    w.p(
        "Tim penyusun menyadari bahwa laporan ini masih memiliki keterbatasan, baik dari sisi skala data historis maupun simulasi komputasi dalam satu proses. Oleh karena itu, kritik dan saran yang membangun sangat diharapkan demi penyempurnaan penelitian lanjutan pada bidang pembelajaran mesin terdesentralisasi di ranah kesehatan."
    )
    w.p("[KOTA], [TAHUN]\n\n[NAMA KELOMPOK]", alignment=WD_ALIGN_PARAGRAPH.RIGHT, space_after=6)

    # 4. ABSTRAK (1 PARAGRAF + KATA KUNCI)
    w.h1("ABSTRAK", page_break=True)
    w.p(
        "Pembangunan model prediksi penyakit jantung lintas rumah sakit sering terhambat oleh regulasi privasi rekam medis yang melarang pemindahan data mentah pasien ke server terpusat, sekaligus tantangan heterogenitas statistik (*Non-Independent and Identically Distributed* atau *Non-IID*) antar institusi. Proyek ini merancang, mengimplementasikan, dan mengevaluasi sistem klasifikasi biner risiko penyakit jantung berbasis *Federated Learning* menggunakan algoritma *Federated Averaging* (*FedAvg*) serta pembanding *Federated Proximal* (*FedProx*) pada empat institusi medis dalam dataset *Heart Disease* UCI (Cleveland Clinic Foundation, Hungarian Institute of Cardiology Budapest, University Hospital Zurich, dan V.A. Medical Center Long Beach; 920 baris mentah menjadi 918 baris bersih setelah penghapusan dua baris duplikat identik). Mengikuti sepuluh tahap *Data Science* yang ketat terhadap pencegahan *data leakage*, prapemrosesan numerik dijalankan secara terdesentralisasi melalui agregasi statistik ringkas (*n*, jumlah, dan jumlah kuadrat) dari partisi latih saja, menghasilkan 36 fitur masukan bagi arsitektur *Multilayer Perceptron* (MLP) PyTorch (`36 -> 32 -> 16 -> 1`, 1.729 parameter) yang dievaluasi pada lima *random seed* (`42, 123, 456, 789, 2024`). Pengujian kuantitatif membuktikan sifat *Non-IID* ekstrem antar rumah sakit, ditandai oleh *label skew* signifikan (Chi-Square = 157,38; *p* = 6,73×10⁻³⁴; Cramér's *V* = 0,4136; proporsi positif 36,05% di Hungarian hingga 93,50% di Switzerland) serta perbedaan pola nilai hilang yang tajam. Pada evaluasi data uji (*Global Test Micro* lintas lima *seed*), skenario *Centralized* sebagai batas atas teoretis yang melanggar privasi meraih *Accuracy* 0,8374 ± 0,0166, *F1-Score* 0,8562 ± 0,0122, dan *ROC-AUC* 0,9147 ± 0,0157. Skenario *FedAvg* memperoleh *Accuracy* 0,8101 ± 0,0242, *F1-Score* 0,8328 ± 0,0218, dan *ROC-AUC* 0,8911 ± 0,0176 (sedikit di bawah *Local-only* pada akurasi gabungan akibat *client drift*), sementara penambahan regularisasi proksimal *FedProx* (μ = 0,1) berhasil melampaui *Local-only* pada *ROC-AUC* (0,8980 ± 0,0138 vs 0,8941 ± 0,0199) dan *Specificity* (0,8097 ± 0,0608 vs 0,7871 ± 0,0476) dengan total biaya komunikasi kurang dari 1 MB (rata-rata 853,69–950,95 KB). Institusi dengan kualitas data mentah tersulit, yaitu V.A. Medical Center Long Beach, memperoleh manfaat terbesar dari *FedAvg* dengan lonjakan *Accuracy* +6,00 poin persentase (0,7067 menjadi 0,7667) dan *F1-Score* +5,91 poin persentase (0,7913 menjadi 0,8504). Seluruh model dan hasil telah diterapkan dalam aplikasi web interaktif Streamlit dengan *disclaimer* tegas bahwa sistem berbasis data historis era 1980-an ini bukan merupakan alat diagnosis medis.",
        space_after=10,
    )
    w.p(
        "**Kata Kunci:** *Federated Learning*, *FedAvg*, *FedProx*, *Non-IID*, Penyakit Jantung, *Multilayer Perceptron*, Privasi Medis."
    )

    # 5. DAFTAR ISI, DAFTAR GAMBAR, DAFTAR TABEL (Word dynamic fields + catatan update)
    w.h1("DAFTAR ISI", page_break=True)
    p_toc = w.doc.add_paragraph()
    p_toc.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_toc.paragraph_format.line_spacing = 1.5
    add_field_to_paragraph(p_toc, 'TOC \\o "1-3" \\h \\z \\u', font_size=11.0, italic=True)
    w._md(
        "*Catatan Word: Daftar Isi pada berkas `.docx` telah menggunakan field dinamis `TOC`. Buka di Microsoft Word, tekan `Ctrl+A` lalu `F9` (atau klik kanan -> Update Field) untuk mengisi nomor halaman otomatis.*\n\n"
        "- HALAMAN SAMPUL\n"
        "- LEMBAR PENGESAHAN\n"
        "- KATA PENGANTAR\n"
        "- ABSTRAK\n"
        "- DAFTAR ISI\n"
        "- DAFTAR GAMBAR\n"
        "- DAFTAR TABEL\n"
        "- BAB I PENDAHULUAN (1.1, 1.2, 1.3)\n"
        "- BAB II TINJAUAN PUSTAKA (2.1, 2.2, 2.3, 2.4)\n"
        "- BAB III METODOLOGI (3.1, 3.2, 3.3, 3.4)\n"
        "- BAB IV HASIL DAN PEMBAHASAN (4.1 s.d. 4.9)\n"
        "- BAB V PENUTUP (5.1, 5.2, 5.3)\n"
        "- DAFTAR PUSTAKA\n"
        "- LAMPIRAN (Lampiran 1 s.d. Lampiran 6)\n"
    )

    w.h1("DAFTAR GAMBAR", page_break=True)
    w.daftar_gambar_anchor = w.doc.add_paragraph()
    w._md("*Daftar gambar tersinkronisasi otomatis pada akhir pembuatan laporan (lihat daftar lengkap di bawah).*\n")

    w.h1("DAFTAR TABEL", page_break=True)
    w.daftar_tabel_anchor = w.doc.add_paragraph()
    w._md("*Daftar tabel tersinkronisasi otomatis pada akhir pembuatan laporan.*\n")


# ==============================================================================
# BAB I PENDAHULUAN
# ==============================================================================
def build_bab1(w: DualReportWriter) -> None:
    start_arabic_body_section(w.doc)
    w.switch_md("01_bab1_pendahuluan")

    w.h1("BAB I PENDAHULUAN", page_break=False)
    w.p(
        "Bab ini menetapkan fondasi konseptual dan ruang lingkup studi kasus yang mendasari seluruh sepuluh tahap *Data Science* serta mengarahkan penyusunan empat produk akhir wajib proyek, yaitu Produk 1 (Dataset terkurasi), Produk 2 (*Source Code* modular), Produk 3 (Aplikasi Streamlit yang dapat dijalankan), dan Produk 4 (Laporan *Project* akademik)."
    )

    w.h2("1.1 Latar Belakang")
    w.p(
        "Penyakit jantung koroner merupakan salah satu penyebab utama morbiditas dan mortalitas global sehingga pemodelan prediktif berbasis rekaman klinis menjadi topik strategis dalam pembelajaran mesin medis. Metode *supervised learning* klasik seperti *Multilayer Perceptron* (MLP) umumnya mengasumsikan bahwa seluruh data pasien dari berbagai rumah sakit dapat dikumpulkan ke dalam satu server terpusat (*centralized learning*) sebelum proses pelatihan dijalankan. Namun, pada praktik klinis nyata, rekam medis pasien dilindungi oleh ketentuan etika dan regulasi privasi data kesehatan sehingga institusi medis tidak diperkenankan memindahkan atau menggabungkan data mentah pasien lintas rumah sakit."
    )
    w.p(
        "Di sisi lain, melatih model secara terpisah di masing-masing rumah sakit (*local-only learning*) sering menghasilkan kemampuan generalisasi yang lemah, terutama pada fasilitas kesehatan dengan jumlah sampel terbatas, ketidakseimbangan kelas yang tajam, atau tingkat kekosongan atribut (*missing value*) yang tinggi. *Federated Learning* hadir sebagai paradigma pembelajaran mesin terdesentralisasi yang memungkinkan beberapa institusi (*client*) melatih model secara kolaboratif melalui pertukaran pembaruan parameter bobot model ke server koordinator tanpa memindahkan satu pun baris data mentah pasien [1]. Algoritma dasar *Federated Averaging* (*FedAvg*) mengagregasi bobot lokal secara proporsional terhadap jumlah sampel latih tiap institusi, sementara ekstensi *Federated Proximal* (*FedProx*) menambahkan suku regularisasi proksimal untuk menekan penyimpangan pembaruan lokal (*client drift*) pada kondisi data heterogen [2]."
    )
    w.p(
        "Dataset *Heart Disease* dari UCI Machine Learning Repository [4] merepresentasikan skenario kolaborasi lintas institusi yang realistis karena secara alami terdiri atas empat basis data independen dari empat pusat medis internasional, yakni Cleveland Clinic Foundation (303 baris), Hungarian Institute of Cardiology di Budapest (294 baris), University Hospital Zurich di Switzerland (123 baris), dan V.A. Medical Center di Long Beach (200 baris) [3]. Keempat institusi ini menunjukkan sifat *Non-Independent and Identically Distributed* (*Non-IID*) yang sangat mencolok, mulai dari ketimpangan distribusi kelas positif (*label skew*) hingga perbedaan drastis kelengkapan pemeriksaan klinis lanjutan. Oleh karena itu, studi kasus kelompok (*Case Based Method*) pada Mata Kuliah Pembelajaran Mesin (INF11123) ini dirancang untuk menginvestigasi secara empiris dan jujur kinerja *FedAvg* serta *FedProx* dibandingkan dengan skenario *Local-only* dan batas atas *Centralized* pada data medis *Non-IID*, sekaligus menghasilkan empat produk akhir terpadu yang dapat direproduksi."
    )

    w.h2("1.2 Rumusan Masalah dan Tujuan")
    w.p(
        "Berdasarkan uraian latar belakang di atas, permasalahan yang dikaji dalam proyek ini dirumuskan ke dalam empat pertanyaan penelitian utama sebagai berikut:"
    )
    w.numbered("1.", "Bagaimana karakteristik statistik dan bukti kuantitatif sifat *Non-IID* (meliputi *label skew*, pergeseran distribusi fitur, dan pola *missing value*) pada keempat institusi medis dalam dataset *Heart Disease* UCI?")
    w.numbered("2.", "Bagaimana merancang alur *data cleaning*, prapemrosesan terdesentralisasi berbasis agregasi statistik ringkas, pemisahan data (*data splitting*), serta pemodelan *Federated Learning* (*FedAvg* dan *FedProx*) yang bebas dari kebocoran data (*data leakage*) tanpa menggabungkan data mentah pasien?")
    w.numbered("3.", "Bagaimana perbandingan kinerja klasifikasi biner risiko penyakit jantung antara skenario *Local-only*, *Centralized* (sebagai batas atas teoretis yang melanggar privasi), *FedAvg*, dan *FedProx* lintas lima *random seed* pada evaluasi *Global Test*, *Macro-Client*, dan per institusi, serta bagaimana pengaruh *local epochs*, jumlah ronde, parameter proksimal μ, dan fitur turunan terhadap performa serta biaya komunikasi?")
    w.numbered("4.", "Bagaimana mengemas model terlatih, simulasi *Federated Learning*, dan dokumentasi eksperimen ke dalam aplikasi web interaktif Streamlit yang mudah dijalankan serta memenuhi prinsip transparansi dan etika penggunaan data medis historis?")
    w.md_blank()

    w.p("Sejalan dengan rumusan masalah tersebut, tujuan pelaksanaan proyek ini adalah sebagai berikut:")
    w.numbered("1.", "Mengidentifikasi dan membuktikan secara kuantitatif derajat heterogenitas *Non-IID* antar empat rumah sakit menggunakan uji Kolmogorov–Smirnov dua sampel, uji Chi-Square independensi, *Cramér's V*, *Total Variation Distance* (TVD), dan *Jensen–Shannon Divergence* (JSD).")
    w.numbered("2.", "Membangun pipa prapemrosesan terdesentralisasi (*FederatedStatsClient* dan *FederatedStatsServer*) dan simulasi *Client*–*Server* (*FederatedClient* dan *FederatedServer*) dengan validasi *assertion* anti-*data leakage* dan reproduksibilitas deterministik.")
    w.numbered("3.", "Mengevaluasi secara objektif dan komprehensif keunggulan, kelemahan, *client drift*, institusi yang paling diuntungkan, *ablation study*, *permutation importance*, serta *trade-off* biaya komunikasi dan privasi antar skenario eksperimen.")
    w.numbered("4.", "Membangun dan memverifikasi empat produk akhir wajib secara utuh, termasuk aplikasi Streamlit (`app/app.py`) yang dapat dijalankan dengan satu perintah beserta uji otomatis (*smoke test*) dan laporan akademik lengkap.")
    w.md_blank()

    w.h2("1.3 Batasan Masalah dan Manfaat")
    w.p(
        "Agar pelaksanaan studi kasus terarah dan terukur, proyek ini menerapkan sejumlah batasan teknis dan metodologis sebagai berikut: (a) dataset dibatasi pada versi standar 14 atribut (13 fitur klinis dan 1 target `num` yang dipetakan menjadi target biner `0` untuk `num = 0` dan `1` untuk `num` 1–4) dari empat institusi resmi UCI [4]; (b) simulasi *Federated Learning* dijalankan dalam satu proses Python pada perangkat CPU lokal tanpa komunikasi jaringan fisik sungguhan, namun struktur kode memisahkan secara tegas objek data *Client* dan *Server*; (c) arsitektur model dibatasi pada *Multilayer Perceptron* (MLP) PyTorch (`input -> 32 -> 16 -> 1`, aktivasi ReLU, *dropout* 0,2) dengan fungsi *loss* `BCEWithLogitsLoss` berbobot `pos_weight` lokal; dan (d) seluruh eksperimen bersifat akademik menggunakan data historis era 1980-an sehingga model maupun aplikasi **bukan merupakan alat diagnosis medis**."
    )
    w.p(
        "Secara akademik, proyek ini memberikan pemahaman menyeluruh bagi mahasiswa Informatika mengenai penerapan sepuluh tahap *Data Science* pada persoalan medis *Non-IID*, pencegahan kebocoran data secara disiplin, serta dinamika algoritma *FedAvg* dan *FedProx*. Secara praktis dan teknis, proyek ini menghasilkan repositori kode modular yang dapat direproduksi penuh (`SEED = 42` dan lima *seed* evaluasi), dokumentasi dataset yang transparan (termasuk *MANIFEST* SHA-256, kamus data, dan log pembersihan), serta prototipe antarmuka Streamlit interaktif yang dapat dimanfaatkan sebagai sarana demonstrasi edukatif konsep *Federated Learning* di lingkungan perkuliahan."
    )


# ==============================================================================
# BAB II TINJAUAN PUSTAKA
# ==============================================================================
def build_bab2(w: DualReportWriter) -> None:
    w.switch_md("02_bab2_tinjauan_pustaka")
    w.h1("BAB II TINJAUAN PUSTAKA", page_break=True)
    w.p(
        "Bab ini menguraikan landasan teori yang menopang tahap *Data Understanding* (Tahap 2), *Exploratory Data Analysis* (Tahap 3), *Model Training* (Tahap 8), dan *Model Evaluation* (Tahap 9), yang berkontribusi langsung pada penyusunan Produk 2 (*Source Code*) dan Produk 4 (Laporan *Project*)."
    )

    w.h2("2.1 Supervised Classification dan Multilayer Perceptron")
    w.p(
        "*Supervised classification* merupakan cabang pembelajaran mesin yang mempelajari fungsi pemetaan dari vektor fitur masukan *x* ke label kelas diskrit *y* berdasarkan himpunan data berlabel [5]. Pada klasifikasi biner risiko penyakit jantung, keluaran model berupa skor probabilitas terkalibrasi *p* dalam rentang [0, 1] yang merepresentasikan kemungkinan keberadaan penyempitan arteri koroner (*kelas 1*) terhadap kondisi tanpa penyempitan signifikan (*kelas 0*). Keputusan kelas diskrit diperoleh melalui perbandingan probabilitas terhadap ambang keputusan standar sebesar 0,50."
    )
    w.p(
        "*Multilayer Perceptron* (MLP) atau *feedforward neural network* terdiri atas lapisan masukan, satu atau lebih lapisan tersembunyi (*hidden layer*) dengan transformasi afin diikuti fungsi aktivasi nonlinear, serta lapisan keluaran [5]. Aktivasi *Rectified Linear Unit* (ReLU), *f(z) = max(0, z)*, banyak dipilih karena menghindari saturasi gradien pada wilayah positif dan efisien secara komputasi di perangkat CPU. Untuk mencegah *overfitting* pada dataset medis berukuran kecil, teknik regularisasi *Dropout* menonaktifkan secara acak sebagian neuron (misalnya 20%) pada setiap langkah pelatihan, disertai regularisasi *weight decay* (L2) pada pengoptimal *Adam* [5]."
    )
    w.p(
        "Fungsi objektif yang digunakan pada klasifikasi biner berbasis logit mentah *z* adalah *Binary Cross-Entropy with Logits* (`BCEWithLogitsLoss`), yang menggabungkan fungsi sigmoid dan entropi silang secara stabil secara numerik. Guna mengatasi ketidakseimbangan kelas pada masing-masing rumah sakit, parameter pembobotan kelas positif `pos_weight` ditetapkan sebesar rasio jumlah sampel kelas negatif terhadap jumlah sampel kelas positif pada data latih lokal (`n_neg / n_pos`), seperti dinyatakan pada Persamaan (2.1)."
    )
    w.eq("L_BCE(z, y) = -[ w_pos * y * log(sigma(z)) + (1 - y) * log(1 - sigma(z)) ]", "2.1")
    w.p(
        "Pada Persamaan (2.1), *sigma(z) = 1 / (1 + exp(-z))* adalah fungsi aktivasi sigmoid dan *w_pos = n_neg / n_pos* bertindak sebagai penyeimbang penalti kesalahan kelas minoritas di setiap institusi."
    )

    w.h2("2.2 Federated Learning (FedAvg, FedProx, dan Data Non-IID)")
    w.p(
        "*Federated Learning* (FL) adalah kerangka pembelajaran mesin terdesentralisasi yang melatih satu model global bersama lintas *K* institusi (*client*) di bawah koordinasi server pusat, sambil menjaga data mentah tetap tersimpan secara lokal di masing-masing *client* [1]. Secara matematis, FL meminimalkan fungsi objektif global berbentuk rata-rata berbobot dari fungsi objektif lokal *F_k(w)* pada setiap *client* *k* dengan jumlah sampel latih *n_k* dan total sampel *N = Sum_k n_k*, sebagaimana dinyatakan pada Persamaan (2.2)."
    )
    w.eq("min_w F(w) = Sum_{k=1..K} (n_k / N) * F_k(w)", "2.2")
    w.p(
        "Algoritma *Federated Averaging* (*FedAvg*) yang diperkenalkan oleh McMahan *et al.* [1] menyelesaikan Persamaan (2.2) melalui serangkaian ronde komunikasi. Pada setiap ronde *t*, server menyebarkan bobot global terkini *w^(t)* ke *client* peserta; setiap *client* menjalankan pelatihan lokal berbasis gradien selama *E* *local epochs* pada data lokalnya menghasilkan bobot *w_k^(t+1)*; lalu server mengagregasi seluruh pembaruan bobot tersebut menggunakan rata-rata berbobot jumlah sampel seperti pada Persamaan (2.3)."
    )
    w.eq("w^(t+1) = Sum_{k=1..K} (n_k / N) * w_k^(t+1)", "2.3")
    w.p(
        "Meskipun efisien secara komunikasi pada data homogen (*Independent and Identically Distributed* atau IID), *FedAvg* rentan mengalami degradasi konvergensi pada kondisi *Non-IID*, yaitu ketika distribusi bersama *P_k(x, y)* berbeda antar *client* [2]. Dalam konteks medis lintas rumah sakit, heterogenitas *Non-IID* muncul dalam empat wujud utama: (1) *label distribution skew* (perbedaan prevalensi penyakit antar rumah sakit), (2) *feature distribution skew* (perbedaan demografi usia atau profil fisiologis pasien), (3) *quantity skew* (perbedaan jumlah rekam pasien antar fasilitas), dan (4) *missingness skew* (perbedaan ketersediaan alat uji diagnostik lanjutan seperti fluoroskopi atau pemindaian talium). Ketika *local epochs* (*E*) terlalu besar pada data *Non-IID*, bobot lokal setiap *client* bergeser menuju optimum lokal masing-masing (*client drift*), sehingga rata-rata bobot di server melenceng dari optimum global [2]."
    )
    w.p(
        "Untuk meredam *client drift*, Li *et al.* [2] mengusulkan algoritma *Federated Proximal* (*FedProx*) yang menambahkan suku penalti proksimal kuadratik pada fungsi objektif lokal setiap *client* seperti pada Persamaan (2.4)."
    )
    w.eq("h_k(w; w^(t)) = F_k(w) + (mu / 2) * || w - w^(t) ||_2^2", "2.4")
    w.p(
        "Parameter hiperparameter μ ≥ 0 mengatur seberapa kuat bobot lokal ditahan agar tidak menjauh dari bobot global *w^(t)*. Apabila μ = 0, *FedProx* secara matematis identik dengan *FedAvg*. Sebaliknya, nilai μ > 0 (misalnya 0,01 atau 0,1) membatasi penyimpangan pembaruan lokal tanpa menambah biaya komunikasi sedikit pun karena suku proksimal dihitung sepenuhnya di sisi *client* [2]."
    )

    w.h2("2.3 Metrik Evaluasi")
    w.p(
        "Evaluasi klasifikasi biner pada domain medis tidak cukup bertumpu pada *accuracy* semata, terutama apabila prevalensi penyakit sangat timpang antar institusi seperti Switzerland (93,50% positif). Oleh sebab itu, proyek ini mengadopsi rangkaian metrik menyeluruh berbasis *confusion matrix* yang terdiri atas *True Positive* (TP), *True Negative* (TN), *False Positive* (FP), dan *False Negative* (FN):"
    )
    w.bullet("**Accuracy** = `(TP + TN) / (TP + TN + FP + FN)`: proporsi total prediksi benar di seluruh sampel uji.")
    w.bullet("**Precision** = `TP / (TP + FP)`: proporsi pasien yang diprediksi berisiko dan benar-benar positif penyakit jantung.")
    w.bullet("**Recall (Sensitivity)** = `TP / (TP + FN)`: kemampuan model mendeteksi pasien positif secara benar; sangat krusial di ranah klinis karena *False Negative* berarti kasus penyakit jantung terlewat.")
    w.bullet("**Specificity** = `TN / (TN + FP)`: kemampuan model mengenali pasien sehat (kelas negatif) secara benar, mencegah *over-prediction* kelas mayoritas.")
    w.bullet("**F1-Score** = `2 * (Precision * Recall) / (Precision + Recall)`: rata-rata harmonik antara *precision* dan *recall*.")
    w.bullet("**ROC-AUC** (*Area Under the Receiver Operating Characteristic Curve*): ukuran kemampuan diskriminasi probabilitas model lintas seluruh ambang keputusan (*threshold-independent*), dihitung aman dengan penanganan `NaN` apabila suatu partisi uji hanya memuat satu kelas unik.")
    w.md_blank()
    w.p(
        "Pada evaluasi multi-*client*, proyek ini melaporkan tiga sudut pandang secara serempak: (1) *Global Test (Micro)* yang menggabungkan seluruh prediksi uji lintas empat rumah sakit untuk menilai performa populasi total secara stabil, (2) *Macro-Client* yang menghitung rata-rata aritmetika metrik keempat institusi agar institusi kecil mendapat bobot setara, dan (3) evaluasi *per-client* untuk memetakan institusi mana yang memperoleh manfaat atau justru mengalami *negative transfer*. Seluruh metrik dilaporkan sebagai *mean ± standard deviation* lintas lima *random seed* guna mengendalikan variansi sampel kecil."
    )

    w.h2("2.4 Dataset Heart Disease UCI")
    w.p(
        "Dataset *Heart Disease* dipublikasikan melalui UCI Machine Learning Repository oleh Janosi, Steinbrunn, Pfisterer, dan Detrano (1989) dengan pengenal objek digital (DOI) `https://doi.org/10.24432/C52P4X` di bawah lisensi terbuka **Creative Commons Attribution 4.0 International (CC BY 4.0)** [4]. Studi pionir mengenai penerapan algoritma probabilistik lintas negara pada kumpulan data ini dipublikasikan oleh Detrano *et al.* pada jurnal *American Journal of Cardiology* volume 64 halaman 304–310 tahun 1989 [3]. Meskipun arsip mentah memuat 76 atribut, literatur pembelajaran mesin secara konsisten memakai subset resmi 14 atribut standar (13 fitur klinis ditambah label angiografi `num` bernilai 0 hingga 4) karena salinan 76 atribut pada sebagian institusi diketahui pernah mengalami kerusakan catatan di repositori asli."
    )
    w.p(
        "Distribusi referensi jumlah baris dan kelas `num` (0 sampai 4) menurut dokumentasi resmi UCI (`heart-disease.names`) yang dijadikan tolok ukur validasi integritas data disajikan pada Tabel 2.1."
    )
    w.table(
        caption="Tabel 2.1 Ringkasan Empat Institusi Medis dan Distribusi Label Referensi Dokumentasi UCI",
        headers=["Client", "Institusi Medis", "Total Baris", "num=0", "num=1", "num=2", "num=3", "num=4", "Target=1 (%)"],
        rows=[
            ["cleveland", "Cleveland Clinic Foundation", "303", "164", "55", "36", "35", "13", "45,87%"],
            ["hungarian", "Hungarian Institute of Cardiology, Budapest", "294", "188", "37", "26", "28", "15", "36,05%"],
            ["switzerland", "University Hospital, Zurich, Switzerland", "123", "8", "48", "32", "30", "5", "93,50%"],
            ["va_long_beach", "V.A. Medical Center, Long Beach", "200", "51", "56", "41", "42", "10", "74,50%"],
            ["Total", "Gabungan Empat Institusi", "920", "411", "196", "135", "135", "43", "55,33%"],
        ],
        col_widths_cm=[2.0, 4.3, 1.2, 0.9, 0.9, 0.9, 0.9, 0.9, 1.8],
        right_align_cols=[2, 3, 4, 5, 6, 7, 8],
        font_size=9.0,
        footnote="Sumber: Dokumentasi resmi UCI Machine Learning Repository (Janosi et al., 1989; DOI: 10.24432/C52P4X).",
    )
    w.p(
        "Tabel 2.1 memperlihatkan ketimpangan prevalensi kelas positif yang ekstrem sejak dokumentasi sumber: Switzerland memiliki 93,50% kasus positif (hanya 8 pasien kelas negatif dari 123 baris), sedangkan Hungarian hanya 36,05% positif. Ketimpangan ini merupakan tantangan inti *Non-IID* sekaligus alasan perlunya peringatan reliabilitas sampel kecil pada evaluasi *per-client* Switzerland."
    )
    w.p(
        "Sesuai permintaan resmi penyedia dataset UCI *Heart Disease* [4], penulis menyampaikan penghargaan dan ucapan terima kasih kepada para peneliti utama pengumpul data klinis pada masing-masing institusi: **Andras Janosi, M.D.** (*Hungarian Institute of Cardiology, Budapest*), **William Steinbrunn, M.D.** (*University Hospital, Zurich*), **Matthias Pfisterer, M.D.** (*University Hospital, Basel*), serta **Robert Detrano, M.D., Ph.D.** (*V.A. Medical Center, Long Beach* dan *Cleveland Clinic Foundation*)."
    )


# ==============================================================================
# BAB III METODOLOGI
# ==============================================================================
def build_bab3(w: DualReportWriter) -> None:
    w.switch_md("03_bab3_metodologi")
    w.h1("BAB III METODOLOGI", page_break=True)
    w.p(
        "Bab ini merinci rancangan metodologis seluruh sepuluh tahap *Data Science* (dari Tahap 1 *Data Collection* hingga Tahap 10 *Deployment*, diawali Fase 0 *Setup Proyek*), arsitektur simulasi *Federated Learning* (*Client*–*Server*), konfigurasi perangkat lunak serta *hyperparameter*, dan protokol perbandingan tiga skenario eksperimen yang bermuara pada pemenuhan keempat produk akhir wajib (Dataset, *Source Code*, Aplikasi Streamlit, dan Laporan *Project*)."
    )

    w.h2("3.1 Alur 10 Tahap Data Science")
    w.p(
        "Pelaksanaan proyek mengikuti alur sepuluh tahap *Data Science* yang terstruktur dan berfase agar setiap keputusan prapemrosesan, pemodelan, maupun evaluasi dapat diaudit secara objektif. Pemisahan fase ini sekaligus menegakkan disiplin anti-*data leakage*, yakni seluruh statistik imputasi dan standardisasi baru di-fit pada Tahap 7 setelah partisi *train/validation/test* terbentuk, sedangkan data uji (*test set*) dikunci sepenuhnya hingga Tahap 9. Visualisasi alur menyeluruh beserta pemetaannya ke empat produk akhir disajikan pada Gambar 3.1."
    )
    mermaid_3_1 = """
flowchart TD
    F0["Fase 0: Setup Proyek (config.py, utils.py, SEED=42)"] --> T1["Tahap 1: Data Collection (4 file raw UCI, SHA-256, MANIFEST)"]
    T1 --> T2["Tahap 2: Data Understanding (Validasi num 0-4, kamus_data.md)"]
    T2 --> T3["Tahap 3: EDA & Bukti Non-IID (6 grafik, KS, Chi2, TVD/JSD)"]
    T3 --> T4["Tahap 4: Data Cleaning (Per-client tanpa imputasi, cleaning_log.csv)"]
    T4 --> T5["Tahap 5: Data Preprocessing (Pipeline federated n, sum, sum_sq)"]
    T5 --> T6["Tahap 6: Feature Selection (Audit bebas label: VIF, variansi)"]
    T6 --> T7["Tahap 7: Data Splitting (Stratified 70/15/15, fit train, assert anti-leakage)"]
    T7 --> T8["Tahap 8: Model Training (Local-only, Centralized, FedAvg, FedProx)"]
    T8 --> T9["Tahap 9: Model Evaluation (TEST 5 seed, Ablation, Perm. Importance)"]
    T9 --> T10["Tahap 10: Deployment (Aplikasi Streamlit 5 menu & pytest)"]
    T4 --> P1["Produk 1: DATASET"]
    T8 --> P2["Produk 2: SOURCE CODE"]
    T10 --> P3["Produk 3: APLIKASI STREAMLIT"]
    T9 --> P4["Produk 4: LAPORAN PROJECT"]
"""
    w.figure(
        image_path=FIGURES_DIR / "fig3_1_alur_10_tahap.png",
        caption="Gambar 3.1 Diagram Alur 10 Tahap Data Science dan Pemetaan ke Empat Produk Akhir Wajib",
        what_is_shown="Diagram alur hitam-putih dari Fase 0 hingga Tahap 10 yang terhubung ke Produk 1 (Dataset), Produk 2 (Source Code), Produk 3 (Aplikasi), dan Produk 4 (Laporan).",
        rel_path_str="reports/figures/fig3_1_alur_10_tahap.png",
        max_width_cm=13.8,
        max_height_cm=9.5,
        mermaid_code=mermaid_3_1,
    )
    w.p(
        "Sebagaimana ditunjukkan pada Gambar 3.1, alur kerja berjalan searah tanpa siklus umpan balik dari data uji ke tahap pelatihan. Tahap 1, 2, dan 4 menghasilkan Produk 1 berupa kumpulan data mentah asli (*read-only*), data bersih per institusi, kamus data, log pembersihan, dan *MANIFEST*. Seluruh implementasi kode modular dari Fase 0 sampai Tahap 10 membentuk Produk 2 (*Source Code*), antarmuka interaktif pada Tahap 10 membentuk Produk 3 (Aplikasi Streamlit), dan sintesis seluruh luaran menjadi Produk 4 (Laporan *Project*). Pemetaan operasional setiap tahap terhadap modul kode dan artefak utamanya diringkas pada Tabel 3.1."
    )
    w.table(
        caption="Tabel 3.1 Pemetaan 10 Tahap Data Science terhadap Modul Kode, Artefak, dan Produk Akhir",
        headers=["Tahap", "Nama Tahap", "Modul Kode Utama", "Artefak Keluaran Utama", "Produk Akhir"],
        rows=[
            ["Fase 0", "Setup Proyek", "config.py, utils.py, check_env.py", "Struktur folder, requirements.txt", "2"],
            ["Tahap 1", "Data Collection", "src/data_collect.py", "dataset/raw/*, MANIFEST.md", "1, 2, 4"],
            ["Tahap 2", "Data Understanding", "src/data_understanding.py", "kamus_data.md, 4 tabel profil CSV", "1, 2, 4"],
            ["Tahap 3", "Exploratory Data Analysis", "src/eda.py", "fig01–fig06 (PNG), 4 tabel Non-IID", "2, 4"],
            ["Tahap 4", "Data Cleaning", "src/data_cleaning.py", "dataset/clean/*.csv, cleaning_log.csv", "1, 2, 4"],
            ["Tahap 5", "Data Preprocessing", "src/preprocessing.py", "Pipeline federated & uji dummy", "2, 4"],
            ["Tahap 6", "Feature Selection", "src/feature_selection.py", "Daftar 13 fitur final, tabel VIF", "2, 4"],
            ["Tahap 7", "Data Splitting", "src/data_splitting.py", "Tensor .pt, preprocessor .joblib, assert", "2, 4"],
            ["Tahap 8", "Model Training", "models.py, federated.py, train_all.py", "40 checkpoint .pt, 7 tabel training", "2, 3, 4"],
            ["Tahap 9", "Model Evaluation", "src/evaluate.py", "fig07–fig12 (PNG), 5 tabel evaluasi", "2, 3, 4"],
            ["Tahap 10", "Deployment", "inference.py, app.py, test_inference.py", "Aplikasi Streamlit 5 menu, README.md", "2, 3, 4"],
        ],
        col_widths_cm=[1.5, 2.9, 3.3, 4.3, 1.8],
        center_align_cols=[0, 4],
        font_size=8.8,
    )
    w.p(
        "Tabel 3.1 memastikan keterlacakan penuh (*end-to-end traceability*) antara setiap skrip eksekusi, artefak yang disimpan pada disk, dan empat produk akhir yang dikumpulkan oleh kelompok."
    )

    w.h2("3.2 Arsitektur Simulasi Federated")
    w.p(
        "Walaupun dieksekusi dalam satu proses Python berbasis CPU demi efisiensi dan kemudahan reproduksi di laptop mahasiswa, struktur kode memisahkan secara tegas peran sisi *Client* dan sisi *Server* pada dua tahap kritis, yaitu prapemrosesan statistik (`FederatedStatsClient` dan `FederatedStatsServer` pada `src/preprocessing.py`) serta pelatihan bobot jaringan saraf (`FederatedClient` dan `FederatedServer` pada `src/federated.py`). Setiap objek `FederatedClient` menyimpan salinan terisolasi dari matriks fitur dan label miliknya dan tidak pernah mengekspos baris data mentah ke server. Rancangan arsitektur simulasi *Client*–*Server* beserta batas privasi institusinya diperlihatkan pada Gambar 3.2."
    )
    mermaid_3_2 = """
flowchart TB
    S["SERVER KOORDINATOR (FederatedServer & FederatedStatsServer)<br/>1. Agregasi (n_k, sum_k, sum_sq_k) -> mean & std global<br/>2. Distribusi bobot global w^(t) (MLP 36-32-16-1, 1.729 param)<br/>3. Agregasi FedAvg: w^(t+1) = Sum (n_k / N) * w_k^(t+1)"]
    subgraph PRIV["BATAS PRIVASI INSTITUSI — DATA MENTAH TETAP LOKAL"]
        C1["Client 1: Cleveland<br/>n_train=212, pos=45,87%"]
        C2["Client 2: Hungarian<br/>n_train=205, pos=36,05%"]
        C3["Client 3: Switzerland<br/>n_train=86, pos=93,50%"]
        C4["Client 4: VA Long Beach<br/>n_train=139, pos=74,50%"]
    end
    S -. "Downlink: w^(t) & scaler global" .-> C1
    S -. "Downlink" .-> C2
    S -. "Downlink" .-> C3
    S -. "Downlink" .-> C4
    C1 -- "Uplink: w_1, n_1, statistik ringkas" --> S
    C2 -- "Uplink: w_2, n_2" --> S
    C3 -- "Uplink: w_3, n_3" --> S
    C4 -- "Uplink: w_4, n_4" --> S
"""
    w.figure(
        image_path=FIGURES_DIR / "fig3_2_arsitektur_client_server.png",
        caption="Gambar 3.2 Arsitektur Simulasi Federated Learning (Client–Server) pada Empat Institusi Medis",
        what_is_shown="Diagram arsitektur Client-Server hitam-putih menunjukkan FederatedServer di atas, garis batas privasi di tengah, 4 kotak FederatedClient di bawah dengan jumlah n_train serta pos_weight lokal, dan panah downlink/uplink bobot.",
        rel_path_str="reports/figures/fig3_2_arsitektur_client_server.png",
        max_width_cm=13.8,
        max_height_cm=9.8,
        mermaid_code=mermaid_3_2,
    )
    w.p(
        "Berdasarkan Gambar 3.2, protokol pertukaran informasi terdiri atas dua fase. Pertama, pada tahap standardisasi numerik pra-pelatihan, masing-masing `FederatedStatsClient` hanya menghitung tiga ringkasan agregat dari data latih lokal yang valid (non-`NaN`), yakni cacah sampel *n_k*, jumlah nilai *S_k*, dan jumlah kuadrat *Q_k*. Server kemudian membentuk rata-rata global *mu_global = (Sum S_k) / (Sum n_k)* dan simpangan baku global *sigma_global = sqrt((Sum Q_k)/(Sum n_k) - mu_global^2)* yang secara aljabar identik dengan standardisasi terpusat tanpa memindahkan data mentah. Kedua, pada setiap ronde pelatihan, keempat `FederatedClient` berpartisipasi penuh (*full participation*) menjalankan `local_train()` dengan `pos_weight` lokal masing-masing, lalu mengirim pasangan `(state_dict, n_k)` ke `FederatedServer.aggregate()`. Biaya komunikasi total dihitung menggunakan Persamaan (3.1)."
    )
    w.eq("Biaya Komunikasi (byte) = R_exec * 2 * P * 4 byte * K", "3.1")
    w.p(
        "Pada Persamaan (3.1), *R_exec* adalah jumlah ronde yang dieksekusi, faktor 2 merepresentasikan arah unduh (*downlink*) dan unggah (*uplink*), *P* = 1.729 adalah jumlah parameter *trainable* pada MLP (`36*32 + 32 + 32*16 + 16 + 16*1 + 1`), 4 byte adalah presisi *float32*, dan *K* = 4 adalah jumlah institusi peserta, sehingga biaya per ronde konstan sebesar **55.328 byte (54,03 KB/ronde)**."
    )

    w.h2("3.3 Lingkungan dan Konfigurasi Eksperimen")
    w.p(
        "Seluruh eksperimen dijalankan secara lokal di perangkat CPU tanpa GPU dan diverifikasi menggunakan skrip `python -m src.check_env`. Uji determinisme dengan `SEED = 42` mengonfirmasi konsistensi generator bilangan acak pada Python (`0,639427`), NumPy (`0,374540`), dan PyTorch (`0,882269`). Rincian spesifikasi perangkat keras serta versi pustaka Python yang digunakan tercatat pada Tabel 3.2."
    )
    w.table(
        caption="Tabel 3.2 Spesifikasi Lingkungan Komputasi dan Versi Pustaka Python Terverifikasi",
        headers=["Komponen", "Spesifikasi / Versi Terverifikasi", "Peran dalam Proyek"],
        rows=[
            ["Sistem Operasi & CPU", "Windows 11 (AMD64, 12 logical core, CPU Only)", "Eksekusi seluruh pipeline tanpa GPU"],
            ["Bahasa Pemrograman", "Python 3.14.6 (syarat proyek >= 3.10)", "Runtime utama seluruh modul src/ & app/"],
            ["PyTorch", "2.15.0+cpu (`CUDA Available: False`)", "Pelatihan MLP, FedAvg, FedProx, inferensi"],
            ["NumPy & Pandas", "NumPy 2.5.4; Pandas 3.0.6", "Manipulasi array, tabel CSV, statistik"],
            ["SciPy & scikit-learn", "SciPy 1.18.1; scikit-learn 1.9.1", "Uji KS, Chi-Square, stratified split, metrik"],
            ["Matplotlib & Seaborn", "Matplotlib 3.11.2; Seaborn 0.13.2", "Pembuatan 12 grafik 200 dpi & 2 diagram"],
            ["Streamlit & Joblib", "Streamlit 1.68.0; Joblib 1.4.2", "Aplikasi web interaktif & serialisasi pipeline"],
            ["Pytest", "Pytest 8.3.2", "Uji otomatis (smoke test) inferensi & simulasi"],
        ],
        col_widths_cm=[3.4, 5.2, 5.2],
        font_size=9.0,
        footnote="Sumber: Output nyata eksekusi `python -m src.check_env` pada perangkat lokal.",
    )
    w.p(
        "Tabel 3.2 menunjukkan bahwa seluruh pustaka telah terverifikasi kompatibel dengan eksekusi CPU sehingga eksperimen dapat direplikasi penuh oleh tim atau penguji tanpa ketergantungan akselerator GPU. Selanjutnya, konfigurasi arsitektur MLP, protokol pengulangan *seed*, serta ruang pencarian *hyperparameter* pada tahap *tuning* dirangkum pada Tabel 3.3."
    )
    w.table(
        caption="Tabel 3.3 Konfigurasi Arsitektur Model, Seed Eksperimen, dan Grid Hyperparameter",
        headers=["Parameter", "Nilai / Ruang Pencarian", "Keterangan Teknis"],
        rows=[
            ["Arsitektur Model", "MLP: 36 -> 32 -> 16 -> 1", "2 hidden layer, ReLU, Dropout 0,2 (1.729 param)"],
            ["Fungsi Loss", "BCEWithLogitsLoss(pos_weight)", "pos_weight = n_neg / n_pos dari TRAIN lokal"],
            ["Optimizer & Regularisasi", "Adam, weight_decay = 1e-4", "Tetap di seluruh skenario (A, B, C)"],
            ["Seed Eksperimen", "[42, 123, 456, 789, 2024] (5 seed)", "Seed 42 untuk tuning; 5 seed untuk evaluasi"],
            ["Rasio Split per Client", "Stratified 70% / 15% / 15%", "Train / Validation / Test saling lepas"],
            ["Grid Tuning FedAvg (Val)", "E={1, 3, 5}; lr={1e-3, 5e-3}; bs={16, 32}", "12 konfigurasi, maks 40 ronde, patience=8"],
            ["Grid Tuning Centralized", "lr={1e-3, 5e-3}; bs={16, 32}", "4 konfigurasi, maks 120 epoch, patience=12"],
            ["Parameter FedProx (mu)", "mu in {0,0; 0,01; 0,1}", "mu=0 identik FedAvg; diuji 5 seed"],
            ["Kriteria Early Stopping", "Global Validation Loss (min_delta=1e-4)", "Data TEST tidak disentuh saat tuning/training"],
        ],
        col_widths_cm=[3.5, 4.7, 5.6],
        font_size=9.0,
        footnote="Sumber: Konfigurasi `src/config.py`, `src/train_all.py`, dan `models/best_hyperparams.json`.",
    )
    w.p(
        "Sebagaimana tercantum pada Tabel 3.3, seluruh pemilihan konfigurasi *hyperparameter* dan penghentian dini (*early stopping*) dikunci secara eksklusif menggunakan *Global Validation Loss* pada `SEED = 42`, kemudian konfigurasi optimal tersebut dijalankan ulang pada lima *seed* independen guna menghasilkan rata-rata dan simpangan baku yang adil."
    )

    w.h2("3.4 Skenario Eksperimen A, B, dan C")
    w.p(
        "Untuk menjawab rumusan masalah secara objektif, penelitian ini membandingkan tiga skenario pelatihan utama dengan arsitektur MLP, *seed*, dan partisi uji yang identik:"
    )
    w.numbered("1.", "**Skenario A (*Local-only*):** Setiap institusi melatih model MLP dan *preprocessor* lokalnya sendiri hanya dari partisi *train* miliknya (`cleveland`: 212 baris, `hungarian`: 205 baris, `switzerland`: 86 baris, `va_long_beach`: 139 baris). Privasi data terjaga 100% tanpa biaya komunikasi, namun tidak ada transfer pengetahuan lintas rumah sakit. Pada evaluasi *Global Test*, tiap sampel uji diprediksi menggunakan model milik rumah sakit asalnya.")
    w.numbered("2.", "**Skenario B (*Centralized* — Batas Atas Teoretis):** Seluruh data *train* dari keempat institusi (642 baris per *seed*) digabungkan ke satu server pusat untuk melatih satu model MLP tunggal dengan *preprocessor* terpusat. **Skenario ini secara tegas melanggar premis privasi medis** karena memindahkan data mentah pasien lintas institusi, sehingga hanya digunakan sebagai batas atas teoretis (*upper bound*) untuk mengukur seberapa dekat kinerja *Federated Learning* terhadap kondisi ideal tanpa hambatan privasi.")
    w.numbered("3.", "**Skenario C (*Federated Learning* — *FedAvg* dan *FedProx*):** Keempat rumah sakit melatih satu model global bersama menggunakan prapemrosesan *federated* `(n, sum, sum_sq)` dan agregasi bobot berbobot jumlah sampel *n_k* tanpa pernah memindahkan data mentah pasien. Skenario ini mencakup **C1 (*FedAvg*, μ = 0,0)** sebagai algoritma inti serta dua varian regularisasi proksimal **C2 (*FedProx*, μ = 0,01)** dan **C3 (*FedProx*, μ = 0,1)** untuk menguji efektivitas pengendalian *client drift* pada data *Non-IID*.")
    w.md_blank()
    w.p(
        "Selain perbandingan tiga skenario utama, protokol evaluasi juga dilengkapi empat *ablation study* pada model *federated* (pengaruh *local epochs* `E ∈ {1, 3, 5}`, jumlah ronde tetap `R ∈ {5, 10, 20, 30, 40}` tanpa *early stopping*, parameter proksimal `μ ∈ {0; 0,01; 0,1}`, serta penambahan dua fitur turunan fisiologis `hr_pct_max` dan `rpp`) dan *grouped permutation importance* untuk interpretabilitas klinis model global."
    )


# ==============================================================================
# BAB V PENUTUP
# ==============================================================================
def build_bab5(w: DualReportWriter) -> None:
    w.switch_md("05_bab5_penutup")
    w.h1("BAB V PENUTUP", page_break=True)
    w.p(
        "Bab ini merangkum temuan kunci dari seluruh sepuluh tahap *Data Science* (Tahap 1 hingga Tahap 10) untuk menjawab setiap rumusan masalah secara lugas, menguraikan keterbatasan penelitian secara jujur, serta menyampaikan rekomendasi pengembangan lanjutan yang melengkapi keempat produk akhir wajib."
    )

    w.h2("5.1 Kesimpulan")
    w.p(
        "Berdasarkan seluruh rangkaian eksperimen dan analisis pada Bab IV, keempat rumusan masalah yang ditetapkan pada Sub-bab 1.2 dapat dijawab satu per satu sebagai berikut:"
    )
    w.numbered(
        "1.",
        "**Pembuktian Kuantitatif Sifat *Non-IID* (Menjawab Rumusan Masalah 1):** Keempat institusi medis dalam dataset *Heart Disease* UCI terbukti sangat *Non-IID* pada seluruh dimensi statistik. *Label skew* mencapai Chi-Square = 157,38 (*p* = 6,73×10⁻³⁴; Cramér's *V* = 0,4136) dengan rentang proporsi positif ekstrem dari 36,05% di Hungarian hingga 93,50% di Switzerland (TVD maksimum 0,5744; JSD 0,2909). Pada fitur numerik, 21 dari 30 pasangan uji KS dua sampel signifikan (*p*_Bonf < 0,05), sementara seluruh 9 fitur kategorikal/biner signifikan pada uji Chi-Square (*p* < 10⁻¹⁰). Selain itu, terdapat *missingness skew* ekstrem, di mana Cleveland memiliki 98,02% baris lengkap sedangkan tiga rumah sakit lainnya memiliki 99,50%–100% baris dengan minimal satu atribut hilang (termasuk 100% nilai `chol = 0` di Switzerland yang terbukti sebagai *missing* terselubung melalui uji sensitivitas `chol > 0`).",
    )
    w.numbered(
        "2.",
        "**Desain Pipeline Terdesentralisasi Bebas *Data Leakage* (Menjawab Rumusan Masalah 2):** Alur pembersihan per *client* berhasil menurunkan 920 baris mentah menjadi 918 baris bersih (menghapus 2 duplikat identik dan mengonversi nilai mustahil `chol = 0`, `trestbps = 0`, serta `ca = 9` menjadi `NaN`) tanpa imputasi dini. Pipa prapemrosesan `FederatedStatsClient` dan `FederatedStatsServer` menghasilkan 36 fitur terstandardisasi secara seragam lintas institusi hanya lewat pertukaran statistik ringkas `(n, sum, sum_sq)` dari partisi *train*. Uji *assertion* otomatis pada 5/5 *seed* membuktikan indeks *train/val/test* saling lepas dan statistik *scaler federated* identik hingga presisi numerik `10⁻¹⁰` dengan standardisasi *train-only* tanpa pernah menyentuh data *validation* maupun *test*.",
    )
    w.numbered(
        "3.",
        "**Perbandingan Kinerja Skenario A, B, C, *Ablation*, dan Biaya Komunikasi (Menjawab Rumusan Masalah 3):** Pada evaluasi *Global Test Micro* (5 *seed*), skenario *Centralized* (batas atas yang melanggar privasi) mencapai *Accuracy* 0,8374 ± 0,0166, *F1-Score* 0,8562 ± 0,0122, dan *ROC-AUC* 0,9147 ± 0,0157. Skenario *FedAvg* memperoleh *Accuracy* 0,8101 ± 0,0242, *F1-Score* 0,8328 ± 0,0218, dan *ROC-AUC* 0,8911 ± 0,0176—sedikit tertinggal dari *Local-only* pada akurasi gabungan (0,8187 ± 0,0303) akibat *client drift* dari perbedaan ekstrem `pos_weight` lokal (0,0750 di Switzerland hingga 1,7703 di Hungarian). Namun, penambahan suku proksimal *FedProx* (μ = 0,1) berhasil mengungguli *Local-only* pada *ROC-AUC* (0,8980 ± 0,0138 vs 0,8941 ± 0,0199) sekaligus mencatat *Specificity* tertinggi di seluruh skenario (0,8097 ± 0,0608), mendekati batas atas *Centralized* dalam jarak 1,67 poin persentase *ROC-AUC* tanpa memindahkan data mentah dan dengan biaya komunikasi sangat kecil (rata-rata 853,69–950,95 KB total). Pada level *per-client*, V.A. Medical Center Long Beach memperoleh manfaat terbesar (+6,00 poin persentase *Accuracy*, +5,91 poin persentase *F1-Score*, dan penurunan simpangan baku akurasi 4× lipat), diikuti Hungarian yang dengan *FedProx* μ = 0,01 bahkan melampaui *Centralized* (*Accuracy* 0,8500 vs 0,8182; *ROC-AUC* 0,9246 vs 0,9116). Studi *ablation* mengonfirmasi bahwa `E = 5` atau ronde berlebih (`R = 30–40`) menurunkan performa akibat *drift*/*overfitting*, dan 13 fitur standar lebih unggul dibandingkan penambahan fitur turunan `hr_pct_max` dan `rpp`.",
    )
    w.numbered(
        "4.",
        "**Implementasi Deployment Aplikasi Web dan Etika (Menjawab Rumusan Masalah 4):** Seluruh model terlatih, simulasi interaktif CPU *FedAvg*/*FedProx*, serta laporan grafik dan tabel telah diintegrasikan ke dalam aplikasi Streamlit (`app/app.py`) dengan 5 menu navigasi bilah atas bertema kertas EKG yang dapat dijalankan lewat satu perintah (`streamlit run app/app.py`). Seluruh 6 kasus uji otomatis pada `tests/test_inference.py` lulus 100%, serta *disclaimer* etika medis dan ucapan terima kasih kepada keempat peneliti utama UCI dicantumkan secara eksplisit pada menu Tentang dan *footer* aplikasi.",
    )
    w.md_blank()

    w.h2("5.2 Keterbatasan")
    w.p(
        "Sejalan dengan prinsip pelaporan ilmiah yang jujur, penelitian ini memiliki enam keterbatasan utama yang perlu menjadi perhatian dalam menafsirkan hasil:"
    )
    w.numbered("1.", "**Ukuran Sampel Kecil dan Ketimpangan Ekstrem Switzerland:** Total data bersih hanya 918 pasien lintas empat rumah sakit. Khusus University Hospital Zurich (Switzerland), jumlah sampel kelas negatif hanya 8 pasien sehingga partisi *validation* dan *test* masing-masing hanya memuat **1 sampel kelas 0** per *seed*. Akibatnya, metrik *Specificity* dan *ROC-AUC* *per-client* pada Switzerland bervariansi sangat tinggi (`± 0,27` hingga `± 0,55`) dan tidak dapat ditafsirkan berdiri sendiri.")
    w.numbered("2.", "**Data Historis Era 1980-an dan Bias Kohort Rujukan:** Seluruh data dikumpulkan lebih dari tiga dekade lalu dari pasien yang dirujuk menjalani angiografi koroner, bukan sampel acak populasi umum modern. Prevalensi penyakit, protokol pemeriksaan, dan karakteristik demografis masa kini dapat berbeda jauh sehingga model tidak boleh dipakai sebagai alat diagnosis klinis.")
    w.numbered("3.", "**Simulasi Satu Proses CPU Tanpa Jaringan Fisik:** Pelatihan *Federated Learning* disimulasikan secara sekuensial dalam satu proses Python CPU dengan partisipasi penuh 4/4 *client* tiap ronde, sehingga belum memodelkan latensi jaringan nyata, *stragglers*, kegagalan koneksi (*client dropout*), maupun keterbatasan perangkat keras heterogen.")
    w.numbered("4.", "**Belum Diterapkannya Mekanisme Privasi Kriptografis Lanjutan:** Meskipun data mentah tidak pernah dikirim ke server, pertukaran gradien atau bobot model polos (*plaintext*) secara teoretis masih rentan terhadap serangan rekonstruksi data (*gradient inversion*) tanpa tambahan *Differential Privacy* (DP) atau *Secure Aggregation* (SecAgg).")
    w.numbered("5.", "**Tingkat Kekosongan Ekstrem pada Fitur Diagnostik Lanjutan:** Atribut `ca` (96%–99% hilang di tiga rumah sakit), `thal` (42%–90%), dan `chol` (100% hilang di Switzerland) memaksa model bergantung pada indikator *missing* dan imputasi statistik, yang dapat menyamarkan sinyal klinis asli di institusi selain Cleveland.")
    w.numbered("6.", "**Ruang Arsitektur Model Terbatas pada MLP Tabular Ringan:** Eksperimen difokuskan pada MLP 2 lapisan tersembunyi untuk menyamakan pembandingan lintas skenario; model *federated* berbasis *gradient-boosted trees* atau kalibrasi probabilitas khusus per institusi belum dieksplorasi.")
    w.md_blank()

    w.h2("5.3 Saran")
    w.p(
        "Berdasarkan temuan analisis kritis dan keterbatasan yang teridentifikasi, saran pengembangan untuk penelitian maupun implementasi lanjutan meliputi:"
    )
    w.numbered("1.", "**Eksplorasi *Personalized Federated Learning* (PFL):** Mengingat adanya ketimpangan distribusi kelas ekstrem seperti Switzerland dan Cleveland, penelitian selanjutnya disarankan membandingkan metode personalisasi seperti *FedBN*, *Ditto*, atau *local fine-tuning* pasca-agregasi guna meminimalkan *negative transfer* pada rumah sakit berdata lengkap sambil tetap membantu rumah sakit berdata minim.")
    w.numbered("2.", "**Penambahan *Differential Privacy* dan *Secure Aggregation*:** Sebelum diadopsi pada infrastruktur rumah sakit sungguhan, protokol pertukaran bobot perlu dilengkapi *Differential Privacy* (misal DP-SGD) dan *Secure Aggregation* beserta analisis *trade-off* antara anggaran privasi (ε) dan penurunan *ROC-AUC*.")
    w.numbered("3.", "**Validasi Eksternal pada Data Klinis Modern dan Kalibrasi Ambang Lokal:** Pengujian lanjutan sebaiknya menggunakan dataset klinis multi-sentra yang lebih besar dan mutakhir, disertai kalibrasi probabilitas (*Platt scaling* atau *temperature scaling*) dan penyesuaian ambang keputusan berbasis kebutuhan klinis lokal masing-masing institusi.")
    w.numbered("4.", "**Penerapan Kerangka Terdistribusi Nyata:** Memigrasikan arsitektur `FederatedClient` dan `FederatedServer` ke kerangka komunikasi terdistribusi seperti Flower (*flwr*) atau gRPC di atas kontainer terpisah untuk mengevaluasi latensi jaringan, ketahanan *dropout*, dan sinkronisasi asinkron secara realistis.")
    w.md_blank()


# ==============================================================================
# DAFTAR PUSTAKA (FORMAT IEEE — TERVERIFIKASI)
# ==============================================================================
def build_daftar_pustaka(w: DualReportWriter) -> None:
    w.switch_md("06_daftar_pustaka")
    w.h1("DAFTAR PUSTAKA", page_break=True)

    refs = [
        ("[1]", 'H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. Agüera y Arcas, "Communication-Efficient Learning of Deep Networks from Decentralized Data," in *Proc. Int. Conf. Artificial Intelligence and Statistics (AISTATS)*, 2017.'),
        ("[2]", 'T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, and V. Smith, "Federated Optimization in Heterogeneous Networks," in *Proc. Machine Learning and Systems (MLSys)*, 2020.'),
        ("[3]", 'R. Detrano *et al.*, "International application of a new probability algorithm for the diagnosis of coronary artery disease," *American Journal of Cardiology*, vol. 64, pp. 304–310, 1989.'),
        ("[4]", 'A. Janosi, W. Steinbrunn, M. Pfisterer, and R. Detrano, "Heart Disease [Dataset]," UCI Machine Learning Repository, 1989. [Online]. Available: https://archive.ics.uci.edu/dataset/45/heart+disease. doi: 10.24432/C52P4X.'),
        ("[5]", 'I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. Cambridge, MA, USA: MIT Press, 2016.'),
    ]
    for idx_label, body in refs:
        w.numbered(idx_label, body)
    w.md_blank()


# ==============================================================================
# LAMPIRAN (1 SAMPAI 6)
# ==============================================================================
def build_lampiran(w: DualReportWriter) -> None:
    w.switch_md("07_lampiran")
    w.h1("LAMPIRAN", page_break=True)

    # LAMPIRAN 1: KONTRIBUSI ANGGOTA
    w.h2("Lampiran 1: Kontribusi Anggota Kelompok")
    w.p(
        "Pembagian peran dan kontribusi masing-masing anggota kelompok **[NAMA KELOMPOK]** pada penyelesaian sepuluh tahap *Data Science* serta empat produk akhir wajib dicatat pada Tabel L.1."
    )
    w.table(
        caption="Tabel L.1 Matriks Kontribusi Anggota Kelompok [NAMA KELOMPOK]",
        headers=["No", "Nama Lengkap – NIM", "Peran / Tahapan yang Dikerjakan", "Produk Akhir", "Persentase / Paraf"],
        rows=[
            ["1", "[NAMA ANGGOTA 1] – [NIM 1]", "[ISI PERAN / TAHAP]", "[1 / 2 / 3 / 4]", "[ISI %]"],
            ["2", "[NAMA ANGGOTA 2] – [NIM 2]", "[ISI PERAN / TAHAP]", "[1 / 2 / 3 / 4]", "[ISI %]"],
            ["3", "[NAMA ANGGOTA 3] – [NIM 3]", "[ISI PERAN / TAHAP]", "[1 / 2 / 3 / 4]", "[ISI %]"],
            ["4", "[NAMA ANGGOTA 4] – [NIM 4]", "[ISI PERAN / TAHAP]", "[1 / 2 / 3 / 4]", "[ISI %]"],
            ["5", "[NAMA ANGGOTA 5] – [NIM 5]", "[ISI PERAN / TAHAP]", "[1 / 2 / 3 / 4]", "[ISI %]"],
            ["6", "[NAMA ANGGOTA 6] – [NIM 6]", "[ISI PERAN / TAHAP] (hapus jika tidak terpakai)", "[1 / 2 / 3 / 4]", "[ISI %]"],
        ],
        col_widths_cm=[0.9, 4.4, 4.1, 2.2, 2.2],
        center_align_cols=[0, 3, 4],
        font_size=9.2,
    )

    # LAMPIRAN 2: TAUTAN REPOSITORY DAN STRUKTUR FOLDER FINAL
    w.h2("Lampiran 2: Tautan Repository dan Struktur Folder Final")
    w.p("Tautan repositori proyek (GitHub / Google Drive / Arsip Pengumpulan): **[ISI TAUTAN REPOSITORY]**")
    w.p("Struktur direktori final proyek `fl-heart-disease/` yang mencakup seluruh empat produk akhir wajib adalah sebagai berikut:")
    folder_tree = """fl-heart-disease/
├── dataset/
│   ├── raw/                        # Berkas asli UCI (READ-ONLY) + MANIFEST.md
│   │   ├── processed.cleveland.data
│   │   ├── reprocessed.hungarian.data
│   │   ├── processed.switzerland.data
│   │   ├── processed.va.data
│   │   └── MANIFEST.md
│   ├── clean/                      # Hasil data cleaning per client (918 baris total)
│   │   ├── cleveland.csv           # 303 baris
│   │   ├── hungarian.csv           # 293 baris
│   │   ├── switzerland.csv         # 123 baris
│   │   └── va_long_beach.csv       # 199 baris
│   └── docs/
│       ├── kamus_data.md           # Kamus data 14 atribut + target biner
│       └── cleaning_log.csv        # Log 22 baris aturan pembersihan per client
├── src/                            # Source code modular (SEED=42, 5 seed evaluasi)
│   ├── config.py, utils.py, check_env.py
│   ├── data_collect.py, data_understanding.py, eda.py
│   ├── data_cleaning.py, preprocessing.py, feature_selection.py
│   ├── data_splitting.py, models.py, federated.py
│   ├── train_all.py, evaluate.py, inference.py
│   └── build_report_diagrams.py, report_docx_utils.py, build_report_sections.py, build_report.py
├── models/                         # 40 checkpoint per seed, alias seed 42, preprocessor .joblib
├── reports/
│   ├── figures/                    # fig3_1, fig3_2 (diagram B&W) + fig01–fig12 (PNG 200 dpi)
│   └── tables/                     # 29 berkas tabel hasil eksperimen (CSV)
├── app/
│   ├── app.py                      # Aplikasi web Streamlit (5 menu bilah atas)
│   └── ui_components.py            # Visualisasi Canvas EKG, SVG Cara Kerja, tabel HTML
├── .streamlit/config.toml          # Konfigurasi tema terang Kertas EKG
├── laporan/                        # LAPORAN_PROJECT_FL_HEART_DISEASE.docx + bab Markdown
├── tests/test_inference.py         # 6 kasus uji otomatis pytest (6/6 lulus)
├── notebooks/                      # Direktori eksplorasi opsional
├── requirements.txt                # Daftar dependensi Python 3.10+ CPU
└── README.md                       # Panduan instalasi, reproduksi, dan penggunaan"""
    w.code("Kode L.1 Struktur Direktori Final Proyek fl-heart-disease", folder_tree, lang="text")

    # LAMPIRAN 3: KAMUS DATA
    w.h2("Lampiran 3: Kamus Data")
    w.p(
        "Kamus data lengkap untuk keempat belas atribut standar UCI *Heart Disease* beserta kolom `target` biner turunan yang bersumber langsung dari `dataset/docs/kamus_data.md` disajikan pada Tabel L.2."
    )
    kamus_rows = [
        ["1", "age", "Usia pasien saat pemeriksaan", "Numerik", "28–77", "Tahun"],
        ["2", "sex", "Jenis kelamin biologis pasien", "Biner", "0=perempuan; 1=laki-laki", "Kode"],
        ["3", "cp", "Tipe nyeri dada (chest pain type)", "Kategorikal", "1=typical; 2=atypical; 3=non-anginal; 4=asymptomatic", "Kode"],
        ["4", "trestbps", "Tekanan darah sistolik istirahat", "Numerik", ">0 (non-nol: 80–200; 1 nilai 0 -> NaN)", "mm Hg"],
        ["5", "chol", "Kadar kolesterol serum", "Numerik", ">0 (non-nol: 85–603; 172 nilai 0 -> NaN)", "mg/dl"],
        ["6", "fbs", "Gula darah puasa > 120 mg/dl", "Biner", "0=tidak (<=120); 1=ya (>120)", "Kode"],
        ["7", "restecg", "Hasil EKG saat istirahat", "Kategorikal", "0=normal; 1=abnormal ST-T; 2=hipertrofi LV", "Kode"],
        ["8", "thalach", "Denyut jantung maksimum saat uji latih", "Numerik", "60–202", "bpm"],
        ["9", "exang", "Angina dipicu latihan fisik", "Biner", "0=tidak; 1=ya", "Kode"],
        ["10", "oldpeak", "Depresi segmen ST akibat latihan", "Numerik", "-2,6 hingga 6,2 (negatif=elevasi ST)", "mm"],
        ["11", "slope", "Kemiringan segmen ST puncak latihan", "Kategorikal", "1=upsloping; 2=flat; 3=downsloping", "Kode"],
        ["12", "ca", "Jumlah pembuluh darah terwarnai fluoroskopi", "Kategorikal", "0, 1, 2, 3 (1 nilai 9,0 -> NaN)", "Pembuluh"],
        ["13", "thal", "Hasil pemindaian talium (thallium test)", "Kategorikal", "3=normal; 6=fixed defect; 7=reversible defect", "Kode"],
        ["14", "num", "Status penyakit angiografi (target asli)", "Ordinal", "0 (<50% penyempitan); 1–4 (>50%)", "Kelas 0–4"],
        ["15", "target", "Label klasifikasi biner turunan Fase 4", "Biner", "0 (num=0); 1 (num in {1,2,3,4})", "Kelas 0/1"],
    ]
    w.table(
        caption="Tabel L.2 Kamus Data 14 Atribut Standar UCI Heart Disease dan Target Biner",
        headers=["No", "Kolom", "Arti Medis Singkat", "Tipe", "Rentang / Nilai Valid", "Satuan"],
        rows=kamus_rows,
        col_widths_cm=[0.8, 1.8, 3.8, 1.9, 4.1, 1.4],
        center_align_cols=[0],
        font_size=8.4,
        footnote="Sumber: dataset/docs/kamus_data.md mengacu pada dokumentasi resmi UCI heart-disease.names.",
    )

    # LAMPIRAN 4: CLEANING LOG (VERBATIM DARI dataset/docs/cleaning_log.csv)
    w.h2("Lampiran 4: Cleaning Log")
    w.p(
        "Seluruh rekaman aturan pembersihan data yang diterapkan secara terpisah pada masing-masing institusi (*client*) dari berkas `dataset/docs/cleaning_log.csv` (22 catatan) disajikan pada Tabel L.3."
    )
    df_log = pd.read_csv(DOCS_DATA_DIR / "cleaning_log.csv")
    log_rows = []
    for _, r in df_log.iterrows():
        log_rows.append([
            str(r["client"]),
            str(r["aturan"]).replace("_", " "),
            str(r["kolom"]),
            f"{int(r['jumlah_terdampak'])} {r['satuan']}",
            str(r["tindakan"]),
        ])
    w.table(
        caption="Tabel L.3 Log Pembersihan Data per Institusi (dataset/docs/cleaning_log.csv)",
        headers=["Client", "Aturan Pembersihan", "Kolom", "Terdampak", "Ringkasan Tindakan"],
        rows=log_rows,
        col_widths_cm=[1.9, 3.1, 2.2, 1.7, 4.9],
        font_size=7.9,
        footnote="Sumber: dataset/docs/cleaning_log.csv hasil eksekusi python -m src.data_cleaning.",
    )

    # LAMPIRAN 5: CUPLIKAN KODE PENTING (Client, Server, aggregate)
    w.h2("Lampiran 5: Cuplikan Kode Penting (Client, Server, dan Agregasi FedAvg)")
    w.p(
        "Cuplikan kode berikut diambil langsung dari berkas `src/federated.py` untuk memperlihatkan isolasi data pada sisi *Client* (`FederatedClient.local_train` beserta suku proksimal *FedProx*) dan mekanisme agregasi berbobot jumlah sampel *n_k* pada sisi *Server* (`FederatedServer.aggregate`)."
    )
    fed_lines = (SRC_DIR / "federated.py").read_text(encoding="utf-8").splitlines()
    client_snippet = "\n".join(fed_lines[25:121])
    server_snippet = "\n".join(fed_lines[128:188])
    w.code("Kode L.2 Implementasi Kelas FederatedClient dan Pelatihan Lokal FedAvg/FedProx (src/federated.py)", client_snippet, lang="python")
    w.code("Kode L.3 Implementasi Kelas FederatedServer, Metode aggregate() FedAvg, dan Biaya Komunikasi (src/federated.py)", server_snippet, lang="python")

    # LAMPIRAN 6: DISCLAIMER PENGGUNAAN
    w.h2("Lampiran 6: Disclaimer Penggunaan dan Ucapan Terima Kasih Peneliti")
    w.p(
        "**PERINGATAN ETIKA DAN MEDIS:** Seluruh model klasifikasi, hasil evaluasi, simulasi *Federated Learning*, serta aplikasi web Streamlit (`app/app.py`) dalam proyek ini dibangun menggunakan data klinis historis era 1980-an dari UCI Machine Learning Repository semata-mata untuk tujuan pembelajaran, praktik akademik, dan penelitian ilmu komputer pada Mata Kuliah Pembelajaran Mesin (INF11123). Keluaran probabilitas maupun klasifikasi risiko dari sistem ini **BUKAN merupakan alat diagnosis medis**, tidak menggantikan pemeriksaan dokter atau tenaga kesehatan profesional, dan tidak boleh dijadikan dasar keputusan klinis pada pasien nyata."
    )
    w.p(
        "**SITASI DAN LISENSI DATASET:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. Lisensi: Creative Commons Attribution 4.0 International (CC BY 4.0)."
    )
    w.p("**UCAPAN TERIMA KASIH KEPADA PENELITI UTAMA PENGUMPUL DATA:**")
    w.bullet("Andras Janosi, M.D. (*Hungarian Institute of Cardiology, Budapest*)")
    w.bullet("William Steinbrunn, M.D. (*University Hospital, Zurich*)")
    w.bullet("Matthias Pfisterer, M.D. (*University Hospital, Basel*)")
    w.bullet("Robert Detrano, M.D., Ph.D. (*V.A. Medical Center, Long Beach* dan *Cleveland Clinic Foundation*)")
    w.md_blank()
