"""Generate the TIF701 housing-price project report as an A4 PDF."""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
PDF_PATH = ROOT / "Laporan_Project_TIF701_Prediksi_Harga_Rumah.pdf"
FONT_DIR = Path(r"C:\Windows\Fonts")

MODEL_LABELS = {
    "ann_scaled_128_64": "ANN 128-64 + normalisasi",
    "ann_scaled_64": "ANN 64 + normalisasi",
    "ann_raw_64": "ANN 64 tanpa normalisasi",
    "baseline_mean": "Baseline rata-rata",
}


def register_fonts() -> None:
    pdfmetrics.registerFont(TTFont("TNR", str(FONT_DIR / "times.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-Bold", str(FONT_DIR / "timesbd.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-Italic", str(FONT_DIR / "timesi.ttf")))


def make_styles() -> dict[str, ParagraphStyle]:
    return {
        "body": ParagraphStyle(
            "Body",
            fontName="TNR",
            fontSize=12,
            leading=13.8,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
            splitLongWords=1,
        ),
        "small": ParagraphStyle(
            "Small",
            fontName="TNR",
            fontSize=9,
            leading=11,
            alignment=TA_LEFT,
            spaceAfter=3,
            splitLongWords=1,
        ),
        "table": ParagraphStyle(
            "Table",
            fontName="TNR",
            fontSize=8.5,
            leading=10,
            alignment=TA_LEFT,
            splitLongWords=1,
        ),
        "title": ParagraphStyle(
            "Title",
            fontName="TNR-Bold",
            fontSize=18,
            leading=22,
            alignment=TA_CENTER,
            spaceAfter=12,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            fontName="TNR-Bold",
            fontSize=14,
            leading=18,
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "Heading1",
            fontName="TNR-Bold",
            fontSize=14,
            leading=17,
            alignment=TA_LEFT,
            spaceBefore=1,
            spaceAfter=9,
        ),
        "h2": ParagraphStyle(
            "Heading2",
            fontName="TNR-Bold",
            fontSize=12,
            leading=14,
            alignment=TA_LEFT,
            spaceBefore=5,
            spaceAfter=4,
        ),
        "center": ParagraphStyle(
            "Center",
            fontName="TNR",
            fontSize=12,
            leading=15,
            alignment=TA_CENTER,
            spaceAfter=5,
        ),
        "reference": ParagraphStyle(
            "Reference",
            fontName="TNR",
            fontSize=9.5,
            leading=12,
            alignment=TA_LEFT,
            leftIndent=16,
            firstLineIndent=-16,
            spaceAfter=6,
            splitLongWords=1,
        ),
    }


def paragraph(text: str, styles: dict[str, ParagraphStyle], style: str = "body") -> Paragraph:
    return Paragraph(text, styles[style])


def make_table(
    rows: list[list[str]],
    widths: list[float],
    styles: dict[str, ParagraphStyle],
    font_size: float = 8.5,
) -> Table:
    cells = [
        [Paragraph(str(value), styles["table"]) for value in row] for row in rows
    ]
    table = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("FONTNAME", (0, 0), (-1, 0), "TNR-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#777777")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def draw_diagrams() -> tuple[Path, Path]:
    flow_path = OUTPUTS / "diagram_alur_sistem.png"
    architecture_path = OUTPUTS / "diagram_arsitektur_ann.png"
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 10)
    axis.axis("off")
    flow = [
        ("Dataset California Housing\n20.640 sampel, 8 fitur", 8.8),
        ("Pemeriksaan data dan\npemisahan 70% / 15% / 15%", 7.1),
        ("StandardScaler fit pada\ntraining saja", 5.4),
        ("Training ANN dan baseline;\nseleksi dengan validation", 3.7),
        ("Training ulang pada train + validation;\npengujian satu kali pada test", 2.0),
        ("Metrik MAE, RMSE, R²;\nvisualisasi dan inferensi", 0.3),
    ]
    for label, y in flow:
        box = FancyBboxPatch(
            (2.1, y),
            5.8,
            1.05,
            boxstyle="round,pad=0.15",
            facecolor="#EAF2F8",
            edgecolor="#4472C4",
            linewidth=1.4,
        )
        axis.add_patch(box)
        axis.text(5, y + 0.52, label, ha="center", va="center", fontsize=10)
    for index in range(len(flow) - 1):
        y_start = flow[index][1] - 0.05
        y_end = flow[index + 1][1] + 1.1
        axis.add_patch(
            FancyArrowPatch(
                (5, y_start),
                (5, y_end),
                arrowstyle="-|>",
                mutation_scale=13,
                color="#555555",
            )
        )
    fig.tight_layout()
    fig.savefig(flow_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 3.7))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 5)
    axis.axis("off")
    nodes = [
        (0.25, 2.0, 2.0, 1.25, "Input\n8 fitur"),
        (3.0, 2.0, 2.15, 1.25, "Dense\n128 neuron\nReLU"),
        (5.9, 2.0, 2.15, 1.25, "Dense\n64 neuron\nReLU"),
        (8.85, 2.0, 2.55, 1.25, "Output\n1 nilai\nlinear"),
    ]
    for x, y, width, height, label in nodes:
        box = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.12",
            facecolor="#EAF2F8",
            edgecolor="#4472C4",
            linewidth=1.4,
        )
        axis.add_patch(box)
        axis.text(x + width / 2, y + height / 2, label, ha="center", va="center")
    for left, right in zip(nodes, nodes[1:]):
        axis.add_patch(
            FancyArrowPatch(
                (left[0] + left[2] + 0.08, 2.62),
                (right[0] - 0.08, 2.62),
                arrowstyle="-|>",
                mutation_scale=14,
                color="#555555",
            )
        )
    axis.text(6, 4.3, "StandardScaler diterapkan pada fitur sebelum jaringan", ha="center")
    axis.text(6, 0.8, "Keluaran: median nilai rumah wilayah (unit target USD 100.000)", ha="center")
    fig.tight_layout()
    fig.savefig(architecture_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return flow_path, architecture_path


def image(path: Path, width: float, height: float) -> Image:
    if not path.is_file():
        raise FileNotFoundError(f"Gambar laporan belum tersedia: {path}")
    return Image(str(path), width=width, height=height)


def currency(value: float) -> str:
    return f"${value:,.2f}"


def on_page(canvas, document) -> None:
    page_number = canvas.getPageNumber()
    if page_number == 1:
        return
    canvas.saveState()
    width, height = A4
    canvas.setFont("TNR", 9)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(2.5 * cm, height - 1.55 * cm, "PROJECT KECERDASAN BUATAN | TIF701")
    canvas.drawRightString(width - 2.5 * cm, 1.45 * cm, f"Halaman {page_number}")
    canvas.restoreState()


def require_outputs() -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    paths = [
        OUTPUTS / "run_metadata.json",
        OUTPUTS / "dataset_summary.json",
        OUTPUTS / "validation_metrics.csv",
        OUTPUTS / "test_metrics.csv",
    ]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Jalankan train.py terlebih dahulu; berkas hasil belum ada: "
            + ", ".join(missing)
        )
    metadata = json.loads(paths[0].read_text(encoding="utf-8"))
    dataset_summary = json.loads(paths[1].read_text(encoding="utf-8"))
    validation = pd.read_csv(paths[2])
    testing = pd.read_csv(paths[3])
    return metadata, dataset_summary, validation, testing


def build_report() -> None:
    register_fonts()
    styles = make_styles()
    metadata, dataset, validation, testing = require_outputs()
    flow_path, architecture_path = draw_diagrams()

    page_width, _ = A4
    content_width = page_width - 5 * cm
    story: list = []

    story.extend(
        [
            Spacer(1, 2.5 * cm),
            paragraph("TUGAS PROJECT KELOMPOK", styles, "title"),
            paragraph("MATA KULIAH KECERDASAN BUATAN", styles, "subtitle"),
            paragraph("PROGRAM STUDI S1 - TEKNIK INFORMATIKA", styles, "center"),
            Spacer(1, 1.7 * cm),
            paragraph(
                "PREDIKSI HARGA RUMAH MENGGUNAKAN<br/>"
                "ARTIFICIAL NEURAL NETWORK",
                styles,
                "title",
            ),
            paragraph("Project Topik 7 | Kode Mata Kuliah TIF701", styles, "center"),
            Spacer(1, 1.2 * cm),
            paragraph(
                "Disusun oleh:<br/><br/>"
                "1. [Nama anggota 1] - [NIM]<br/>"
                "2. [Nama anggota 2] - [NIM]<br/>"
                "3. [Nama anggota 3] - [NIM]<br/>"
                "4. [Nama anggota 4] - [NIM]",
                styles,
                "center",
            ),
            Spacer(1, 1.5 * cm),
            paragraph(
                "Dosen Pengampu: [Nama dosen pengampu]<br/>"
                "Tahun Akademik: [Tahun akademik]",
                styles,
                "center",
            ),
            PageBreak(),
            paragraph("DAFTAR ISI", styles, "title"),
            paragraph(
                "Bab I. Pendahuluan<br/>"
                "Bab II. Landasan Teori dan Studi Literatur<br/>"
                "Bab III. Dataset dan Pra-pemrosesan<br/>"
                "Bab IV. Perancangan Sistem dan Arsitektur Model<br/>"
                "Bab V. Implementasi dan Skenario Eksperimen<br/>"
                "Bab VI. Hasil, Evaluasi, dan Analisis<br/>"
                "Bab VII. Kesimpulan, Keterbatasan, dan Pengembangan<br/>"
                "Daftar Pustaka<br/>Lampiran",
                styles,
                "body",
            ),
            Spacer(1, 1 * cm),
            paragraph(
                "Catatan penyusunan: ganti semua teks dalam tanda kurung siku "
                "dengan identitas, NIM, dan kontribusi nyata anggota. Periksa "
                "kembali setiap uraian dan sesuaikan dengan arahan dosen sebelum "
                "mengumpulkan laporan.",
                styles,
                "body",
            ),
            PageBreak(),
        ]
    )

    story.append(paragraph("BAB I. PENDAHULUAN", styles, "h1"))
    story.append(paragraph("1.1 Latar Belakang", styles, "h2"))
    story.append(
        paragraph(
            "Estimasi nilai properti merupakan permasalahan regresi karena keluaran "
            "yang dicari berbentuk nilai kontinu. Hubungan antara nilai rumah dan "
            "karakteristik wilayah dapat bersifat nonlinier. Artificial Neural "
            "Network (ANN) dapat mempelajari hubungan tersebut melalui pembaruan "
            "bobot berdasarkan kesalahan prediksi. Project ini menerapkan "
            "Multilayer Perceptron (MLP) untuk memprediksi median nilai rumah "
            "berdasarkan delapan fitur numerik wilayah pada California Housing [1,5].",
            styles,
        )
    )
    story.append(
        paragraph(
            "Project ini bersifat eksperimen akademik, bukan sistem penilaian "
            "properti komersial. Dataset menggambarkan median nilai rumah pada "
            "blok sensus di California, bukan harga transaksi individual atau "
            "harga pasar terkini. Batas konteks tersebut penting agar hasil "
            "prediksi tidak ditafsirkan sebagai rekomendasi finansial.",
            styles,
        )
    )
    story.append(paragraph("1.2 Identifikasi dan Rumusan Masalah", styles, "h2"))
    story.append(
        make_table(
            [
                ["Aspek", "Uraian"],
                ["Masalah", "Hubungan fitur numerik wilayah dengan target nilai rumah bersifat kompleks dan tidak harus linear."],
                ["Pertanyaan 1", "Bagaimana ANN memprediksi median nilai rumah dari delapan fitur wilayah?"],
                ["Pertanyaan 2", "Bagaimana normalisasi dan konfigurasi hidden layer memengaruhi kinerja validasi?"],
                ["Pertanyaan 3", "Bagaimana kinerja model terpilih pada data testing yang tidak dipakai memilih model?"],
            ],
            [3.2 * cm, content_width - 3.2 * cm],
            styles,
        )
    )
    story.append(
        paragraph(
            "Tujuan project adalah membangun ANN yang dapat dijalankan, "
            "membandingkan normalisasi dan arsitektur, serta mengevaluasi hasil "
            "secara terpisah pada data training, validation, dan testing.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("BAB I. PENDAHULUAN (LANJUTAN)", styles, "h1"))
    story.append(paragraph("1.3 Tujuan dan Manfaat", styles, "h2"))
    story.append(
        paragraph(
            "Secara khusus, project ini bertujuan: (1) mempersiapkan dataset "
            "California Housing dan memeriksa kualitas dasarnya; (2) membangun "
            "baseline serta beberapa konfigurasi ANN; (3) mengukur dampak "
            "StandardScaler dan variasi jumlah hidden layer; (4) melaporkan "
            "MAE, RMSE, dan R-squared pada data testing; serta (5) menyediakan "
            "demo inferensi yang dapat dijalankan dari terminal.",
            styles,
        )
    )
    story.append(paragraph("1.4 Batasan Ruang Lingkup", styles, "h2"))
    story.append(
        paragraph(
            "Unit observasi adalah blok sensus California. Dataset menyediakan "
            "20.640 observasi, delapan prediktor numerik, dan target median nilai "
            "rumah dalam unit USD 100.000. Tidak ada fitur kategori pada dataset "
            "yang digunakan. Pembagian dilakukan secara acak dengan seed 42, "
            "sehingga hasil ini tidak mengukur generalisasi ke wilayah geografis "
            "yang benar-benar terpisah. Model menggunakan scikit-learn MLPRegressor; "
            "penerimaan framework ini sebagai platform setara perlu dikonfirmasi "
            "kepada dosen pengampu.",
            styles,
        )
    )
    story.append(paragraph("1.5 Manfaat dan Pengguna", styles, "h2"))
    story.append(
        paragraph(
            "Manfaat utama adalah demonstrasi proses regresi ANN dari penyiapan "
            "data hingga evaluasi. Pengguna yang dituju adalah mahasiswa dan "
            "pengajar untuk kebutuhan pembelajaran. Sistem tidak dirancang untuk "
            "penjual, pembeli, pemberi kredit, maupun penilai properti.",
            styles,
        )
    )
    story.append(
        paragraph(
            "Kriteria keberhasilan ditetapkan berdasarkan metodologi yang dapat "
            "diperiksa: pemisahan data yang benar, scaler yang hanya dipelajari "
            "dari training, pemilihan model melalui validation, serta pelaporan "
            "jujur pada test set.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("BAB II. LANDASAN TEORI", styles, "h1"))
    story.append(paragraph("2.1 Regresi dan Artificial Neural Network", styles, "h2"))
    story.append(
        paragraph(
            "Regresi memetakan vektor fitur x ke keluaran kontinu y. ANN feed-forward "
            "tersusun atas neuron yang menghitung kombinasi berbobot, menambahkan "
            "bias, lalu menerapkan fungsi aktivasi. Untuk layer ke-l, bentuk "
            "umumnya a(l) = phi(W(l)a(l-1) + b(l)). Bobot diperbarui dengan "
            "backpropagation untuk mengurangi kesalahan prediksi [2].",
            styles,
        )
    )
    story.append(
        paragraph(
            "MLP project ini memiliki dua hidden layer. Fungsi ReLU pada hidden "
            "layer didefinisikan sebagai max(0,z), sedangkan keluaran regresi "
            "bersifat linear sehingga menghasilkan nilai kontinu. Fungsi loss "
            "yang digunakan adalah squared error/MSE; optimizer Adam mengadaptasi "
            "laju pembaruan berdasarkan momen gradien [3,6].",
            styles,
        )
    )
    story.append(paragraph("2.2 Normalisasi Fitur dan Metrik", styles, "h2"))
    story.append(
        paragraph(
            "StandardScaler mengubah fitur menjadi z = (x - mu_train) / "
            "sigma_train. Statistik dihitung pada training dan diterapkan kembali "
            "pada data validation, testing, dan inferensi. Penerapan ini mencegah "
            "informasi dari data uji masuk ke preprocessing [7]. MSE adalah "
            "rata-rata kuadrat galat, RMSE adalah akar MSE, dan MAE adalah "
            "rata-rata nilai absolut galat. R-squared membandingkan galat model "
            "dengan variasi target terhadap baseline rata-rata [9].",
            styles,
        )
    )
    story.append(
        paragraph(
            "MSE saat pelatihan menggunakan target dalam unit USD 100.000, "
            "sedangkan MAE dan RMSE pada laporan dikonversi ke USD. R-squared "
            "tidak memiliki satuan dan bukan persentase akurasi klasifikasi.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("BAB II. STUDI LITERATUR DAN PEMILIHAN METODE", styles, "h1"))
    story.append(
        paragraph(
            "Pace dan Barry mengembangkan analisis autoregresi spasial pada data "
            "perumahan, menunjukkan relevansi struktur lokasi dalam pemodelan "
            "nilai rumah [1]. Dataset yang dipakai dalam project juga memiliki "
            "koordinat lintang-bujur dan fitur agregat wilayah; karena itu, "
            "ketergantungan spasial merupakan batasan penting untuk pembagian "
            "data acak. Rumelhart, Hinton, dan Williams menjelaskan pembelajaran "
            "representasi melalui backpropagation, mekanisme yang menjadi dasar "
            "pelatihan jaringan berlapis [2].",
            styles,
        )
    )
    story.append(
        paragraph(
            "Kingma dan Ba memperkenalkan Adam sebagai optimizer berbasis estimasi "
            "adaptif momen gradien [3]. Pedregosa et al. mendokumentasikan "
            "scikit-learn sebagai pustaka machine learning Python dengan API "
            "konsisten dan estimator untuk pembelajaran terawasi [4]. Dokumentasi "
            "resmi scikit-learn menjadi acuan implementasi MLPRegressor, "
            "StandardScaler, pemisahan subset, serta metrik evaluasi [5-9].",
            styles,
        )
    )
    story.append(paragraph("2.3 Alasan Pemilihan ANN dan Pembanding", styles, "h2"))
    story.append(
        paragraph(
            "MLP dipilih karena project mensyaratkan ANN dan targetnya kontinu. "
            "Eksperimen menguji ANN satu hidden layer 64 neuron tanpa scaling, "
            "ANN satu hidden layer 64 neuron dengan scaling, dan ANN dua hidden "
            "layer 128 serta 64 neuron dengan scaling. Baseline DummyRegressor "
            "strategy mean dipakai untuk menguji apakah ANN memberi nilai tambah "
            "dibanding prediksi konstan.",
            styles,
        )
    )
    story.append(
        paragraph(
            "Kontribusi eksperimen bukan klaim model baru, melainkan evaluasi "
            "terukur tentang pengaruh penskalaan fitur dan kapasitas MLP pada "
            "dataset tertentu. Model dipilih berdasarkan RMSE validation; test "
            "set hanya dipakai satu kali untuk evaluasi akhir.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("BAB III. DATASET DAN KARAKTERISTIK", styles, "h1"))
    story.append(
        paragraph(
            "California Housing diakses melalui fetch_california_housing dari "
            "scikit-learn. Dokumentasi mencatat 20.640 sampel, delapan fitur "
            "riil, dan target median nilai rumah dalam unit USD 100.000 [5]. "
            "Sumber historis dataset dirujuk kepada penelitian Pace dan Barry [1]. "
            "Dokumentasi scikit-learn menyatakan lisensi dataset CC BY 4.0; "
            "atribusi sumber dipertahankan pada laporan.",
            styles,
        )
    )
    feature_rows = [["Fitur", "Makna ringkas"]]
    feature_descriptions = {
        "MedInc": "Pendapatan median wilayah (kelipatan USD 10.000)",
        "HouseAge": "Umur median rumah",
        "AveRooms": "Rata-rata kamar per rumah tangga",
        "AveBedrms": "Rata-rata kamar tidur per rumah tangga",
        "Population": "Populasi blok sensus",
        "AveOccup": "Rata-rata penghuni per rumah tangga",
        "Latitude": "Koordinat lintang",
        "Longitude": "Koordinat bujur",
    }
    for feature in metadata["features"]:
        feature_rows.append([feature, feature_descriptions[feature]])
    story.append(make_table(feature_rows, [3.1 * cm, content_width - 3.1 * cm], styles))
    story.append(Spacer(1, 8))
    story.append(
        paragraph(
            f"Pemeriksaan lokal menemukan {dataset['samples']:,} baris dan "
            f"{dataset['feature_count']} fitur; nilai hilang pada fitur: "
            f"{dataset['missing_feature_cells']}, nilai target hilang: "
            f"{dataset['missing_target_values']}. Karena tidak ada nilai hilang, "
            "eksperimen tidak melakukan imputasi. Seluruh fitur bertipe numerik; "
            "fitur kategorikal tidak tersedia dalam dataset ini.",
            styles,
        )
    )
    feature_stats = [["Fitur", "Minimum", "Median", "Maksimum"]]
    for feature in metadata["features"]:
        stats = dataset["feature_summary"][feature]
        feature_stats.append(
            [
                feature,
                f"{stats['minimum']:.3f}",
                f"{stats['median']:.3f}",
                f"{stats['maximum']:.3f}",
            ]
        )
    story.append(make_table(feature_stats, [2.4 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm], styles))
    story.append(PageBreak())

    story.append(paragraph("BAB III. PRA-PEMROSESAN DAN PEMBAGIAN DATA", styles, "h1"))
    story.append(paragraph("3.1 Pemeriksaan dan Normalisasi", styles, "h2"))
    story.append(
        paragraph(
            "Target dibaca dalam unit USD 100.000 seperti sumber dataset, lalu "
            "dikonversi menjadi USD hanya saat menghitung MAE/RMSE dan membuat "
            "tabel prediksi. Nilai target teramati berkisar dari sekitar "
            f"{currency(dataset['target_quantiles_usd']['0.0'])} hingga "
            f"{currency(dataset['target_max_usd'])}; median target sekitar "
            f"{currency(dataset['target_quantiles_usd']['0.5'])}. Nilai maksimum "
            "5.00001 menunjukkan pembatasan atas sekitar USD 500.000 [5].",
            styles,
        )
    )
    story.append(
        paragraph(
            "Untuk konfigurasi yang dinormalisasi, StandardScaler berada di "
            "dalam Pipeline sehingga parameter scaler dipelajari hanya dari "
            "subset training pada setiap tahap. Pipeline kemudian menerapkan "
            "transformasi yang sama pada validation dan testing. Konfigurasi "
            "tanpa scaling dipertahankan sebagai pembanding langsung [7].",
            styles,
        )
    )
    story.append(paragraph("3.2 Skema Pembagian", styles, "h2"))
    split = metadata["split"]
    split_rows = [
        ["Subset", "Jumlah", "Proporsi", "Kegunaan"],
        ["Training", f"{split['train']:,}", "70%", "Melatih bobot dan parameter scaler"],
        ["Validation", f"{split['validation']:,}", "15%", "Memilih ANN berdasarkan RMSE"],
        ["Testing", f"{split['test']:,}", "15%", "Evaluasi akhir yang tidak dipakai seleksi"],
    ]
    story.append(make_table(split_rows, [2.4 * cm, 2.2 * cm, 1.8 * cm, content_width - 6.4 * cm], styles))
    story.append(
        paragraph(
            "Pembagian dilakukan dua tahap dengan random_state=42 agar test set "
            "terpisah dari awal dan jumlah akhir mendekati rasio 70/15/15. "
            "Pemisahan acak sesuai skenario generalisasi sampel dari distribusi "
            "serupa, tetapi tidak menguji generalisasi geografis ke wilayah yang "
            "benar-benar baru [8]. Tidak ada proses augmentasi karena data "
            "berbentuk tabular.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("BAB IV. PERANCANGAN SISTEM", styles, "h1"))
    story.append(paragraph("4.1 Alur Sistem", styles, "h2"))
    story.append(image(flow_path, content_width, 250))
    story.append(Spacer(1, 5))
    story.append(
        paragraph(
            "Pipeline dimulai dengan memuat data, memeriksa nilai hilang, lalu "
            "membagi subset. Tiga konfigurasi ANN dan baseline dilatih pada "
            "training. Validation memilih konfigurasi ANN dengan RMSE terkecil. "
            "Konfigurasi terpilih dilatih ulang pada gabungan training dan "
            "validation. Barulah model final dievaluasi pada test set terpisah. "
            "Test set tidak dipakai untuk memilih hyperparameter.",
            styles,
        )
    )
    story.append(
        paragraph(
            "Program inferensi menerima nama kota di California, mencari "
            "koordinat perkiraan melalui Nominatim, meminta enam fitur numerik "
            "lainnya, kemudian memuat checkpoint dan mengeluarkan estimasi. "
            "Geocoding kota hanya menghasilkan titik perkiraan; koordinat tersebut "
            "tidak mewakili semua blok sensus kota.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("BAB IV. ARSITEKTUR ANN", styles, "h1"))
    story.append(image(architecture_path, content_width, 190))
    story.append(Spacer(1, 5))
    architecture_rows = [
        ["Komponen", "Konfigurasi"],
        ["Input", "8 fitur numerik; StandardScaler pada konfigurasi terpilih"],
        ["Hidden layer 1", "128 neuron, ReLU"],
        ["Hidden layer 2", "64 neuron, ReLU"],
        ["Output", "1 neuron, keluaran kontinu/linear"],
        ["Loss dan optimizer", "Squared error/MSE; Adam"],
        ["Regularisasi", "alpha = 0,0001 (L2)"],
        ["Hyperparameter", "learning_rate_init = 0,001; batch_size = auto; maksimum 400 iterasi"],
    ]
    story.append(make_table(architecture_rows, [3.3 * cm, content_width - 3.3 * cm], styles))
    story.append(Spacer(1, 7))
    story.append(
        paragraph(
            f"Model terpilih adalah {metadata['selected_model']} dengan arsitektur "
            f"{metadata['selected_architecture']}. Model akhir berhenti setelah "
            f"{metadata['actual_iterations']} iterasi menurut kriteria konvergensi "
            "estimator, sebelum batas maksimum 400 iterasi. Layer output regresi "
            "tidak membatasi keluaran agar non-negatif; karena itu input di luar "
            "distribusi data dapat menghasilkan prediksi tidak masuk akal.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("BAB V. IMPLEMENTASI DAN SKENARIO EKSPERIMEN", styles, "h1"))
    environment_rows = [
        ["Aspek", "Lingkungan eksperimen"],
        ["Sistem operasi", "Windows 11 Home Single Language"],
        ["Prosesor", "Intel Core i5-12450H generasi ke-12"],
        ["Memori", "RAM terpasang sekitar 8 GB (7,6 GiB terdeteksi)"],
        ["Python", "3.13.17"],
        ["Framework", "scikit-learn 1.10.0, pandas 3.1.2, NumPy 2.5.5"],
        ["Komputasi", "CPU; MLPRegressor scikit-learn"],
    ]
    story.append(make_table(environment_rows, [3.1 * cm, content_width - 3.1 * cm], styles))
    story.append(Spacer(1, 8))
    story.append(
        paragraph(
            "Skenario A menguji MLP 64 neuron tanpa normalisasi untuk melihat "
            "dampak perbedaan skala fitur. Skenario B menggunakan arsitektur yang "
            "sama dengan StandardScaler. Skenario C memakai dua hidden layer "
            "(128, 64) dengan StandardScaler. Baseline memprediksi nilai rata-rata "
            "target subset training. Seluruh konfigurasi menggunakan aktivasi "
            "ReLU, optimizer Adam, alpha 0,0001, learning rate awal 0,001, seed 42, "
            "dan maksimum 400 iterasi.",
            styles,
        )
    )
    story.append(
        paragraph(
            "Kriteria pemilihan adalah RMSE terkecil pada validation. Setelah "
            "pemilihan, model ANN dan baseline dilatih ulang pada train+validation "
            "untuk memanfaatkan data pengembangan; evaluasi final hanya dilakukan "
            "pada testing. Artefak mencakup model joblib, metadata, CSV metrik, "
            "prediksi sampel uji, dan gambar evaluasi.",
            styles,
        )
    )
    story.append(
        paragraph(
            "Cara menjalankan: aktifkan virtual environment, pasang dependensi "
            "dari requirements.txt, lalu jalankan `python train.py`. Untuk demo, "
            "jalankan `python predict.py`; program geocoding memerlukan internet. "
            "Laporan ini dibuat dengan `python generate_report.py` setelah "
            "artefak eksperimen tersedia.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("BAB VI. HASIL VALIDASI DAN PEMILIHAN MODEL", styles, "h1"))
    validation_rows = [["Model", "MAE (USD)", "RMSE (USD)", "R²"]]
    for row in validation.itertuples(index=False):
        validation_rows.append(
            [
                MODEL_LABELS.get(row.model, row.model),
                currency(row.MAE_USD),
                currency(row.RMSE_USD),
                f"{row.R2:.4f}",
            ]
        )
    story.append(make_table(validation_rows, [4.6 * cm, 3.0 * cm, 3.0 * cm, 1.4 * cm], styles))
    story.append(Spacer(1, 7))
    story.append(image(OUTPUTS / "validation_rmse.png", content_width, 215))
    story.append(
        paragraph(
            "RMSE validation terendah diperoleh ANN 128-64 dengan normalisasi. "
            "Perbandingan ANN 64 tanpa scaling dan ANN 64 dengan scaling "
            "menunjukkan perbedaan besar, sehingga penskalaan fitur penting pada "
            "dataset ini. Baseline mean menjadi pembanding sederhana dan tidak "
            "menjadi kandidat ANN terpilih. Semua keputusan konfigurasi dibuat "
            "menggunakan validation, bukan test set.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("BAB VI. HASIL TESTING DAN KURVA PEMBELAJARAN", styles, "h1"))
    test_rows = [["Model", "MAE (USD)", "RMSE (USD)", "R²"]]
    for row in testing.itertuples(index=False):
        test_rows.append(
            [
                MODEL_LABELS.get(row.model, row.model),
                currency(row.MAE_USD),
                currency(row.RMSE_USD),
                f"{row.R2:.4f}",
            ]
        )
    story.append(make_table(test_rows, [4.6 * cm, 3.0 * cm, 3.0 * cm, 1.4 * cm], styles))
    story.append(Spacer(1, 6))
    chart_row = [[
        image(OUTPUTS / "test_actual_vs_predicted.png", 215, 165),
        image(OUTPUTS / "training_validation_mse.png", 215, 165),
    ]]
    chart_table = Table(chart_row, colWidths=[content_width / 2, content_width / 2])
    chart_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.append(chart_table)
    story.append(
        paragraph(
            "Pada test set, ANN terpilih memperoleh MAE "
            f"{currency(metadata['final_test_metrics']['MAE_USD'])}, RMSE "
            f"{currency(metadata['final_test_metrics']['RMSE_USD'])}, dan "
            f"R² {metadata['final_test_metrics']['R2']:.4f}. Baseline mean "
            f"memperoleh MAE {currency(metadata['baseline_test_metrics']['MAE_USD'])} "
            f"dan RMSE {currency(metadata['baseline_test_metrics']['RMSE_USD'])}. "
            "Grafik kiri membandingkan prediksi dengan nilai aktual; grafik kanan "
            "menunjukkan MSE per epoch pada training dan validation untuk "
            "konfigurasi terpilih.",
            styles,
        )
    )
    story.append(
        paragraph(
            "R² bukan accuracy klasifikasi dan tidak berarti setiap prediksi "
            "benar sebesar 80%. MAE menafsirkan rata-rata galat absolut dalam USD; "
            "RMSE lebih sensitif terhadap galat besar. Hasil ini berlaku untuk "
            "split acak dan distribusi dataset yang digunakan.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("BAB VI. ANALISIS, KETERBATASAN, DAN RISIKO", styles, "h1"))
    story.append(
        paragraph(
            "ANN mengungguli baseline mean pada test set. MAE model sekitar "
            f"{currency(metadata['final_test_metrics']['MAE_USD'])}, sedangkan "
            f"baseline sekitar {currency(metadata['baseline_test_metrics']['MAE_USD'])}. "
            "Perbedaan ini menunjukkan bahwa fitur mengandung sinyal prediktif "
            "pada pembagian data yang diuji. Kurva training-validation harus "
            "dibaca bersama: jarak validation MSE yang terus melebar dapat "
            "mengindikasikan overfitting; kedua kurva yang tinggi dan tidak "
            "menurun dapat menunjukkan underfitting.",
            styles,
        )
    )
    story.append(
        paragraph(
            "Keterbatasan utama adalah usia dan cakupan data. Dataset merupakan "
            "agregat blok sensus, bukan listing rumah individual atau transaksi "
            "pasar terkini; targetnya juga dibatasi di sekitar USD 500.000 [5]. "
            "Fitur seperti pendapatan, jumlah penghuni, dan kamar adalah ringkasan "
            "wilayah. Pembagian acak dapat menempatkan wilayah berdekatan pada "
            "training dan testing, sehingga skor test dapat terlalu optimistis "
            "untuk wilayah yang benar-benar baru.",
            styles,
        )
    )
    story.append(
        paragraph(
            "Demo geocoding memakai titik kota yang dikembalikan OpenStreetMap "
            "Nominatim [10]. Titik tersebut bukan koordinat blok sensus terpilih "
            "dan fitur demografi yang dimasukkan pengguna belum tentu berasal "
            "dari wilayah yang sama. Oleh sebab itu, demo hanya memeriksa alur "
            "inferensi, bukan validasi akurasi prediksi per kota.",
            styles,
        )
    )
    story.append(
        paragraph(
            "Risiko penggunaan meliputi salah tafsir prediksi sebagai penilaian "
            "properti, bias historis dataset, serta ekstrapolasi ke input di luar "
            "rentang training. Model tidak boleh digunakan untuk keputusan "
            "finansial. Pengembangan berikutnya: validasi berbasis wilayah, "
            "pembanding regresi nonlinier, pemantauan rentang fitur, interval "
            "ketidakpastian, dan pengujian pada data yang lebih baru serta "
            "berlisensi sesuai tujuan penggunaan.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("BAB VII. KESIMPULAN DAN PENGEMBANGAN", styles, "h1"))
    story.append(
        paragraph(
            "Project berhasil membangun dan menguji ANN untuk regresi median "
            "nilai rumah pada dataset California Housing. Konfigurasi terpilih "
            "adalah MLP dua hidden layer (128, 64) dengan StandardScaler, ReLU, "
            "Adam, dan squared error. Pada test set 3.096 sampel, metrik yang "
            "dihitung adalah MAE "
            f"{currency(metadata['final_test_metrics']['MAE_USD'])}, RMSE "
            f"{currency(metadata['final_test_metrics']['RMSE_USD'])}, dan "
            f"R² {metadata['final_test_metrics']['R2']:.4f}. Hasil ini lebih baik "
            "daripada baseline mean untuk split eksperimen ini.",
            styles,
        )
    )
    story.append(
        paragraph(
            "Kesimpulan dibatasi pada data dan metodologi yang diuji. Model "
            "bukan estimator harga rumah individual, tidak menggambarkan pasar "
            "Indonesia, dan belum membuktikan generalisasi geografis. Hasil "
            "testing tidak boleh digunakan sebagai penilaian atau nasihat "
            "finansial.",
            styles,
        )
    )
    story.append(paragraph("7.1 Pengembangan", styles, "h2"))
    story.append(
        paragraph(
            "Pengembangan yang disarankan meliputi evaluasi spatial holdout "
            "berdasarkan koordinat, pencarian hyperparameter yang dibatasi pada "
            "training-validation, baseline tambahan seperti regresi linear dan "
            "Random Forest, analisis residual per rentang target, serta validasi "
            "pada dataset properti yang lebih baru. Klaim peningkatan hanya "
            "dibuat setelah pengujian yang dapat direproduksi.",
            styles,
        )
    )
    story.append(paragraph("7.2 Kontribusi Anggota (wajib disesuaikan)", styles, "h2"))
    contribution_rows = [
        ["Nama / NIM", "Kontribusi aktual dan bukti"],
        ["[Anggota 1] / [NIM]", "[Koordinasi, latar belakang, studi literatur]"],
        ["[Anggota 2] / [NIM]", "[Dataset, lisensi, pemeriksaan, preprocessing]"],
        ["[Anggota 3] / [NIM]", "[Arsitektur, kode, training, eksperimen]"],
        ["[Anggota 4] / [NIM]", "[Testing, analisis, visualisasi, demonstrasi]"],
    ]
    story.append(make_table(contribution_rows, [4.0 * cm, content_width - 4.0 * cm], styles))
    story.append(Spacer(1, 5))
    story.append(
        paragraph(
            "Pernyataan penggunaan AI: AI generatif digunakan sebagai alat bantu "
            "penyusunan kode, struktur, dan draf penjelasan. Anggota kelompok "
            "wajib memverifikasi isi, menyesuaikan kontribusi nyata, serta "
            "memahami dan dapat menjelaskan seluruh bagian project.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("DAFTAR PUSTAKA", styles, "h1"))
    references = [
        "[1] Pace, R. K., &amp; Barry, R. (1997). Sparse spatial autoregressions. "
        "<i>Statistics &amp; Probability Letters, 33</i>(3), 291-297. "
        "https://doi.org/10.1016/S0167-7152(96)00140-X.",
        "[2] Rumelhart, D. E., Hinton, G. E., &amp; Williams, R. J. (1986). "
        "Learning representations by back-propagating errors. <i>Nature, "
        "323</i>(6088), 533-536. https://doi.org/10.1038/323533a0.",
        "[3] Kingma, D. P., &amp; Ba, J. (2015). Adam: A method for stochastic "
        "optimization. <i>International Conference on Learning Representations</i>. "
        "https://doi.org/10.48550/arXiv.1412.6980.",
        "[4] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in "
        "Python. <i>Journal of Machine Learning Research, 12</i>, 2825-2830. "
        "https://jmlr.org/papers/v12/pedregosa11a.html.",
        "[5] Scikit-learn developers. (n.d.). <i>fetch_california_housing</i>. "
        "Dokumentasi scikit-learn. "
        "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html.",
        "[6] Scikit-learn developers. (n.d.). <i>MLPRegressor</i>. "
        "Dokumentasi scikit-learn. "
        "https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html.",
        "[7] Scikit-learn developers. (n.d.). <i>StandardScaler</i>. "
        "Dokumentasi scikit-learn. "
        "https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html.",
        "[8] Scikit-learn developers. (n.d.). <i>train_test_split</i>. "
        "Dokumentasi scikit-learn. "
        "https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html.",
        "[9] Scikit-learn developers. (n.d.). <i>Metrics and scoring: "
        "quantifying the quality of predictions</i>. Dokumentasi scikit-learn. "
        "https://scikit-learn.org/stable/modules/model_evaluation.html.",
        "[10] OpenStreetMap contributors. (n.d.). <i>Nominatim Search API</i>. "
        "https://nominatim.org/release-docs/latest/api/Search/.",
    ]
    for reference in references:
        story.append(paragraph(reference, styles, "reference"))
    story.append(PageBreak())

    story.append(paragraph("LAMPIRAN A. PETUNJUK EKSEKUSI DAN ARTEFAK", styles, "h1"))
    story.append(
        paragraph(
            "Persiapan environment (PowerShell):<br/>"
            "1. `py -m venv .venv`<br/>"
            "2. `\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt`<br/>"
            "3. `\\.venv\\Scripts\\python.exe train.py`<br/>"
            "4. `\\.venv\\Scripts\\python.exe predict.py` untuk demo inferensi.<br/>"
            "5. `\\.venv\\Scripts\\python.exe generate_report.py` untuk membuat ulang PDF.",
            styles,
        )
    )
    artifact_rows = [
        ["Artefak", "Isi"],
        ["train.py", "Training, seleksi validation, pengujian test, metrik, dan grafik."],
        ["predict.py", "Demo inferensi interaktif dengan pencarian koordinat kota."],
        ["outputs/best_model.joblib", "Model ANN final untuk inferensi."],
        ["outputs/test_metrics.csv", "MAE, RMSE, dan R² pada test set."],
        ["outputs/test_predictions.csv", "Nilai aktual, prediksi, dan galat absolut per sampel."],
        ["outputs/training_validation_mse.png", "Kurva MSE training-validation per epoch."],
    ]
    story.append(make_table(artifact_rows, [5.0 * cm, content_width - 5.0 * cm], styles))
    story.append(Spacer(1, 10))
    story.append(
        paragraph(
            "Dataset diunduh melalui scikit-learn pada eksekusi pertama dan "
            "disimpan di cache lokal. Pencarian nama kota pada demo mengirim "
            "query lokasi ke Nominatim; jangan memasukkan alamat pribadi atau "
            "informasi sensitif.",
            styles,
        )
    )
    story.append(PageBreak())
    story.append(paragraph("LAMPIRAN B. PEMERIKSAAN SEBELUM PENGUMPULAN", styles, "h1"))
    checklist = [
        "Ganti identitas anggota dan NIM pada sampul.",
        "Isi kontribusi berdasarkan pekerjaan nyata dan siapkan bukti kontribusi.",
        "Konfirmasikan kepada dosen bahwa MLPRegressor scikit-learn diterima.",
        "Baca ulang angka dan narasi, lalu pastikan sesuai dengan CSV/PNG di outputs.",
        "Tambahkan dokumentasi demo/presentasi kelompok dan lampiran yang diminta dosen.",
        "Pastikan format akhir dan tautan repositori sesuai instruksi pengumpulan.",
    ]
    for item in checklist:
        story.append(paragraph("[ ] " + escape(item), styles))

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=2.5 * cm,
        leftMargin=2.5 * cm,
        topMargin=2.5 * cm,
        bottomMargin=2.5 * cm,
        title="Prediksi Harga Rumah Menggunakan Artificial Neural Network",
        author="Kelompok Project TIF701",
        subject="Laporan project kecerdasan buatan",
    )
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"Laporan berhasil dibuat: {PDF_PATH}")


if __name__ == "__main__":
    build_report()
