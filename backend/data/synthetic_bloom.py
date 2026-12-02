import random

BLOOM = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]

CHARTS = [
    "diagram batang", "diagram garis", "diagram lingkaran",
    "scatter plot", "heatmap", "diagram area",
]

PURPOSES = [
    "menunjukkan tren penjualan",
    "membandingkan beberapa kategori",
    "menunjukkan proporsi",
    "memperlihatkan korelasi antar variabel",
    "menampilkan pola antar wilayah",
    "menyoroti perubahan dari waktu ke waktu",
]

ISSUES = [
    "visual yang berantakan",
    "terlalu banyak warna",
    "label yang hilang",
    "sumbu yang menyesatkan",
    "kontras yang buruk",
    "elemen dekoratif yang berlebihan",
]

PREFIXES = [
    "", "", "",
    "Menurut saya, ",
    "Dalam jawaban saya, ",
    "Jujur saja, ",
    "Berdasarkan data ini, ",
]

# Dipakai semua level -> tidak menjadi petunjuk label.
SUFFIXES = [
    "", "", "",
    " pada data kuartal ini",
    " untuk laporan bulanan",
    " dalam tugas kelas",
    " sesuai arahan dosen",
    " berdasarkan dataset yang diberikan",
]

# 8 template per level. Sengaja ada kata kerja yang tumpang tindih antar level.
# Semua template WAJIB diakhiri titik.
TEMPLATES = {
    "Remember": [
        "{chart} adalah grafik yang digunakan untuk {purpose}.",
        "saya ingat bahwa {chart} dapat {purpose}.",
        "yang saya ketahui, {chart} biasanya dipakai untuk {purpose}.",
        "saya menyebutkan bahwa {chart} termasuk jenis grafik untuk {purpose}.",
        "{chart} dikenal sebagai grafik untuk {purpose}, itu yang saya pelajari.",
        "saya hafal bahwa {chart} dipakai untuk {purpose}.",
        "saya mengenali {chart} sebagai grafik untuk {purpose}.",
        "menurut materi, {chart} berguna untuk {purpose}.",
    ],
    "Understand": [
        "{chart} cocok karena membantu {purpose}.",
        "saya menjelaskan bahwa {chart} dipakai agar pembaca lebih mudah {purpose}.",
        "dengan kata sendiri, {chart} berguna karena dapat {purpose}.",
        "saya memahami bahwa {chart} membantu {purpose} sebab datanya tersusun jelas.",
        "saya meringkas bahwa {chart} dipakai untuk {purpose} karena mudah dibaca.",
        "maksud dari {chart} adalah agar orang bisa {purpose}.",
        "saya menjelaskan mengapa {chart} sering dipakai untuk {purpose}.",
        "saya menafsirkan {chart} sebagai cara untuk {purpose}.",
    ],
    "Apply": [
        "saya memilih {chart} untuk data ini agar dapat {purpose}.",
        "saya membuat {chart} dari data penjualan untuk {purpose}.",
        "saya menerapkan {chart} dan mengatur warnanya untuk {purpose}.",
        "saya menggunakan {chart} pada kasus ini untuk {purpose}.",
        "saya memilih {chart} daripada {chart2} supaya bisa {purpose}.",
        "saya membuat {chart} lalu menambahkan label untuk {purpose}.",
        "saya mengubah data menjadi {chart} untuk {purpose}.",
        "saya memakai {chart} dan menyesuaikan sumbunya untuk {purpose}.",
    ],
    "Analyze": [
        "saya membandingkan {chart} dengan {chart2} dan menguraikan {issue} pada keduanya.",
        "{chart} versus {chart2}: saya menelaah bagaimana {issue} memengaruhi pembacaan.",
        "saya memecah komponen {chart} lalu mencari hubungan antara {issue} dan pemahaman pembaca.",
        "saya membandingkan {chart} dengan {chart2} untuk melihat mana yang lebih membantu {purpose}, lalu menelusuri penyebab {issue}.",
        "saya memeriksa pola pada {chart} dan menghubungkannya dengan {issue}.",
        "saya membedakan peran {chart} dan {chart2} dalam {purpose} serta dampak {issue}.",
        "saya menelusuri mengapa {issue} muncul pada {chart}.",
        "saya mengurai struktur {chart} dan mengaitkannya dengan {issue}.",
    ],
    "Evaluate": [
        "saya menilai {chart} tidak efektif karena {issue}, dan saya membenarkan kritik ini.",
        "saya berargumen bahwa {chart} gagal akibat {issue}, sehingga {chart2} lebih layak.",
        "menurut penilaian saya {chart} lebih buruk daripada {chart2} karena {issue}, dan alasannya saya jelaskan.",
        "saya mengkritik {chart} karena {issue} dan menimbang apakah {purpose} masih tercapai.",
        "saya memutuskan {chart} kurang tepat karena {issue}, berdasarkan kriteria keterbacaan.",
        "saya menimbang kelebihan dan kekurangan {chart}, lalu menyimpulkan {issue} merusak tujuan {purpose}.",
        "saya membela pilihan {chart} dibanding {chart2} dengan alasan yang saya uji terhadap {issue}.",
        "saya menyimpulkan bahwa {chart} perlu diganti karena {issue}, dan saya menilai dampaknya.",
    ],
    "Create": [
        "saya merancang dashboard baru yang menggabungkan {chart} dan {chart2} untuk bercerita.",
        "saya membuat visualisasi orisinal dengan {chart} dan {chart2} untuk {purpose}.",
        "saya menyusun alur cerita data memakai {chart} lalu {chart2}.",
        "saya mendesain ulang {chart} sehingga bebas dari {issue} dan menambahkan anotasi sendiri.",
        "saya merumuskan rancangan baru yang memadukan {chart} dan {chart2} untuk {purpose}.",
        "saya mengusulkan tata letak baru yang menyatukan {chart} dengan {chart2}.",
        "saya mengembangkan konsep visual baru dari {chart} untuk {purpose}.",
        "saya menciptakan narasi visual yang memakai {chart} sebagai sorotan utama.",
    ],
}

# Mode "template": train/val/test memakai template yang berbeda (uji generalisasi pola).
TEMPLATE_POOLS = {"train": [0, 1, 2, 3, 4], "val": [5], "test": [6, 7]}
N_TEMPLATES = 8


def _build_text(rng, level, tpl_idx):
    tpl = TEMPLATES[level][tpl_idx]
    c1, c2 = rng.sample(CHARTS, 2)
    s = tpl.format(chart=c1, chart2=c2,
                   purpose=rng.choice(PURPOSES), issue=rng.choice(ISSUES))
    s = rng.choice(PREFIXES) + s
    s = s[0].upper() + s[1:]
    suffix = rng.choice(SUFFIXES)
    if suffix:
        s = s[:-1] + suffix + s[-1]
    return s


def _noisy_label(rng, y, p):
    """Dengan peluang p, label bergeser ke level tetangga (meniru ambiguitas anotator)."""
    if rng.random() >= p:
        return y
    neighbors = [v for v in (y - 1, y + 1) if 0 <= v < len(BLOOM)]
    return rng.choice(neighbors)


def split_dataset(n_per_class: int = 200, seed: int = 42,
                  mode: str = "template", train_noise: float = 0.10):
    """Dataset sintetis Bahasa Indonesia (versi sulit) untuk sanity check pipeline.

    mode        : "template" -> template train/val/test berbeda (lebih ketat)
                  "random"   -> semua split memakai seluruh template
    train_noise : proporsi label train yang bergeser ke level tetangga
                  (val/test tetap bersih)
    Return      : tr_x, tr_y, va_x, va_y, te_x, te_y

    Catatan: BUKAN bukti final penelitian. Untuk hasil akhir gunakan jawaban
    mahasiswa yang sebenarnya dan dilabeli manual.
    """
    assert mode in ("template", "random")
    assert all(len(v) == N_TEMPLATES for v in TEMPLATES.values())
    rng = random.Random(seed)

    n_tr = int(round(0.70 * n_per_class))
    n_va = int(round(0.15 * n_per_class))
    n_te = n_per_class - n_tr - n_va
    all_idx = list(range(N_TEMPLATES))
    pools = TEMPLATE_POOLS if mode == "template" else {k: all_idx for k in ("train", "val", "test")}

    seen = set()  # cegah kalimat identik antar split (leakage)
    out = {}
    for split, n in (("train", n_tr), ("val", n_va), ("test", n_te)):
        texts, labels = [], []
        for li, level in enumerate(BLOOM):
            for _ in range(n):
                for _try in range(200):
                    text = _build_text(rng, level, rng.choice(pools[split]))
                    if text not in seen:
                        break
                seen.add(text)
                texts.append(text)
                labels.append(li)
        if split == "train" and train_noise > 0:
            labels = [_noisy_label(rng, y, train_noise) for y in labels]
        order = list(range(len(texts)))
        rng.shuffle(order)
        out[split] = ([texts[i] for i in order], [labels[i] for i in order])

    return (*out["train"], *out["val"], *out["test"])


if __name__ == "__main__":
    from collections import Counter
    tr_x, tr_y, va_x, va_y, te_x, te_y = split_dataset(n_per_class=100, seed=1)
    print(f"train={len(tr_x)} val={len(va_x)} test={len(te_x)}")
    print("distribusi test:", dict(sorted(Counter(te_y).items())))
    for x, y in list(zip(te_x, te_y))[:8]:
        print(f"[{BLOOM[y]:10s}] {x}")