import os
from pathlib import Path

import joblib
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq

from rag import cari_konteks
from state import StatusPasien

# Urutan fitur yang dipakai model (nama kolom dataset CDC)
FITUR = [
    "HighBP", "HighChol", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "GenHlth",
    "DiffWalk", "Sex", "Age",
]

# Nama input (bahasa Indonesia) -> nama kolom dataset CDC
KOLOM_BINER = {
    "tekanan_darah_tinggi": "HighBP",
    "kolesterol_tinggi": "HighChol",
    "merokok": "Smoker",
    "stroke": "Stroke",
    "penyakit_jantung": "HeartDiseaseorAttack",
    "aktivitas_fisik": "PhysActivity",
    "konsumsi_buah": "Fruits",
    "konsumsi_sayur": "Veggies",
    "alkohol_berat": "HvyAlcoholConsump",
    "sulit_berjalan": "DiffWalk",
}

# Pertanyaan gaya hidup tambahan (opsional). TIDAK masuk ke model ML karena
# tidak ada di dataset CDC; dipakai Agen 2 (faktor risiko) dan Agen 3 (RAG).
GAYA_HIDUP_TAMBAHAN = [
    "riwayat_diabetes_keluarga",
    "minuman_manis",
    "sering_gorengan",
    "banyak_duduk",
    "kurang_tidur",
    "sering_stres",
]

LABEL = {0: "SEHAT", 1: "PREDIABETES", 2: "DIABETES"}
LOKASI_MODEL = Path(__file__).with_name("model_drli.joblib")


# ---------- Agen 1: Klasifikasi Risiko ----------

def ke_biner(nilai):
    teks = str(nilai if nilai is not None else "").strip().lower()
    if teks in ("ya", "y", "1"):
        return 1
    if teks in ("tidak", "t", "0"):
        return 0
    return None


def ke_angka(nilai):
    try:
        return float(str(nilai).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None


def kategori_usia(usia):
    # Kategori usia BRFSS: 1 = 18-24, 2 = 25-29, ..., 12 = 75-79, 13 = 80+
    if usia < 25:
        return 1
    return min(13, int((usia - 25) // 5) + 2)


def normalisasi(data):
    id_pasien = "".join(str(data.get("id_pasien") or "").split()).upper()
    usia = ke_angka(data.get("usia"))
    bmi = ke_angka(data.get("bmi"))
    jenis_kelamin = str(data.get("jenis_kelamin") or "").strip().upper()[:1]
    kesehatan = ke_angka(data.get("kesehatan_umum"))
    biner = {
        kolom: ke_biner(data.get(nama)) for nama, kolom in KOLOM_BINER.items()
    }

    masalah = []
    if usia is None or not 18 <= usia <= 100:
        masalah.append("usia")
    if bmi is None or not 12 <= bmi <= 70:
        masalah.append("bmi")
    if jenis_kelamin not in ("L", "P"):
        masalah.append("jenis_kelamin")
    if kesehatan not in (1, 2, 3, 4, 5):
        masalah.append("kesehatan_umum")
    masalah += [nama for nama, kolom in KOLOM_BINER.items() if biner[kolom] is None]

    fitur = {}
    if not masalah:
        fitur = {
            **biner,
            "BMI": round(bmi, 1),
            "GenHlth": int(kesehatan),
            "Sex": 1 if jenis_kelamin == "L" else 0,
            "Age": kategori_usia(usia),
        }
    tambahan = {nama: ke_biner(data.get(nama)) or 0 for nama in GAYA_HIDUP_TAMBAHAN}
    return {
        "id_pasien": id_pasien or "-",
        "usia": usia,
        "bmi": bmi,
        "fitur": fitur,
        "tambahan": tambahan,
        "masalah": masalah,
        "valid": not masalah,
    }


def cleaning_node(keadaan: StatusPasien):
    normalisasi_data = RunnableLambda(normalisasi)
    return {"data_bersih": normalisasi_data.invoke(keadaan["data_mentah"])}


_model = None


def muat_model():
    global _model
    if _model is None:
        _model = joblib.load(LOKASI_MODEL)
    return _model


def klasifikasi_node(keadaan: StatusPasien):
    model = muat_model()
    baris = pd.DataFrame([keadaan["data_bersih"]["fitur"]])[FITUR]
    peluang = model.predict_proba(baris)[0]
    kelas = int(model.classes_[peluang.argmax()])
    hasil = {
        "tingkat": LABEL[kelas],
        "keyakinan": round(float(peluang.max()) * 100, 1),
        "peluang": {
            LABEL[int(k)]: round(float(p) * 100, 1)
            for k, p in zip(model.classes_, peluang)
        },
    }
    return {"hasil_klasifikasi": hasil, "status": LABEL[kelas]}


def review_node(keadaan: StatusPasien):
    kolom = ", ".join(keadaan["data_bersih"]["masalah"])
    return {
        "status": "REVIEW",
        "edukasi": [
            f"Data belum lengkap atau tidak valid pada kolom: {kolom}. "
            "Periksa kembali data pasien."
        ],
    }


# ---------- Agen 2: Analisis Risiko ----------

NAMA_FAKTOR = {
    "tekanan_darah_tinggi": "Tekanan darah tinggi",
    "kolesterol_tinggi": "Kolesterol tinggi",
    "obesitas": "Obesitas (BMI >= 30)",
    "berat_badan_berlebih": "Berat badan berlebih (BMI 25-29,9)",
    "merokok": "Riwayat merokok",
    "kurang_aktivitas_fisik": "Kurang aktivitas fisik",
    "kurang_buah": "Jarang konsumsi buah",
    "kurang_sayur": "Jarang konsumsi sayur",
    "alkohol_berat": "Konsumsi alkohol berat",
    "usia_45_ke_atas": "Usia 45 tahun ke atas",
    "riwayat_stroke": "Riwayat stroke",
    "riwayat_penyakit_jantung": "Riwayat penyakit jantung",
    "sulit_berjalan": "Kesulitan berjalan",
    "kesehatan_umum_kurang": "Kondisi kesehatan umum kurang baik",
    "riwayat_diabetes_keluarga": "Riwayat diabetes di keluarga",
    "minuman_manis": "Sering minum minuman manis",
    "sering_gorengan": "Sering makan gorengan / makanan cepat saji",
    "banyak_duduk": "Banyak duduk (lebih dari 6 jam sehari)",
    "kurang_tidur": "Kurang tidur (kurang dari 7 jam)",
    "sering_stres": "Sering merasa stres",
}


def analisis_risiko_node(keadaan: StatusPasien):
    f = keadaan["data_bersih"]["fitur"]
    usia = keadaan["data_bersih"]["usia"]
    kondisi, kebiasaan, lainnya = [], [], []

    if f["HighBP"]:
        kondisi.append("tekanan_darah_tinggi")
    if f["HighChol"]:
        kondisi.append("kolesterol_tinggi")
    if f["BMI"] >= 30:
        kondisi.append("obesitas")
    elif f["BMI"] >= 25:
        kondisi.append("berat_badan_berlebih")

    if f["Smoker"]:
        kebiasaan.append("merokok")
    if not f["PhysActivity"]:
        kebiasaan.append("kurang_aktivitas_fisik")
    if not f["Fruits"]:
        kebiasaan.append("kurang_buah")
    if not f["Veggies"]:
        kebiasaan.append("kurang_sayur")
    if f["HvyAlcoholConsump"]:
        kebiasaan.append("alkohol_berat")

    tambahan = keadaan["data_bersih"].get("tambahan") or {}
    for kode in ("minuman_manis", "sering_gorengan", "banyak_duduk",
                 "kurang_tidur", "sering_stres"):
        if tambahan.get(kode):
            kebiasaan.append(kode)

    if usia >= 45:
        lainnya.append("usia_45_ke_atas")
    if f["Stroke"]:
        lainnya.append("riwayat_stroke")
    if f["HeartDiseaseorAttack"]:
        lainnya.append("riwayat_penyakit_jantung")
    if f["DiffWalk"]:
        lainnya.append("sulit_berjalan")
    if f["GenHlth"] >= 4:
        lainnya.append("kesehatan_umum_kurang")
    if tambahan.get("riwayat_diabetes_keluarga"):
        lainnya.append("riwayat_diabetes_keluarga")

    return {
        "faktor_risiko": {
            "kondisi_kesehatan": kondisi,
            "kebiasaan_hidup": kebiasaan,
            "faktor_lain": lainnya,
            "jumlah": len(kondisi) + len(kebiasaan) + len(lainnya),
        }
    }


# ---------- Agen 3: Edukasi Lifestyle (retrieval) ----------

KUERI_STATUS = {
    "SEHAT": ["perilaku CERDIK cek kesehatan berkala",
              "aktivitas fisik olahraga menit minggu", "pola makan Isi Piringku"],
    "PREDIABETES": ["prediabetes pencegahan perubahan gaya hidup"],
    "DIABETES": ["diabetes pemeriksaan gula darah tenaga kesehatan"],
}

KATA_KUNCI = {
    "tekanan_darah_tinggi": "tekanan darah tinggi natrium garam",
    "kolesterol_tinggi": "kolesterol lemak minyak goreng",
    "obesitas": "obesitas penurunan berat badan",
    "berat_badan_berlebih": "berat badan berlebih BMI",
    "merokok": "merokok perokok berhenti rokok",
    "kurang_aktivitas_fisik": "aktivitas fisik olahraga menit minggu",
    "kurang_buah": "konsumsi buah setiap hari",
    "kurang_sayur": "sayur setengah piring",
    "alkohol_berat": "konsumsi alkohol berat",
    "minuman_manis": "minuman berpemanis gula 50 gram",
    "sering_gorengan": "lemak 67 gram minyak goreng gorengan",
    "banyak_duduk": "aktivitas fisik semua jenis gerak berjalan kaki",
    "kurang_tidur": "istirahat cukup",
    "sering_stres": "kelola stres",
    "faktor_lain": "memeriksakan diri tenaga kesehatan usia 45 stroke jantung orang tua saudara kandung",
}


def kebiasaan_tambahan(keadaan):
    # Untuk pasien SEHAT, Agen 2 dilewati. Agen 3 tetap membaca jawaban
    # gaya hidup tambahan dari data_bersih agar edukasinya tidak salah sasaran.
    tambahan = (keadaan.get("data_bersih") or {}).get("tambahan") or {}
    return [kode for kode in GAYA_HIDUP_TAMBAHAN if tambahan.get(kode)]


def retrieval_node(keadaan: StatusPasien):
    faktor = keadaan.get("faktor_risiko") or {}
    kode = faktor.get("kondisi_kesehatan", []) + faktor.get("kebiasaan_hidup", [])
    if faktor.get("faktor_lain"):
        kode.append("faktor_lain")
    if not faktor:
        for k in kebiasaan_tambahan(keadaan):
            kode.append("faktor_lain" if k == "riwayat_diabetes_keluarga" else k)

    kueri = KUERI_STATUS[keadaan["status"]] + [KATA_KUNCI[k] for k in kode]
    dokumen = cari_konteks(kueri)
    konteks = [
        {
            "sumber": f"{d.metadata['sumber']} - {d.metadata['bagian']}",
            "isi": d.page_content,
        }
        for d in dokumen
    ]
    return {"konteks": konteks}


# ---------- Agen 3: Edukasi Lifestyle (template cadangan) ----------

PEMBUKA = {
    "SEHAT": "Hasil skrining berada pada kategori SEHAT. "
             "Pertahankan pola hidup yang sudah baik.",
    "PREDIABETES": "Hasil skrining menunjukkan indikasi PREDIABETES. "
                   "Kondisi ini masih dapat dicegah agar tidak berkembang menjadi "
                   "diabetes melalui perubahan gaya hidup.",
    "DIABETES": "Hasil skrining menunjukkan indikasi DIABETES. "
                "Segera konsultasikan ke tenaga kesehatan untuk pemeriksaan "
                "gula darah lebih lanjut.",
}

SARAN = {
    "tekanan_darah_tinggi": "Kurangi konsumsi garam dan periksa tekanan darah "
                            "secara rutin.",
    "kolesterol_tinggi": "Batasi gorengan dan makanan berlemak jenuh.",
    "obesitas": "Turunkan berat badan secara bertahap; penurunan 5-7% sudah "
                "membantu menurunkan risiko.",
    "berat_badan_berlebih": "Jaga porsi makan agar berat badan kembali ke "
                            "rentang normal.",
    "merokok": "Berhenti merokok; minta pendampingan layanan berhenti merokok "
               "bila perlu.",
    "kurang_aktivitas_fisik": "Mulai aktif bergerak, misalnya jalan cepat 30 menit, "
                              "5 hari per minggu.",
    "kurang_buah": "Konsumsi buah setiap hari sebagai pengganti camilan manis.",
    "kurang_sayur": "Isi setengah piring makan dengan sayur.",
    "alkohol_berat": "Batasi atau hentikan konsumsi alkohol.",
    "minuman_manis": "Kurangi minuman manis; batas gula maksimal 50 gram "
                     "(4 sendok makan) per hari.",
    "sering_gorengan": "Kurangi gorengan; batas lemak maksimal 67 gram "
                       "(5 sendok makan minyak) per hari.",
    "banyak_duduk": "Selingi duduk lama dengan bergerak, misalnya berjalan kaki "
                    "atau pekerjaan rumah tangga.",
    "kurang_tidur": "Biasakan istirahat yang cukup setiap hari.",
    "sering_stres": "Kelola stres, misalnya dengan aktivitas fisik dan "
                    "kebiasaan sehat yang rutin.",
}

SARAN_UMUM = [
    "Lakukan aktivitas fisik minimal 150 menit per minggu.",
    "Konsumsi sayur dan buah setiap hari serta batasi minuman manis.",
    "Lakukan cek kesehatan secara berkala.",
]

PENUTUP = {
    "PREDIABETES": "Periksa gula darah secara berkala untuk memantau "
                   "perkembangan kondisi.",
    "DIABETES": "Ikuti anjuran tenaga kesehatan terkait pemeriksaan dan pengobatan.",
}


def susun_edukasi(keadaan):
    status = keadaan["status"]
    faktor = keadaan.get("faktor_risiko")
    pesan = [PEMBUKA[status]]

    if status == "SEHAT" or not faktor:
        tambahan = kebiasaan_tambahan(keadaan)
        if tambahan:
            pesan = ["Hasil skrining berada pada kategori SEHAT, namun ada beberapa "
                     "kebiasaan yang sebaiknya diperbaiki."]
            pesan += [SARAN[k] for k in tambahan if k in SARAN]
            if "riwayat_diabetes_keluarga" in tambahan:
                pesan.append("Karena ada riwayat diabetes di keluarga, lakukan "
                             "pemeriksaan gula darah secara berkala.")
        pesan += SARAN_UMUM
    else:
        dapat_diubah = faktor["kondisi_kesehatan"] + faktor["kebiasaan_hidup"]
        pesan += [SARAN[kode] for kode in dapat_diubah if kode in SARAN]
        if faktor["faktor_lain"]:
            daftar = ", ".join(
                NAMA_FAKTOR[kode].lower() for kode in faktor["faktor_lain"]
            )
            pesan.append(
                f"Faktor yang perlu diperhatikan bersama tenaga kesehatan: {daftar}."
            )
        pesan.append(PENUTUP[status])

    pesan.append(
        "Catatan: hasil ini merupakan skrining edukatif, bukan diagnosis medis."
    )
    return pesan


# ---------- Agen 3: Edukasi Lifestyle (LLM) ----------

PROMPT_EDUKASI = ChatPromptTemplate.from_messages([
    ("system",
     "Anda adalah asisten edukasi kesehatan untuk skrining risiko diabetes. "
     "Gunakan hanya informasi pada bagian KONTEKS dan jangan menambahkan fakta "
     "atau angka yang tidak ada di KONTEKS. Jangan memberikan diagnosis, nama obat, "
     "atau dosis obat. Gunakan bahasa Indonesia yang sederhana dan sopan."),
    ("human",
     "HASIL SKRINING\n"
     "Status: {status}\n"
     "Keyakinan model: {keyakinan}%\n"
     "Faktor risiko: {faktor}\n\n"
     "KONTEKS\n{konteks}\n\n"
     "Susun edukasi dengan format berikut:\n"
     "1. Satu paragraf pembuka yang menjelaskan arti status pasien.\n"
     "2. Tiga sampai lima rekomendasi bernomor yang sesuai dengan faktor risiko "
     "pasien. Akhiri setiap rekomendasi dengan nomor sumber, misalnya [1].\n"
     "3. Satu kalimat penutup bahwa hasil ini merupakan skrining edukatif, "
     "bukan diagnosis medis."),
])


def buat_llm():
    kunci = os.getenv("GROQ_API_KEY", "")
    if not kunci or kunci.startswith("MASUKKAN"):
        return None
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        temperature=0.3, max_retries=1, timeout=60,
    )


def siapkan_masukan(keadaan):
    faktor = keadaan.get("faktor_risiko")
    if faktor:
        kode = (faktor["kondisi_kesehatan"] + faktor["kebiasaan_hidup"]
                + faktor["faktor_lain"])
        daftar_faktor = ", ".join(NAMA_FAKTOR[k] for k in kode) or "tidak ada"
    else:
        tambahan = kebiasaan_tambahan(keadaan)
        daftar_faktor = "tidak dianalisis karena status SEHAT"
        if tambahan:
            daftar_faktor += ("; namun pasien melaporkan kebiasaan: "
                              + ", ".join(NAMA_FAKTOR[k] for k in tambahan))
    konteks = "\n\n".join(
        f"[{nomor}] ({k['sumber']})\n{k['isi']}"
        for nomor, k in enumerate(keadaan.get("konteks", []), start=1)
    )
    return {
        "status": keadaan["status"],
        "keyakinan": keadaan["hasil_klasifikasi"]["keyakinan"],
        "faktor": daftar_faktor,
        "konteks": konteks,
    }


def edukasi_node(keadaan: StatusPasien):
    llm = buat_llm()
    mode = "TEMPLATE"
    if llm is not None:
        try:
            rantai = PROMPT_EDUKASI | llm | StrOutputParser()
            teks = rantai.invoke(siapkan_masukan(keadaan))
            baris = [b.strip() for b in teks.splitlines() if b.strip()]
            return {"edukasi": baris, "mode_edukasi": "LLM"}
        except Exception as galat:
            mode = f"TEMPLATE (LLM gagal: {type(galat).__name__})"

    edukasi = RunnableLambda(susun_edukasi)
    return {"edukasi": edukasi.invoke(keadaan), "mode_edukasi": mode}