import csv
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
if os.getenv("LANGSMITH_API_KEY", "").startswith("MASUKKAN"):
    os.environ["LANGSMITH_TRACING"] = "false"

from graph import graf  # noqa: E402

NAMA_KOLOM = {
    "kondisi_kesehatan": "Kondisi kesehatan",
    "kebiasaan_hidup": "Kebiasaan hidup",
    "faktor_lain": "Faktor lain",
}
FORMAT = "{:<6} {:<6} {:<6} {:<12} {:<12} {:<8} {}"


def baca_pasien():
    lokasi = Path(__file__).with_name("pasien.csv")
    with lokasi.open(encoding="utf-8-sig", newline="") as berkas:
        return list(csv.DictReader(berkas))


def jalankan():
    ringkasan = {"SEHAT": 0, "PREDIABETES": 0, "DIABETES": 0, "REVIEW": 0}
    sesuai = 0
    edukasi_llm = 0

    print("HASIL SKRINING RISIKO DIABETES\n")
    print(FORMAT.format("ID", "Usia", "BMI", "Label Asli", "Hasil", "Yakin", "Faktor"))
    for pasien in baca_pasien():
        keluaran = graf.invoke({"data_mentah": pasien})
        data = keluaran["data_bersih"]
        status = keluaran["status"]
        label = (pasien.get("label_asli") or "-").strip().upper()
        yakin = keluaran.get("hasil_klasifikasi", {}).get("keyakinan")
        faktor = keluaran.get("faktor_risiko", {}).get("jumlah", "-")
        usia = f"{data['usia']:.0f}" if data["usia"] is not None else "-"
        bmi = f"{data['bmi']:.1f}" if data["bmi"] is not None else "-"
        ringkasan[status] += 1
        sesuai += status == label
        edukasi_llm += keluaran.get("mode_edukasi") == "LLM"
        yakin_teks = f"{yakin}%" if yakin is not None else "-"
        print(FORMAT.format(data["id_pasien"], usia, bmi, label, status,
                            yakin_teks, faktor))

    print("\nRINGKASAN")
    print(f"{'Total Data':<18}: {sum(ringkasan.values())}")
    for status, jumlah in ringkasan.items():
        print(f"{status:<18}: {jumlah}")
    print(f"{'Sesuai Label Asli':<18}: {sesuai}")
    print(f"{'Edukasi oleh LLM':<18}: {edukasi_llm}")


def tampilkan_detail(id_pasien):
    for pasien in baca_pasien():
        if "".join(pasien["id_pasien"].split()).upper() != id_pasien.upper():
            continue
        keluaran = graf.invoke({"data_mentah": pasien})
        print(f"DETAIL PASIEN {id_pasien.upper()}\n")
        print(f"Status        : {keluaran['status']}")
        if "hasil_klasifikasi" in keluaran:
            print(f"Peluang       : {keluaran['hasil_klasifikasi']['peluang']}")
        faktor = keluaran.get("faktor_risiko")
        if faktor:
            print("\nFaktor risiko:")
            for kunci, judul in NAMA_KOLOM.items():
                print(f"  {judul:<18}: {', '.join(faktor[kunci]) or '-'}")
        print(f"\nEdukasi (mode {keluaran.get('mode_edukasi', '-')}):")
        for kalimat in keluaran["edukasi"]:
            print(f"  {kalimat}")
        if keluaran.get("konteks"):
            print("\nSumber konteks (RAG):")
            for nomor, k in enumerate(keluaran["konteks"], start=1):
                print(f"  [{nomor}] {k['sumber']}")
        return
    print(f"Pasien {id_pasien} tidak ditemukan.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        tampilkan_detail(sys.argv[1])
    else:
        jalankan()
