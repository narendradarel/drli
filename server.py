import csv
import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
if os.getenv("LANGSMITH_API_KEY", "").startswith("MASUKKAN"):
    os.environ["LANGSMITH_TRACING"] = "false"

from graph import graf  # noqa: E402
from nodes import NAMA_FAKTOR, buat_llm  # noqa: E402
from rag import cari_konteks  # noqa: E402

STATIC_DIR = BASE_DIR / "static"
PASIEN_CSV = BASE_DIR / "pasien.csv"

PROMPT_CHAT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Anda adalah asisten edukasi kesehatan untuk Diabetes Risk and Lifestyle Intelligence. "
        "Jawab pertanyaan pengguna menggunakan informasi pada bagian KONTEKS dan HASIL SKRINING PASIEN (jika ada). "
        "Jangan menambahkan fakta atau angka medis yang tidak ada di KONTEKS, dan jangan memberikan diagnosis, nama obat, atau dosis obat. "
        "Gunakan bahasa Indonesia yang jelas, ramah, dan ringkas. Sertakan nomor referensi seperti [1] jika merujuk ke konteks.",
    ),
    (
        "human",
        "HASIL SKRINING PASIEN SAAT INI:\n{ringkasan_skrining}\n\n"
        "RIWAYAT PERCAKAPAN SINGKAT:\n{riwayat}\n\n"
        "KONTEKS PEDOMAN:\n{konteks}\n\n"
        "PERTANYAAN PENGGUNA:\n{pertanyaan}",
    ),
])


def _muat_daftar_pasien():
    if not PASIEN_CSV.exists():
        return []
    with PASIEN_CSV.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _format_ringkasan_skrining(skrining: dict | None) -> str:
    if not skrining:
        return "Belum ada hasil skrining pasien pada sesi ini."
    status = skrining.get("status", "-")
    klas = skrining.get("hasil_klasifikasi") or {}
    keyakinan = klas.get("keyakinan", "-")
    faktor = skrining.get("faktor_risiko") or {}
    kode = (
        faktor.get("kondisi_kesehatan", [])
        + faktor.get("kebiasaan_hidup", [])
        + faktor.get("faktor_lain", [])
    )
    daftar_faktor = ", ".join(NAMA_FAKTOR.get(k, k) for k in kode) or "tidak ada"
    return (
        f"Status: {status} (keyakinan model: {keyakinan}%)\n"
        f"Faktor risiko terdeteksi: {daftar_faktor}"
    )


def _format_riwayat(history: list | None) -> str:
    if not history:
        return "-"
    baris = []
    for item in history[-6:]:
        peran = "Pengguna" if item.get("role") == "user" else "Asisten"
        teks = str(item.get("text") or "").strip()
        if teks:
            baris.append(f"{peran}: {teks[:400]}")
    return "\n".join(baris) or "-"


def _format_konteks_sumber(dokumen_list):
    sumber = []
    potongan_teks = []
    for idx, doc in enumerate(dokumen_list, start=1):
        nama_file = doc.metadata.get("sumber", "pedoman.pdf")
        bagian = doc.metadata.get("bagian", "Bagian Pedoman")
        sumber.append({
            "index": idx,
            "title": bagian,
            "file": nama_file,
            "content": doc.page_content,
        })
        potongan_teks.append(f"[{idx}] ({nama_file} - {bagian})\n{doc.page_content}")
    return sumber, "\n\n".join(potongan_teks)


def _susun_jawaban_cadangan(pertanyaan: str, dokumen_list, alasan: str | None = None) -> str:
    if not dokumen_list:
        return (
            "Maaf, saya belum menemukan bagian yang relevan di pedoman gaya hidup diabetes untuk pertanyaan tersebut. "
            "Coba tanyakan seputar pola makan Isi Piringku, aktivitas fisik, perilaku CERDIK, obesitas, tekanan darah tinggi, "
            "kolesterol, atau lakukan **Skrining Risiko** menggunakan tombol di atas."
        )

    baris = [
        "Berikut informasi relevan dari pedoman gaya hidup diabetes:"
    ]
    for idx, doc in enumerate(dokumen_list, start=1):
        bagian = doc.metadata.get("bagian", "Pedoman")
        cuplikan = " ".join(doc.page_content.split())
        if len(cuplikan) > 360:
            cuplikan = cuplikan[:357].rsplit(" ", 1)[0] + "..."
        baris.append(f"{idx}. **{bagian}** [{idx}]\n{cuplikan}")

    if alasan:
        baris.append(f"\n_Catatan: jawaban disusun dalam mode fallback ({alasan})._")
    return "\n\n".join(baris)


async def home(request):
    return FileResponse(STATIC_DIR / "index.html")


async def list_patients(request):
    pasien = _muat_daftar_pasien()
    return JSONResponse({"patients": pasien})


async def run_screening(request):
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"detail": "Format JSON tidak valid."}, status_code=400)

    data_mentah = payload.get("data_mentah") if isinstance(payload, dict) and "data_mentah" in payload else payload
    if not isinstance(data_mentah, dict):
        return JSONResponse({"detail": "Data pasien harus berupa objek JSON."}, status_code=400)

    keluaran = graf.invoke({"data_mentah": data_mentah})
    return JSONResponse(keluaran)


async def chat_endpoint(request):
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"detail": "Format JSON tidak valid."}, status_code=400)

    question = str(payload.get("question") or "").strip()
    if not question:
        return JSONResponse({"detail": "Pertanyaan tidak boleh kosong."}, status_code=400)

    screening_context = payload.get("screening_context")
    history = payload.get("history")

    kueri = [question]
    if isinstance(screening_context, dict):
        status = screening_context.get("status")
        if status and status != "REVIEW":
            kueri.append(f"{question} {status.lower()}")

    dokumen = cari_konteks(kueri, batas=4)
    if not dokumen and "diabetes" not in question.lower():
        dokumen = cari_konteks([f"diabetes {question}"], batas=4)

    sources, konteks_teks = _format_konteks_sumber(dokumen)
    llm = buat_llm()
    mode = "RAG_FALLBACK"

    if llm is not None and dokumen:
        try:
            rantai = PROMPT_CHAT | llm | StrOutputParser()
            answer = rantai.invoke({
                "ringkasan_skrining": _format_ringkasan_skrining(screening_context),
                "riwayat": _format_riwayat(history),
                "konteks": konteks_teks,
                "pertanyaan": question,
            }).strip()
            mode = "LLM"
        except Exception as exc:
            answer = _susun_jawaban_cadangan(question, dokumen, f"LLM gagal: {type(exc).__name__}")
    else:
        alasan = "GROQ_API_KEY belum diisi di .env" if llm is None else None
        answer = _susun_jawaban_cadangan(question, dokumen, alasan)

    return JSONResponse({
        "answer": answer,
        "sources": sources,
        "mode": mode,
    })


routes = [
    Route("/", home, methods=["GET"]),
    Route("/api/patients", list_patients, methods=["GET"]),
    Route("/api/screening", run_screening, methods=["POST"]),
    Route("/api/chat", chat_endpoint, methods=["POST"]),
    Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)
