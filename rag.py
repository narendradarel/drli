import re
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import PrivateAttr
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

FOLDER_PENGETAHUAN = Path(__file__).with_name("pengetahuan")


def tokenisasi(teks):
    return re.findall(r"\w+", teks.lower())


def judul_bagian(teks):
    return teks.strip().splitlines()[0][:60]


def muat_dokumen():
    dokumen = []
    for lokasi in sorted(FOLDER_PENGETAHUAN.glob("*.pdf")):
        halaman = PdfReader(lokasi).pages
        teks = "\n".join(h.extract_text() or "" for h in halaman)
        # Pecah per bagian bernomor, misalnya "3. Aktivitas Fisik dan Olahraga"
        bagian = re.split(r"\n(?=\d{1,2}\. [A-Z])", teks)
        if len(bagian) > 1:
            bagian = bagian[1:]  # buang judul dan pengantar dokumen
        for isi in bagian:
            if isi.strip():
                dokumen.append(Document(
                    page_content=isi.strip(),
                    metadata={"sumber": lokasi.name, "bagian": judul_bagian(isi)},
                ))
    return dokumen


class PencariBM25(BaseRetriever):
    """Retriever LangChain berbasis algoritma BM25 (pencarian kata kunci)."""

    dokumen: list[Document]
    k: int = 1
    _bm25: BM25Okapi = PrivateAttr()

    def model_post_init(self, konteks):
        self._bm25 = BM25Okapi([tokenisasi(d.page_content) for d in self.dokumen])

    def _get_relevant_documents(self, query, *, run_manager):
        skor = self._bm25.get_scores(tokenisasi(query))
        urutan = sorted(range(len(skor)), key=lambda i: skor[i], reverse=True)
        return [self.dokumen[i] for i in urutan[: self.k] if skor[i] > 0]


@lru_cache(maxsize=1)
def buat_pencari():
    # Bagian yang panjang dipecah lagi menjadi potongan maks. 1.200 karakter
    pemecah = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=100)
    potongan = pemecah.split_documents(muat_dokumen())
    return PencariBM25(dokumen=potongan, k=1)


def cari_konteks(daftar_kueri, batas=6):
    pencari = buat_pencari()
    hasil = []
    for kueri in daftar_kueri:
        for dokumen in pencari.invoke(kueri):
            if dokumen not in hasil:
                hasil.append(dokumen)
    return hasil[:batas]
