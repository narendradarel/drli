import csv
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from nodes import (analisis_risiko_node, cleaning_node, edukasi_node,
                   klasifikasi_node, retrieval_node, review_node)
from state import StatusPasien


def jalur_validasi(keadaan: StatusPasien):
    if keadaan["data_bersih"]["valid"]:
        return "klasifikasi_node"
    return "review_node"


def jalur_risiko(keadaan: StatusPasien):
    if keadaan["status"] == "SEHAT":
        return "retrieval_node"
    return "analisis_risiko_node"


alur = StateGraph(StatusPasien)
alur.add_node("cleaning_node", cleaning_node)
alur.add_node("klasifikasi_node", klasifikasi_node)
alur.add_node("review_node", review_node)
alur.add_node("analisis_risiko_node", analisis_risiko_node)
alur.add_node("retrieval_node", retrieval_node)
alur.add_node("edukasi_node", edukasi_node)

alur.add_edge(START, "cleaning_node")
alur.add_conditional_edges("cleaning_node", jalur_validasi, {
    "klasifikasi_node": "klasifikasi_node",
    "review_node": "review_node",
})
alur.add_conditional_edges("klasifikasi_node", jalur_risiko, {
    "retrieval_node": "retrieval_node",
    "analisis_risiko_node": "analisis_risiko_node",
})
alur.add_edge("analisis_risiko_node", "retrieval_node")
alur.add_edge("retrieval_node", "edukasi_node")
alur.add_edge("edukasi_node", END)
alur.add_edge("review_node", END)

graf = alur.compile()


class StatusSemua(TypedDict, total=False):
    jalankan_semua: bool
    hasil: list[dict]
    ringkasan: dict


def proses_semua_pasien(keadaan: StatusSemua):
    if not keadaan.get("jalankan_semua", False):
        return {"hasil": [], "ringkasan": {}}

    hasil = []
    lokasi = Path(__file__).with_name("pasien.csv")
    with open(lokasi, encoding="utf-8-sig", newline="") as file:
        for pasien in csv.DictReader(file):
            keluaran = graf.invoke({"data_mentah": pasien})
            hasil.append({
                "id_pasien": keluaran["data_bersih"]["id_pasien"],
                "label_asli": (pasien.get("label_asli") or "-").strip().upper(),
                "status": keluaran["status"],
                "keyakinan": keluaran.get("hasil_klasifikasi", {}).get("keyakinan"),
                "jumlah_faktor": keluaran.get("faktor_risiko", {}).get("jumlah", 0),
                "mode_edukasi": keluaran.get("mode_edukasi", "-"),
                "edukasi": keluaran["edukasi"],
            })

    ringkasan = {"total_pasien": len(hasil)}
    for status in ("SEHAT", "PREDIABETES", "DIABETES", "REVIEW"):
        ringkasan[status] = sum(p["status"] == status for p in hasil)
    ringkasan["sesuai_label_asli"] = sum(
        p["status"] == p["label_asli"] for p in hasil
    )
    ringkasan["edukasi_llm"] = sum(p["mode_edukasi"] == "LLM" for p in hasil)
    return {"hasil": hasil, "ringkasan": ringkasan}


alur_semua = StateGraph(StatusSemua)
alur_semua.add_node("proses_semua_pasien", proses_semua_pasien)
alur_semua.add_edge(START, "proses_semua_pasien")
alur_semua.add_edge("proses_semua_pasien", END)
graf_semua = alur_semua.compile()
