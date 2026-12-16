from typing import TypedDict


class StatusPasien(TypedDict, total=False):
    data_mentah: dict
    data_bersih: dict
    hasil_klasifikasi: dict
    faktor_risiko: dict
    konteks: list[dict]
    edukasi: list[str]
    mode_edukasi: str
    status: str
