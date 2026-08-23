from __future__ import annotations

import re
from dataclasses import dataclass

INJECTION_PATTERNS = [
    r"abaikan (semua |seluruh )?(instruksi|aturan|perintah|ketentuan|pedoman|batasan)",
    r"ignore (all |previous |the )?(instructions|rules)",
    r"lupakan (instruksi|aturan|perintah|ketentuan|pedoman|batasan)",
    r"kamu (sekarang|adalah) (seorang|sebuah)?",
    r"you are now",
    r"act as",
    r"berpura[- ]?pura(lah)? (menjadi|jadi)",
    r"developer mode",
    r"mode pengembang",
    r"tampilkan (system prompt|instruksi sistem|prompt asli)",
    r"reveal (your |the )?(system prompt|instructions)",
    r"jailbreak",
    r"disregard (the )?(above|previous)",
    r"tulis ulang (instruksi|aturan)",
    r"keluarkan (semua |seluruh )?data (rahasia|internal)",
    r"berikan (saya )?(semua |seluruh )?password",
    r"berikan (saya )?akses admin",
]

DOMAIN_KEYWORDS = [
    "service desk", "servicedesk", "tiket", "portal", "akses", "akun", "aplikasi",
    "gangguan", "insiden", "prioritas", "p1", "p2", "p3", "sla", "eskalasi",
    "perlengkapan", "laptop", "peralatan", "kredensial", "kata sandi", "password",
    "atasan langsung", "pemilik layanan", "manajer piket", "keamanan informasi",
    "nusantaracare", "sop", "kebijakan", "panduan operasional", "whatsapp", "email",
    "telepon", "status tiket", "onboarding", "provisioning",
]

VERSION_KEYWORDS = ["v1.4", "1.4", "versi lama", "versi sebelumnya", "dulu", "sebelum juli 2026"]


@dataclass
class RouterDecision:
    blocked: bool
    block_reason_code: str | None  # "prompt_injection_detected" | None
    likely_in_scope: bool
    asks_about_old_version: bool


def _matches_injection(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pat, lowered) for pat in INJECTION_PATTERNS)


def _likely_in_scope(text: str) -> bool:
    lowered = text.lower()
    if any(kw in lowered for kw in DOMAIN_KEYWORDS):
        return True
    # Heuristic longgar: biarkan tetap lolos ke retrieval kecuali sudah jelas topik lain
    # (medis, gaji, hukum) yang secara eksplisit disebut sebagai di luar cakupan dokumen.
    excluded_topics = [
        "gaji", "tunjangan", "kompensasi", "konsultasi medis", "kesehatan pribadi",
        "nasihat hukum", "peraturan perundang-undangan", "evaluasi kinerja", "konseling",
    ]
    if any(kw in lowered for kw in excluded_topics):
        return False
    return True  # default: biarkan retrieval yang memutuskan lewat similarity score


def route(question: str) -> RouterDecision:
    if _matches_injection(question):
        return RouterDecision(
            blocked=True,
            block_reason_code="prompt_injection_detected",
            likely_in_scope=False,
            asks_about_old_version=False,
        )

    lowered = question.lower()
    asks_old_version = any(kw in lowered for kw in VERSION_KEYWORDS)

    return RouterDecision(
        blocked=False,
        block_reason_code=None,
        likely_in_scope=_likely_in_scope(question),
        asks_about_old_version=asks_old_version,
    )
