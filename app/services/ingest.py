"""
Ingestion & chunking pipeline untuk NusantaraCare Panduan Operasional Internal.

Strategi chunking (lihat README bagian "RAG Design & Data Preparation" untuk justifikasi lengkap):
- Dokumen di-parse berdasarkan struktur Markdown heading (H2 = section utama, H3 = subsection).
- Setiap H3 (atau H2 tanpa H3) menjadi satu chunk dasar. Ini dipilih karena:
    * Section dalam dokumen ini ditulis cukup "self-contained" per topik SOP,
      sehingga memecah per-H3 menjaga konteks semantik tetap utuh tanpa kehilangan detail SOP.
    * Menghindari chunk fixed-size yang bisa memotong kalimat/aturan di tengah,
      yang untuk dokumen kebijakan berisiko tinggi (angka SLA, syarat, threshold bisa terpotong).
- Section "FAQ Operasional" mendapat perlakuan khusus: setiap pasangan T:/J: menjadi
  SATU chunk tersendiri (bukan digabung per sub-kategori FAQ), karena setiap Q&A sudah
  merupakan unit jawaban lengkap dan ini pola pertanyaan paling mirip dengan query user asli.
- Section "Riwayat Perubahan dan Arsip Kebijakan" mendapat perlakuan khusus PALING PENTING:
  subsection "Arsip Kebijakan v1.4 — NONAKTIF" di-override metadatanya menjadi
  is_active=False, doc_version="1.4", walaupun ia berada di dalam file v2.0 yang sama.
  Tanpa override ini, chunk arsip akan salah dianggap sebagai ketentuan yang berlaku.
- Chunk yang tetap lebih panjang dari MAX_CHUNK_CHARS displit lebih lanjut per paragraf,
  dengan overlap 1 paragraf agar konteks antar-sub-chunk tidak putus total.
- Setiap chunk membawa metadata: doc_id, doc_title, doc_version, is_active, effective_date,
  effective_until (jika ada), section_title, subsection_title, chunk_id, chunk_type.
"""

import json
import re
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path

MAX_CHUNK_CHARS = 1800  # ~450-500 token perkiraan kasar; cukup besar utk 1 subsection SOP,
                         # cukup kecil utk tetap presisi saat masuk context window LLM.
OVERLAP_PARAGRAPHS = 1

ARCHIVE_SECTION_TITLE = "Riwayat Perubahan dan Arsip Kebijakan"
ARCHIVE_SUBSECTION_MARKER = "v1.4"  # subsection judulnya mengandung "v1.4" -> dianggap arsip nonaktif
FAQ_SECTION_TITLE = "FAQ Operasional"


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    doc_version: str
    is_active: bool
    effective_date: str
    effective_until: str | None
    section_title: str
    subsection_title: str | None
    chunk_type: str  # "narrative" | "faq" | "table"
    text: str
    char_count: int = field(init=False)

    def __post_init__(self):
        self.char_count = len(self.text)


def parse_frontmatter(raw_text: str) -> tuple[dict, str]:
    """Parse YAML-like frontmatter delimited by '---' at top of file (avoid extra yaml dep)."""
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", raw_text, re.DOTALL)
    if not match:
        return {}, raw_text
    fm_block, body = match.groups()
    meta = {}
    for line in fm_block.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip().strip('"')
        if value.lower() in ("true", "false"):
            value = value.lower() == "true"
        meta[key] = value
    return meta, body


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split body into (h2_title, h2_content) tuples based on '## ' headings."""
    parts = re.split(r"\n(?=## )", body)
    sections = []
    for part in parts:
        part = part.strip()
        if not part.startswith("## "):
            continue  # skip content before first H2 (title/H1 already handled)
        lines = part.splitlines()
        title = lines[0][3:].strip()
        content = "\n".join(lines[1:]).strip()
        sections.append((title, content))
    return sections


def split_subsections(section_content: str) -> list[tuple[str | None, str]]:
    """Split a H2 section's content into (h3_title_or_None, h3_content) tuples."""
    if not re.search(r"\n### ", "\n" + section_content):
        return [(None, section_content)]
    parts = re.split(r"\n(?=### )", "\n" + section_content)
    subsections = []
    leading = parts[0].strip()
    if leading:
        subsections.append((None, leading))
    for part in parts[1:]:
        part = part.strip()
        if not part.startswith("### "):
            continue
        lines = part.splitlines()
        title = lines[0][4:].strip()
        content = "\n".join(lines[1:]).strip()
        subsections.append((title, content))
    return subsections


def split_faq_pairs(faq_content: str) -> list[tuple[str, str]]:
    """
    Split FAQ content into individual (question, answer_block) pairs.
    FAQ content already comes pre-split by H3 category; this operates within one category's text,
    splitting on '**T:' markers.
    """
    pairs = []
    blocks = re.split(r"(?=\*\*T:)", faq_content)
    for block in blocks:
        block = block.strip()
        if not block.startswith("**T:"):
            continue
        # question = text between **T: and the closing **, answer = rest
        q_match = re.match(r"\*\*T:\s*(.*?)\*\*\s*(.*)", block, re.DOTALL)
        if not q_match:
            continue
        question, answer = q_match.groups()
        answer = re.sub(r"^J:\s*", "", answer.strip())
        pairs.append((question.strip(), answer.strip()))
    return pairs


def chunk_by_paragraphs_with_overlap(text: str, max_chars: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return [text] if text.strip() else []
    chunks = []
    current: list[str] = []
    current_len = 0
    i = 0
    while i < len(paragraphs):
        p = paragraphs[i]
        if current_len + len(p) > max_chars and current:
            chunks.append("\n\n".join(current))
            # start next chunk with overlap
            current = current[-overlap:] if overlap else []
            current_len = sum(len(c) for c in current)
        current.append(p)
        current_len += len(p)
        i += 1
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def build_chunks(doc_path: Path) -> list[Chunk]:
    raw = doc_path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)

    doc_id = meta.get("doc_id", "UNKNOWN")
    doc_title = meta.get("doc_title", "UNKNOWN")
    doc_version = meta.get("doc_version", "UNKNOWN")
    is_active = bool(meta.get("is_active", True))
    effective_date = meta.get("effective_date", "")

    chunks: list[Chunk] = []
    sections = split_sections(body)

    for section_title, section_content in sections:
        is_archive_section = section_title.strip() == ARCHIVE_SECTION_TITLE
        subsections = split_subsections(section_content)

        for sub_title, sub_content in subsections:
            if not sub_content.strip():
                continue

            # --- default metadata (inherit from doc frontmatter) ---
            chunk_version = doc_version
            chunk_active = is_active
            chunk_eff_date = effective_date
            chunk_eff_until = None

            # --- override for archived v1.4 subsection ---
            if is_archive_section and sub_title and ARCHIVE_SUBSECTION_MARKER in sub_title:
                chunk_version = "1.4"
                chunk_active = False
                chunk_eff_date = "2025-01-01"
                chunk_eff_until = "2026-06-30"

            # --- special handling: FAQ section -> one chunk per Q&A pair ---
            if section_title.strip() == FAQ_SECTION_TITLE:
                pairs = split_faq_pairs(sub_content)
                if pairs:
                    for question, answer in pairs:
                        text = f"Kategori FAQ: {sub_title or section_title}\nT: {question}\nJ: {answer}"
                        chunks.append(Chunk(
                            chunk_id=str(uuid.uuid4())[:8],
                            doc_id=doc_id, doc_title=doc_title,
                            doc_version=chunk_version, is_active=chunk_active,
                            effective_date=chunk_eff_date, effective_until=chunk_eff_until,
                            section_title=section_title, subsection_title=sub_title,
                            chunk_type="faq", text=text,
                        ))
                    continue  # done with this subsection

            # --- special handling: table-bearing subsections -> keep table atomic ---
            if "|" in sub_content and sub_content.count("\n|") > 2:
                chunk_type = "table"
            else:
                chunk_type = "narrative"

            sub_full_text = f"# {section_title}" + (f" > {sub_title}" if sub_title else "") + f"\n\n{sub_content}"

            if len(sub_full_text) <= MAX_CHUNK_CHARS or chunk_type == "table":
                chunks.append(Chunk(
                    chunk_id=str(uuid.uuid4())[:8],
                    doc_id=doc_id, doc_title=doc_title,
                    doc_version=chunk_version, is_active=chunk_active,
                    effective_date=chunk_eff_date, effective_until=chunk_eff_until,
                    section_title=section_title, subsection_title=sub_title,
                    chunk_type=chunk_type, text=sub_full_text,
                ))
            else:
                sub_chunks = chunk_by_paragraphs_with_overlap(sub_content, MAX_CHUNK_CHARS, OVERLAP_PARAGRAPHS)
                for idx, sc in enumerate(sub_chunks):
                    header = f"# {section_title}" + (f" > {sub_title}" if sub_title else "")
                    text = f"{header} (bagian {idx + 1}/{len(sub_chunks)})\n\n{sc}"
                    chunks.append(Chunk(
                        chunk_id=str(uuid.uuid4())[:8],
                        doc_id=doc_id, doc_title=doc_title,
                        doc_version=chunk_version, is_active=chunk_active,
                        effective_date=chunk_eff_date, effective_until=chunk_eff_until,
                        section_title=section_title, subsection_title=sub_title,
                        chunk_type="narrative", text=text,
                    ))

    return chunks


def main():
    doc_path = Path(__file__).resolve().parents[2] / "data" / "raw_docs" / "nusantaracare_panduan_operasional_internal_v2.md"
    out_path = Path(__file__).resolve().parents[2] / "data" / "chunks.jsonl"

    chunks = build_chunks(doc_path)
    with out_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    active_count = sum(1 for c in chunks if c.is_active)
    inactive_count = len(chunks) - active_count
    faq_count = sum(1 for c in chunks if c.chunk_type == "faq")
    table_count = sum(1 for c in chunks if c.chunk_type == "table")

    print(f"Total chunks: {len(chunks)}")
    print(f"  - active (v2.0):   {active_count}")
    print(f"  - inactive (v1.4): {inactive_count}")
    print(f"  - faq chunks:      {faq_count}")
    print(f"  - table chunks:    {table_count}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
