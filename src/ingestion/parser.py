"""Structure-aware RFC parser: metadata extraction, section splitting, and chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import tiktoken


@dataclass
class RFCMetadata:
    rfc_number: int
    title: str
    category: str = ""
    obsoletes: list[int] = field(default_factory=list)
    updates: list[int] = field(default_factory=list)
    is_obsolete: bool = False
    obsoleted_by: list[int] = field(default_factory=list)


@dataclass
class RFCSection:
    rfc_number: int
    rfc_title: str
    section_number: str
    section_title: str
    text: str
    is_obsolete: bool = False
    obsoleted_by: list[int] = field(default_factory=list)


@dataclass
class RFCChunk:
    rfc_number: int
    rfc_title: str
    section_number: str
    section_title: str
    text: str
    chunk_index: int
    is_obsolete: bool = False
    obsoleted_by: list[int] = field(default_factory=list)

    @property
    def node_id(self) -> str:
        return f"rfc_{self.rfc_number}_sec_{self.section_number}_chunk_{self.chunk_index}"


_TOKENIZER = tiktoken.get_encoding("cl100k_base")

_PAGE_BREAK_RE = re.compile(
    r"\n*\S.*\[Page \d+\]\s*\n?\f?\n*(?:RFC \d+.*\n+)?",
    re.MULTILINE,
)

_HEADER_END_RE = re.compile(r"^ISSN:\s", re.MULTILINE)

_SECTION_HEADER_RE = re.compile(
    r"^((?:[A-Z]\.)?(?:\d+\.)+)\s{2,}(\S.*?)$",
    re.MULTILINE,
)

_ASCII_ART_RE = re.compile(r"[+|][-=+]{3,}[+|]|[-<>=]{2,}>|<[-=]{2,}|[|+][\s]{2,}[|+]")


def _strip_page_breaks(text: str) -> str:
    """Remove RFC page footers/headers (form-feeds, [Page N], and per-page headers)."""
    text = _PAGE_BREAK_RE.sub("\n\n", text)
    text = text.replace("\f", "")
    return text


def _extract_numbers(text: str) -> list[int]:
    """Pull all integers from a comma-separated string."""
    return [int(n) for n in re.findall(r"\d+", text)]


def _truncate_right_column(line: str) -> str:
    """Strip right-aligned author/affiliation text from header lines.

    RFC headers use a two-column layout: metadata on the left, author info
    right-aligned with a large whitespace gap (typically 10+ spaces).
    """
    stripped = line.strip()
    # Find the last gap of 10+ spaces within the stripped line
    m = re.search(r"\S(\s{10,})\S", stripped)
    if m:
        return stripped[: m.start() + 1].strip()
    return stripped


def parse_metadata(text: str) -> RFCMetadata:
    """Extract RFC metadata from the header block."""
    rfc_number = 0
    title = ""
    category = ""
    obsoletes_raw = ""
    updates_raw = ""

    lines = text.split("\n")

    # Find header block end (blank line after ISSN or after the initial header cluster)
    header_end_idx = 0
    found_rfc_line = False
    for i, line in enumerate(lines[:50]):
        if "Request for Comments:" in line:
            found_rfc_line = True
            m = re.search(r"Request for Comments:\s*(\d+)", line)
            if m:
                rfc_number = int(m.group(1))
        if found_rfc_line and line.strip() == "" and i > 5:
            header_end_idx = i
            break

    # Multi-pass over header lines to extract metadata with continuation
    collecting = None
    for i, line in enumerate(lines[:header_end_idx + 1]):
        if "Obsoletes:" in line:
            obsoletes_raw = _truncate_right_column(line.split("Obsoletes:", 1)[1])
            collecting = "obsoletes"
            continue
        if "Updates:" in line:
            updates_raw = _truncate_right_column(line.split("Updates:", 1)[1])
            collecting = "updates"
            continue
        if "Category:" in line:
            category = _truncate_right_column(line.split("Category:", 1)[1])
            collecting = None
            continue
        if any(kw in line for kw in ["Request for Comments:", "STD:", "BCP:", "ISSN:", "Internet Engineering", "Network Working"]):
            collecting = None
            continue
        # Continuation line: starts with whitespace, part of prev multi-line field
        if collecting and line.startswith("           "):
            extra = _truncate_right_column(line)
            if collecting == "obsoletes":
                obsoletes_raw += ", " + extra
            elif collecting == "updates":
                updates_raw += ", " + extra
            continue
        if line.strip():
            collecting = None

    # Find title: first non-empty line between header end and Abstract/Status
    for i in range(header_end_idx, min(header_end_idx + 20, len(lines))):
        stripped = lines[i].strip()
        if stripped in ("Abstract", "Status of This Memo", "Status of this Memo"):
            break
        if stripped and len(stripped) > 3:
            title = stripped
            break

    return RFCMetadata(
        rfc_number=rfc_number,
        title=title,
        category=category,
        obsoletes=_extract_numbers(obsoletes_raw),
        updates=_extract_numbers(updates_raw),
    )


def resolve_obsoletions(metadata_list: list[RFCMetadata]) -> None:
    """Compute reverse obsolete/obsoleted_by mappings across all parsed RFCs."""
    by_number: dict[int, RFCMetadata] = {m.rfc_number: m for m in metadata_list}
    for meta in metadata_list:
        for obs_num in meta.obsoletes:
            if obs_num in by_number:
                by_number[obs_num].is_obsolete = True
                if meta.rfc_number not in by_number[obs_num].obsoleted_by:
                    by_number[obs_num].obsoleted_by.append(meta.rfc_number)


def _find_body_start(text: str) -> int:
    """Find where the RFC body starts (after Table of Contents, or after Abstract)."""
    # Look for end of Table of Contents
    toc_patterns = [
        re.compile(r"^Table of Contents\s*$", re.MULTILINE),
    ]
    for pat in toc_patterns:
        m = pat.search(text)
        if m:
            # Find the next section header after ToC
            rest = text[m.end():]
            sec_m = _SECTION_HEADER_RE.search(rest)
            if sec_m:
                return m.end() + sec_m.start()

    # Fallback: find first section header
    sec_m = _SECTION_HEADER_RE.search(text)
    if sec_m:
        return sec_m.start()
    return 0


def split_sections(text: str, metadata: RFCMetadata) -> list[RFCSection]:
    """Split RFC text into sections based on numbered headers."""
    cleaned = _strip_page_breaks(text)
    body_start = _find_body_start(cleaned)
    body = cleaned[body_start:]

    headers = list(_SECTION_HEADER_RE.finditer(body))
    if not headers:
        return [
            RFCSection(
                rfc_number=metadata.rfc_number,
                rfc_title=metadata.title,
                section_number="0",
                section_title="Full Document",
                text=body.strip(),
                is_obsolete=metadata.is_obsolete,
                obsoleted_by=list(metadata.obsoleted_by),
            )
        ]

    sections: list[RFCSection] = []
    for i, match in enumerate(headers):
        sec_num = match.group(1).rstrip(".")
        sec_title = match.group(2).strip()
        start = match.start()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(body)
        sec_text = body[start:end].strip()

        sections.append(
            RFCSection(
                rfc_number=metadata.rfc_number,
                rfc_title=metadata.title,
                section_number=sec_num,
                section_title=sec_title,
                text=sec_text,
                is_obsolete=metadata.is_obsolete,
                obsoleted_by=list(metadata.obsoleted_by),
            )
        )

    return sections


def _is_inside_ascii_art(text: str, pos: int) -> bool:
    """Check if a position is inside an ASCII art block."""
    # Look backward and forward for art indicators
    window_start = max(0, pos - 200)
    window_end = min(len(text), pos + 200)
    window = text[window_start:window_end]
    return bool(_ASCII_ART_RE.search(window))


def _count_tokens(text: str) -> int:
    return len(_TOKENIZER.encode(text, disallowed_special=()))


def chunk_section(section: RFCSection, max_tokens: int = 1500) -> list[RFCChunk]:
    """Split a section into chunks, respecting token limits and ASCII art boundaries."""
    text = section.text
    token_count = _count_tokens(text)

    if token_count <= max_tokens:
        return [
            RFCChunk(
                rfc_number=section.rfc_number,
                rfc_title=section.rfc_title,
                section_number=section.section_number,
                section_title=section.section_title,
                text=text,
                chunk_index=0,
                is_obsolete=section.is_obsolete,
                obsoleted_by=list(section.obsoleted_by),
            )
        ]

    # Split on double-newlines, never inside ASCII art
    paragraphs = re.split(r"\n\n+", text)

    chunks: list[RFCChunk] = []
    current_parts: list[str] = []
    current_tokens = 0

    for para in paragraphs:
        para_tokens = _count_tokens(para)

        if current_tokens + para_tokens > max_tokens and current_parts:
            # Check if splitting here would break ASCII art
            joined = "\n\n".join(current_parts)
            if _ASCII_ART_RE.search(para) and _ASCII_ART_RE.search(current_parts[-1] if current_parts else ""):
                current_parts.append(para)
                current_tokens += para_tokens
                continue

            chunks.append(
                RFCChunk(
                    rfc_number=section.rfc_number,
                    rfc_title=section.rfc_title,
                    section_number=section.section_number,
                    section_title=section.section_title,
                    text=joined,
                    chunk_index=len(chunks),
                    is_obsolete=section.is_obsolete,
                    obsoleted_by=list(section.obsoleted_by),
                )
            )
            current_parts = [para]
            current_tokens = para_tokens
        else:
            current_parts.append(para)
            current_tokens += para_tokens

    if current_parts:
        chunks.append(
            RFCChunk(
                rfc_number=section.rfc_number,
                rfc_title=section.rfc_title,
                section_number=section.section_number,
                section_title=section.section_title,
                text="\n\n".join(current_parts),
                chunk_index=len(chunks),
                is_obsolete=section.is_obsolete,
                obsoleted_by=list(section.obsoleted_by),
            )
        )

    return chunks


def parse_rfc_file(path: Path) -> tuple[RFCMetadata, list[RFCChunk]]:
    """Parse a single RFC file into metadata and chunks."""
    text = path.read_text(encoding="utf-8", errors="replace")
    metadata = parse_metadata(text)
    sections = split_sections(text, metadata)

    all_chunks: list[RFCChunk] = []
    for section in sections:
        all_chunks.extend(chunk_section(section))

    return metadata, all_chunks


def parse_all_rfcs(
    rfc_dir: Path, max_tokens: int = 1500
) -> tuple[list[RFCMetadata], list[RFCChunk]]:
    """Parse all RFC files in a directory, resolve obsoletion links, and chunk."""
    rfc_files = sorted(rfc_dir.glob("rfc*.txt"))
    if not rfc_files:
        raise FileNotFoundError(f"No RFC files found in {rfc_dir}")

    all_metadata: list[RFCMetadata] = []
    file_texts: list[tuple[Path, str]] = []

    for path in rfc_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        meta = parse_metadata(text)
        all_metadata.append(meta)
        file_texts.append((path, text))

    resolve_obsoletions(all_metadata)

    meta_by_num = {m.rfc_number: m for m in all_metadata}
    all_chunks: list[RFCChunk] = []

    for path, text in file_texts:
        meta = meta_by_num.get(int(re.search(r"\d+", path.stem).group()))
        if meta is None:
            continue
        sections = split_sections(text, meta)
        for section in sections:
            all_chunks.extend(chunk_section(section, max_tokens))

    return all_metadata, all_chunks
