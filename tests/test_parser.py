"""Tests for RFC parser: metadata extraction, obsoletion linking, and chunking."""

from pathlib import Path

import pytest

from src.ingestion.parser import (
    RFCChunk,
    RFCMetadata,
    chunk_section,
    parse_all_rfcs,
    parse_metadata,
    parse_rfc_file,
    resolve_obsoletions,
    split_sections,
)

RFC_DIR = Path(__file__).resolve().parent.parent / "data" / "rfcs"


@pytest.fixture
def rfc9110_text():
    return (RFC_DIR / "rfc9110.txt").read_text(encoding="utf-8")


@pytest.fixture
def rfc7230_text():
    return (RFC_DIR / "rfc7230.txt").read_text(encoding="utf-8")


@pytest.fixture
def rfc6749_text():
    return (RFC_DIR / "rfc6749.txt").read_text(encoding="utf-8")


@pytest.fixture
def rfc1945_text():
    return (RFC_DIR / "rfc1945.txt").read_text(encoding="utf-8")


class TestMetadataExtraction:
    def test_rfc9110_modern_format(self, rfc9110_text):
        meta = parse_metadata(rfc9110_text)
        assert meta.rfc_number == 9110
        assert meta.title == "HTTP Semantics"
        assert "Standards Track" in meta.category
        assert set(meta.obsoletes) == {2818, 7230, 7231, 7232, 7233, 7235, 7538, 7615, 7694}
        assert meta.updates == [3864]

    def test_rfc7230_older_ietf(self, rfc7230_text):
        meta = parse_metadata(rfc7230_text)
        assert meta.rfc_number == 7230
        assert "HTTP/1.1" in meta.title or "Message Syntax" in meta.title
        assert set(meta.obsoletes) == {2145, 2616}
        assert set(meta.updates) == {2817, 2818}

    def test_rfc6749_single_obsoletes(self, rfc6749_text):
        meta = parse_metadata(rfc6749_text)
        assert meta.rfc_number == 6749
        assert "OAuth" in meta.title
        assert meta.obsoletes == [5849]

    def test_rfc1945_no_obsoletes(self, rfc1945_text):
        meta = parse_metadata(rfc1945_text)
        assert meta.rfc_number == 1945
        assert "HTTP" in meta.title
        assert meta.obsoletes == []
        assert meta.updates == []
        assert "Informational" in meta.category


class TestObsoletionResolution:
    def test_cross_reference(self):
        m9110 = RFCMetadata(rfc_number=9110, title="HTTP Semantics", obsoletes=[7230, 7231])
        m7230 = RFCMetadata(rfc_number=7230, title="HTTP/1.1 Message Syntax")
        m7231 = RFCMetadata(rfc_number=7231, title="HTTP/1.1 Semantics")
        m6749 = RFCMetadata(rfc_number=6749, title="OAuth 2.0")

        resolve_obsoletions([m9110, m7230, m7231, m6749])

        assert m7230.is_obsolete is True
        assert m7230.obsoleted_by == [9110]
        assert m7231.is_obsolete is True
        assert m7231.obsoleted_by == [9110]
        assert m6749.is_obsolete is False
        assert m9110.is_obsolete is False

    def test_idempotent(self):
        m9110 = RFCMetadata(rfc_number=9110, title="HTTP", obsoletes=[7230])
        m7230 = RFCMetadata(rfc_number=7230, title="HTTP/1.1")
        all_meta = [m9110, m7230]
        resolve_obsoletions(all_meta)
        resolve_obsoletions(all_meta)
        assert m7230.obsoleted_by == [9110]  # not duplicated


class TestSectionSplitting:
    def test_rfc9110_has_sections(self, rfc9110_text):
        meta = parse_metadata(rfc9110_text)
        sections = split_sections(rfc9110_text, meta)
        assert len(sections) > 10
        sec_nums = [s.section_number for s in sections]
        assert "1" in sec_nums
        assert "1.1" in sec_nums

    def test_rfc6749_has_sections(self, rfc6749_text):
        meta = parse_metadata(rfc6749_text)
        sections = split_sections(rfc6749_text, meta)
        assert len(sections) > 5
        sec_nums = [s.section_number for s in sections]
        assert "1" in sec_nums

    def test_section_metadata(self, rfc9110_text):
        meta = parse_metadata(rfc9110_text)
        sections = split_sections(rfc9110_text, meta)
        for sec in sections:
            assert sec.rfc_number == 9110
            assert sec.rfc_title == "HTTP Semantics"


class TestChunking:
    def test_small_section_single_chunk(self):
        section = type(
            "Section", (), {
                "rfc_number": 9999,
                "rfc_title": "Test",
                "section_number": "1",
                "section_title": "Intro",
                "text": "Short text.",
                "is_obsolete": False,
                "obsoleted_by": [],
            }
        )()
        # Use the dataclass directly
        from src.ingestion.parser import RFCSection
        sec = RFCSection(
            rfc_number=9999,
            rfc_title="Test",
            section_number="1",
            section_title="Intro",
            text="Short text.",
        )
        chunks = chunk_section(sec, max_tokens=1500)
        assert len(chunks) == 1
        assert chunks[0].chunk_index == 0
        assert chunks[0].node_id == "rfc_9999_sec_1_chunk_0"

    def test_ascii_art_preserved(self, rfc6749_text):
        meta = parse_metadata(rfc6749_text)
        sections = split_sections(rfc6749_text, meta)
        # Section 1.2 has the Protocol Flow diagram
        flow_sections = [s for s in sections if s.section_number == "1.2"]
        if flow_sections:
            chunks = chunk_section(flow_sections[0])
            full_text = " ".join(c.text for c in chunks)
            assert "+--------+" in full_text or "+---" in full_text


class TestFullPipeline:
    def test_parse_single_file(self):
        path = RFC_DIR / "rfc9110.txt"
        if not path.exists():
            pytest.skip("RFC files not downloaded")
        meta, chunks = parse_rfc_file(path)
        assert meta.rfc_number == 9110
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.rfc_number == 9110
            assert chunk.node_id.startswith("rfc_9110_sec_")

    def test_parse_all_rfcs_obsoletion(self):
        if not RFC_DIR.exists() or not list(RFC_DIR.glob("rfc*.txt")):
            pytest.skip("RFC files not downloaded")
        all_meta, all_chunks = parse_all_rfcs(RFC_DIR)
        assert len(all_meta) == 65
        assert len(all_chunks) > 100

        meta_by_num = {m.rfc_number: m for m in all_meta}
        # RFC 7230 should be marked obsolete by 9110
        assert meta_by_num[7230].is_obsolete is True
        assert 9110 in meta_by_num[7230].obsoleted_by
        # RFC 9110 should not be obsolete
        assert meta_by_num[9110].is_obsolete is False

        # Chunks should carry obsolete flags
        rfc7230_chunks = [c for c in all_chunks if c.rfc_number == 7230]
        assert all(c.is_obsolete for c in rfc7230_chunks)
