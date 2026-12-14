"""Tests for citation extraction and verification."""

from src.retrieval.citations import (
    Citation,
    extract_citations,
    format_sources,
    verify_citations,
)
from src.retrieval.engine import RetrievedNode


def _make_node(rfc: int, section: str, title: str = "Test", text: str = "content") -> RetrievedNode:
    return RetrievedNode(
        id=f"rfc_{rfc}_sec_{section}_chunk_0",
        text=text,
        rfc_number=rfc,
        rfc_title=f"RFC {rfc}",
        section_number=section,
        section_title=title,
        is_obsolete=False,
        obsoleted_by=[],
        score=0.9,
    )


class TestFormatSources:
    def test_basic_formatting(self):
        nodes = [_make_node(9110, "9.3.1", "GET", "The GET method requests...")]
        xml = format_sources(nodes)
        assert '<source id="1"' in xml
        assert 'rfc="RFC 9110"' in xml
        assert 'section="9.3.1"' in xml
        assert 'title="GET"' in xml
        assert "The GET method requests..." in xml

    def test_multiple_sources(self):
        nodes = [
            _make_node(9110, "9.3.1", "GET"),
            _make_node(6749, "1.3", "Authorization Grant"),
        ]
        xml = format_sources(nodes)
        assert '<source id="1"' in xml
        assert '<source id="2"' in xml
        assert 'rfc="RFC 6749"' in xml


class TestExtractCitations:
    def test_single_citation(self):
        text = "The GET method is safe [RFC 9110, Sec 9.3.1]."
        citations = extract_citations(text)
        assert len(citations) == 1
        assert citations[0].rfc_number == 9110
        assert citations[0].section == "9.3.1"

    def test_multiple_citations(self):
        text = (
            "OAuth 2.0 [RFC 6749, Sec 1.3] defines authorization grants. "
            "DPoP [RFC 9449, Sec 4.2] adds proof of possession."
        )
        citations = extract_citations(text)
        assert len(citations) == 2
        assert citations[0].rfc_number == 6749
        assert citations[1].rfc_number == 9449

    def test_no_citations(self):
        text = "This is a plain answer without any citations."
        citations = extract_citations(text)
        assert len(citations) == 0

    def test_citation_with_appendix_section(self):
        text = "See the example [RFC 9110, Sec B.1]."
        citations = extract_citations(text)
        assert len(citations) == 1
        assert citations[0].section == "B.1"

    def test_citation_formats(self):
        text = "Method [RFC 9110, Sec 9.3.1] and [RFC 6749, Sec 4.1.2.1]."
        citations = extract_citations(text)
        assert len(citations) == 2
        assert citations[0].section == "9.3.1"
        assert citations[1].section == "4.1.2.1"

    def test_trailing_dot_stripped(self):
        text = "See [RFC 9110, Sec 9.3.1.]."
        citations = extract_citations(text)
        assert len(citations) == 1
        assert citations[0].section == "9.3.1"


class TestVerifyCitations:
    def test_all_verified(self):
        nodes = [_make_node(9110, "9.3.1"), _make_node(6749, "1.3")]
        citations = [
            Citation(rfc_number=9110, section="9.3.1"),
            Citation(rfc_number=6749, section="1.3"),
        ]
        verified, unverified = verify_citations(citations, nodes)
        assert all(c.verified for c in verified)
        assert len(unverified) == 0

    def test_unverified_citation(self):
        nodes = [_make_node(9110, "9.3.1")]
        citations = [
            Citation(rfc_number=9110, section="9.3.1"),
            Citation(rfc_number=9999, section="1.1"),
        ]
        verified, unverified = verify_citations(citations, nodes)
        assert verified[0].verified is True
        assert verified[1].verified is False
        assert len(unverified) == 1
        assert "[RFC 9999, Sec 1.1]" in unverified[0]

    def test_empty_sources(self):
        citations = [Citation(rfc_number=9110, section="9.3.1")]
        verified, unverified = verify_citations(citations, [])
        assert verified[0].verified is False
        assert len(unverified) == 1

    def test_no_citations(self):
        nodes = [_make_node(9110, "9.3.1")]
        verified, unverified = verify_citations([], nodes)
        assert len(verified) == 0
        assert len(unverified) == 0
