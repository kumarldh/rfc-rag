"""Citation formatting, LLM generation, and programmatic citation verification."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.config import Settings, get_settings
from src.providers.base import BaseLLM
from src.providers.factory import create_llm
from src.retrieval.engine import RetrievedNode

SYSTEM_PROMPT = """You are a precise technical assistant that answers questions about IETF RFCs.

RULES:
1. Answer ONLY using information from the <source> blocks provided below.
2. After every factual claim, cite the source as [RFC XXXX, Sec Y.Z].
3. Use normative RFC language accurately: MUST, SHOULD, MAY, etc.
4. If the provided sources do not contain enough information to answer, respond:
   "I cannot verify this from the indexed RFC documents."
5. Never invent information not present in the sources.
6. When multiple RFCs cover the same topic, prefer the non-obsoleted version."""


def format_sources(nodes: list[RetrievedNode]) -> str:
    """Format retrieved nodes as XML source blocks for the LLM."""
    parts = []
    for i, node in enumerate(nodes, 1):
        parts.append(
            f'<source id="{i}" rfc="RFC {node.rfc_number}" '
            f'section="{node.section_number}" title="{node.section_title}">\n'
            f"{node.text}\n"
            f"</source>"
        )
    return "\n\n".join(parts)


_CITATION_RE = re.compile(r"\[RFC\s*(\d+),\s*Sec\s*([\d\.A-Za-z]+)\]")


@dataclass
class Citation:
    rfc_number: int
    section: str
    verified: bool = False


@dataclass
class QueryResult:
    query: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    unverified_citations: list[str] = field(default_factory=list)
    sources: list[RetrievedNode] = field(default_factory=list)


def extract_citations(text: str) -> list[Citation]:
    """Parse all [RFC XXXX, Sec Y.Z] citations from LLM output."""
    citations = []
    for match in _CITATION_RE.finditer(text):
        citations.append(
            Citation(
                rfc_number=int(match.group(1)),
                section=match.group(2).rstrip("."),
            )
        )
    return citations


def verify_citations(
    citations: list[Citation], sources: list[RetrievedNode]
) -> tuple[list[Citation], list[str]]:
    """Cross-reference citations against retrieved source nodes.

    Returns (all_citations_with_verified_flag, list_of_unverified_citation_strings).
    """
    source_keys = set()
    for node in sources:
        source_keys.add((node.rfc_number, node.section_number))

    unverified = []
    for cit in citations:
        if (cit.rfc_number, cit.section) in source_keys:
            cit.verified = True
        else:
            cit.verified = False
            unverified.append(f"[RFC {cit.rfc_number}, Sec {cit.section}]")

    return citations, unverified


def query_with_citations(
    query: str,
    nodes: list[RetrievedNode],
    settings: Settings | None = None,
) -> QueryResult:
    """Generate an answer with citations and verify them."""
    s = settings or get_settings()
    llm = create_llm(s)

    sources_xml = format_sources(nodes)
    prompt = f"{sources_xml}\n\nQuestion: {query}"
    answer = llm.complete(prompt, system_prompt=SYSTEM_PROMPT)
    citations = extract_citations(answer)
    citations, unverified = verify_citations(citations, nodes)

    return QueryResult(
        query=query,
        answer=answer,
        citations=citations,
        unverified_citations=unverified,
        sources=nodes,
    )
