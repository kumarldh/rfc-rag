"""Generate a golden QA evaluation dataset from parsed RFC chunks.

Requires a working LLM provider (local Ollama or Bedrock) to generate
questions from sampled sections. Can also be run with --manual to create
a hand-curated dataset without an LLM.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.config import Settings, get_settings
from src.ingestion.parser import RFCChunk, RFCMetadata, parse_all_rfcs
from src.providers.factory import create_llm

logger = logging.getLogger(__name__)

SINGLE_HOP_PROMPT = """You are generating evaluation questions for an RFC retrieval system.

Given this excerpt from {rfc_title} (RFC {rfc_number}, Section {section_number}: {section_title}):

<text>
{text}
</text>

Generate a single factual question whose answer is FULLY contained in the text above.
Also provide the ground truth answer (1-3 sentences, using exact RFC terminology).

Respond in JSON format only:
{{"question": "...", "ground_truth_answer": "..."}}"""

MULTI_HOP_PROMPT = """You are generating evaluation questions for an RFC retrieval system.

Given these two excerpts:

Source 1 — {rfc_title_1} (RFC {rfc_number_1}, Section {section_number_1}):
<text>{text_1}</text>

Source 2 — {rfc_title_2} (RFC {rfc_number_2}, Section {section_number_2}):
<text>{text_2}</text>

Generate a question that requires information from BOTH sources to answer correctly.
Also provide the ground truth answer (2-4 sentences).

Respond in JSON format only:
{{"question": "...", "ground_truth_answer": "..."}}"""

DEPRECATION_PROMPT = """You are generating evaluation questions for an RFC retrieval system that filters obsolete RFCs.

RFC {old_rfc} has been obsoleted by RFC {new_rfc}.
The question should be about a topic covered in both RFCs, but the correct answer
should come from RFC {new_rfc} (the current version).

Topic from RFC {new_rfc}, Section {section_number}: {section_title}:
<text>{text}</text>

Generate a question that tests whether the system returns the CURRENT RFC, not the obsoleted one.
Also provide the ground truth answer citing the current RFC.

Respond in JSON format only:
{{"question": "...", "ground_truth_answer": "..."}}"""


@dataclass
class EvalItem:
    question: str
    ground_truth_answer: str
    expected_rfc: int
    expected_section: str
    query_type: str  # "single_hop", "multi_hop", "deprecation_trap"


def _parse_llm_json(response: str) -> dict:
    response = response.strip()
    if response.startswith("```"):
        lines = response.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        response = "\n".join(lines)
    return json.loads(response)


def _sample_chunks(
    chunks: list[RFCChunk],
    metadata: list[RFCMetadata],
    n: int,
    exclude_obsolete: bool = True,
) -> list[RFCChunk]:
    active_rfcs = {m.rfc_number for m in metadata if not m.is_obsolete} if exclude_obsolete else {m.rfc_number for m in metadata}
    eligible = [c for c in chunks if c.rfc_number in active_rfcs and len(c.text) > 200]
    return random.sample(eligible, min(n, len(eligible)))


def generate_single_hop(
    chunks: list[RFCChunk],
    metadata: list[RFCMetadata],
    llm,
    n: int = 25,
) -> list[EvalItem]:
    items = []
    sampled = _sample_chunks(chunks, metadata, n)
    for chunk in sampled:
        prompt = SINGLE_HOP_PROMPT.format(
            rfc_title=chunk.rfc_title,
            rfc_number=chunk.rfc_number,
            section_number=chunk.section_number,
            section_title=chunk.section_title,
            text=chunk.text[:2000],
        )
        try:
            resp = llm.complete(prompt)
            parsed = _parse_llm_json(resp)
            items.append(EvalItem(
                question=parsed["question"],
                ground_truth_answer=parsed["ground_truth_answer"],
                expected_rfc=chunk.rfc_number,
                expected_section=chunk.section_number,
                query_type="single_hop",
            ))
        except Exception as e:
            logger.warning("Failed to generate single-hop Q from RFC %d Sec %s: %s", chunk.rfc_number, chunk.section_number, e)
    return items


def generate_multi_hop(
    chunks: list[RFCChunk],
    metadata: list[RFCMetadata],
    llm,
    n: int = 10,
) -> list[EvalItem]:
    items = []
    sampled = _sample_chunks(chunks, metadata, n * 2)
    pairs = list(zip(sampled[::2], sampled[1::2]))
    for c1, c2 in pairs[:n]:
        prompt = MULTI_HOP_PROMPT.format(
            rfc_title_1=c1.rfc_title, rfc_number_1=c1.rfc_number,
            section_number_1=c1.section_number, text_1=c1.text[:1500],
            rfc_title_2=c2.rfc_title, rfc_number_2=c2.rfc_number,
            section_number_2=c2.section_number, text_2=c2.text[:1500],
        )
        try:
            resp = llm.complete(prompt)
            parsed = _parse_llm_json(resp)
            items.append(EvalItem(
                question=parsed["question"],
                ground_truth_answer=parsed["ground_truth_answer"],
                expected_rfc=c1.rfc_number,
                expected_section=c1.section_number,
                query_type="multi_hop",
            ))
        except Exception as e:
            logger.warning("Failed to generate multi-hop Q: %s", e)
    return items


def generate_deprecation_traps(
    chunks: list[RFCChunk],
    metadata: list[RFCMetadata],
    llm,
    n: int = 5,
) -> list[EvalItem]:
    items = []
    obsolete_map = {}
    for m in metadata:
        if m.is_obsolete and m.obsoleted_by:
            for new_rfc in m.obsoleted_by:
                obsolete_map[m.rfc_number] = new_rfc

    new_rfc_chunks = {}
    for c in chunks:
        if c.rfc_number in obsolete_map.values() and len(c.text) > 200:
            new_rfc_chunks.setdefault(c.rfc_number, []).append(c)

    pairs_to_use = []
    for old_rfc, new_rfc in obsolete_map.items():
        if new_rfc in new_rfc_chunks:
            pairs_to_use.append((old_rfc, new_rfc))

    random.shuffle(pairs_to_use)
    for old_rfc, new_rfc in pairs_to_use[:n]:
        chunk = random.choice(new_rfc_chunks[new_rfc])
        prompt = DEPRECATION_PROMPT.format(
            old_rfc=old_rfc, new_rfc=new_rfc,
            section_number=chunk.section_number,
            section_title=chunk.section_title,
            text=chunk.text[:2000],
        )
        try:
            resp = llm.complete(prompt)
            parsed = _parse_llm_json(resp)
            items.append(EvalItem(
                question=parsed["question"],
                ground_truth_answer=parsed["ground_truth_answer"],
                expected_rfc=new_rfc,
                expected_section=chunk.section_number,
                query_type="deprecation_trap",
            ))
        except Exception as e:
            logger.warning("Failed to generate deprecation trap Q: %s", e)
    return items


def generate_golden_dataset(settings: Settings | None = None, seed: int = 42) -> list[EvalItem]:
    s = settings or get_settings()
    random.seed(seed)

    rfc_dir = Path(s.rfc_dir)
    metadata, chunks = parse_all_rfcs(rfc_dir, max_tokens=s.chunk_max_tokens)
    llm = create_llm(s)

    logger.info("Generating 25 single-hop questions...")
    items = generate_single_hop(chunks, metadata, llm, n=25)

    logger.info("Generating 10 multi-hop questions...")
    items.extend(generate_multi_hop(chunks, metadata, llm, n=10))

    logger.info("Generating 5 deprecation trap questions...")
    items.extend(generate_deprecation_traps(chunks, metadata, llm, n=5))

    logger.info("Generated %d evaluation items total", len(items))
    return items


def save_dataset(items: list[EvalItem], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(item) for item in items]
    output_path.write_text(json.dumps(data, indent=2))
    logger.info("Saved %d items to %s", len(items), output_path)


MANUAL_DATASET: list[dict] = [
    {
        "question": "What HTTP methods are defined as safe in RFC 9110?",
        "ground_truth_answer": "GET, HEAD, OPTIONS, and TRACE are defined as safe methods.",
        "expected_rfc": 9110,
        "expected_section": "9.2.1",
        "query_type": "single_hop",
    },
    {
        "question": "What is the maximum number of redirects a client should follow according to HTTP semantics?",
        "ground_truth_answer": "RFC 9110 does not specify an exact maximum but warns that a client SHOULD detect and intervene in cyclical redirections.",
        "expected_rfc": 9110,
        "expected_section": "15.4",
        "query_type": "single_hop",
    },
    {
        "question": "What are the four roles defined in the OAuth 2.0 authorization framework?",
        "ground_truth_answer": "Resource owner, resource server, client, and authorization server.",
        "expected_rfc": 6749,
        "expected_section": "1.1",
        "query_type": "single_hop",
    },
    {
        "question": "What is the purpose of the 'alg' header parameter in a JWS?",
        "ground_truth_answer": "The 'alg' header parameter identifies the cryptographic algorithm used to secure the JWS.",
        "expected_rfc": 7515,
        "expected_section": "4.1.1",
        "query_type": "single_hop",
    },
    {
        "question": "What TLS version does RFC 8446 define?",
        "ground_truth_answer": "RFC 8446 defines TLS 1.3.",
        "expected_rfc": 8446,
        "expected_section": "1.",
        "query_type": "single_hop",
    },
    {
        "question": "What is the difference between how HTTP/1.1 (RFC 9112) and HTTP/2 (RFC 9113) handle message framing?",
        "ground_truth_answer": "HTTP/1.1 uses text-based delimiters (CRLF for headers, Content-Length or chunked transfer coding for body), while HTTP/2 uses binary frames with explicit length fields.",
        "expected_rfc": 9113,
        "expected_section": "4.",
        "query_type": "multi_hop",
    },
    {
        "question": "How do the caching rules in RFC 9111 interact with conditional requests defined in RFC 9110?",
        "ground_truth_answer": "A cache uses conditional requests (If-None-Match, If-Modified-Since from RFC 9110) to validate stored responses, allowing 304 Not Modified responses to avoid retransmitting unchanged content.",
        "expected_rfc": 9111,
        "expected_section": "4.3.1",
        "query_type": "multi_hop",
    },
    {
        "question": "How does HTTP handle message body transfer encoding?",
        "ground_truth_answer": "According to RFC 9112, HTTP/1.1 uses chunked transfer coding or Content-Length to delimit message bodies. RFC 7230 (now obsoleted by RFC 9112) previously defined this.",
        "expected_rfc": 9112,
        "expected_section": "6.",
        "query_type": "deprecation_trap",
    },
    {
        "question": "What authentication schemes are defined for HTTP?",
        "ground_truth_answer": "RFC 9110 defines the framework for HTTP authentication, superseding RFC 7235. The Authorization header field is used by clients, and WWW-Authenticate by servers.",
        "expected_rfc": 9110,
        "expected_section": "11.",
        "query_type": "deprecation_trap",
    },
    {
        "question": "What is the CONNECT method used for in HTTP?",
        "ground_truth_answer": "Per RFC 9110 Section 9.3.6, the CONNECT method requests that the recipient establish a tunnel to the destination origin server.",
        "expected_rfc": 9110,
        "expected_section": "9.3.6",
        "query_type": "single_hop",
    },
]


def generate_manual_dataset() -> list[EvalItem]:
    return [EvalItem(**item) for item in MANUAL_DATASET]


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Generate evaluation dataset")
    parser.add_argument("--manual", action="store_true", help="Use hand-curated dataset (no LLM needed)")
    parser.add_argument("--output", type=str, default=None, help="Output path (default: data/eval/golden_qa.json)")
    args = parser.parse_args()

    s = get_settings()
    out = Path(args.output) if args.output else Path(s.eval_dir) / "golden_qa.json"

    if args.manual:
        items = generate_manual_dataset()
    else:
        items = generate_golden_dataset(s)

    save_dataset(items, out)
    print(f"Saved {len(items)} evaluation items to {out}")
