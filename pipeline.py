
import re
from urllib.parse import urlparse

from langchain_core.messages import AIMessage, ToolMessage

from agents import (
    build_search_agent,
    critic_chain,
)
from tools import scrape_url


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MAX_SOURCES = 5
MIN_CONTENT_LENGTH = 800
MAX_SOURCE_CHARS = 900
MAX_CONTEXT_SNIPPETS = 3
MAX_SNIPPET_CHARS = 200
MAX_RESEARCH_CHARS = 7000
REPORT_END_MARKER = "[[END_OF_REPORT]]"
REQUIRED_REPORT_SECTIONS = (
    "Introduction",
    "Key Findings",
    "Critical Analysis",
    "Contradictory Evidence",
    "Limitations",
    "Conclusion",
    "Sources",
)


SKIP_EXTENSIONS = (
    ".pdf",
    ".doc",
    ".docx",
    ".ppt",
    ".pptx",
)

BLOCKED_PHRASES = [
    "403 forbidden",
    "access denied",
    "captcha",
    "verify you are human",
    "enable javascript",
    "robot check",
    "cloudflare",
    "request blocked",
]


# --------------------------------------------------
# URL EXTRACTION
# --------------------------------------------------

def extract_urls(text: str) -> list[str]:
    """
    Extract unique HTTP/HTTPS URLs from search results.
    """

    urls = re.findall(
        r"https?://[^\s<>\"']+",
        text
    )

    cleaned_urls = []

    for url in urls:
        url = url.rstrip(".,;:!?)]}")

        if url not in cleaned_urls:
            cleaned_urls.append(url)

    return cleaned_urls


def parse_search_candidates(search_results: str) -> list[dict]:
    candidates = []
    seen_urls = set()

    for block in re.split(r"-{4,}", search_results):
        url_match = re.search(
            r"(?im)^[ \t]*URL:[ \t]*(https?://\S+)",
            block,
        )
        urls = extract_urls(block)
        url = (
            url_match.group(1).rstrip(".,;:!?)]}")
            if url_match
            else (urls[0] if urls else "")
        )

        if not url or url in seen_urls:
            continue

        title_match = re.search(
            r"(?im)^[ \t]*Title:[ \t]*(.+?)\s*$",
            block,
        )
        snippet_match = re.search(
            r"(?ims)^[ \t]*Snippet:[ \t]*(.*)\Z",
            block,
        )

        candidates.append({
            "source_id": f"S{len(candidates) + 1}",
            "title": title_match.group(1).strip() if title_match else "",
            "url": url,
            "snippet": snippet_match.group(1).strip() if snippet_match else "",
        })
        seen_urls.add(url)

    return candidates


# --------------------------------------------------
# URL VALIDATION
# --------------------------------------------------

def is_valid_url(url: str) -> bool:
    """
    Check whether a URL is suitable for scraping.
    """

    try:
        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            return False

        if not parsed.netloc:
            return False

        path = parsed.path.lower()

        if path.endswith(SKIP_EXTENSIONS):
            return False

        return True

    except Exception:
        return False


# --------------------------------------------------
# SCRAPING VALIDATION
# --------------------------------------------------

def is_usable_content(content: str) -> bool:
    """
    Reject failed requests, blocked pages, and short content.
    """

    if not content:
        return False

    content_lower = content.lower()

    if any(
        phrase in content_lower
        for phrase in BLOCKED_PHRASES
    ):
        return False

    if content_lower.startswith(
        (
            "website returned an http error",
            "could not access url",
        )
    ):
        return False

    if len(content.strip()) < MIN_CONTENT_LENGTH:
        return False

    return True


# --------------------------------------------------
# SEARCH AGENT
# --------------------------------------------------

def run_search_agent(topic: str) -> tuple[str, str]:
    """
    Collect search results and the Search Agent's initial report draft.
    """

    print("\n[1/4] Search Agent: searching and drafting...")

    search_agent = build_search_agent()

    result = search_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Research the following topic: {topic}. "
                    "Search for reliable, recent sources, then write "
                    "an initial report using the evidence you found. "
                    "Include Introduction, Key Findings, Critical "
                    "Analysis, Contradictory Evidence, Limitations, "
                    "Conclusion, and Sources."
                ),
            }
        ]
    })

    messages = result.get("messages", [])

    tool_results = [
        message.content
        for message in messages
        if isinstance(message, ToolMessage)
    ]

    if not tool_results:
        raise RuntimeError(
            "Search Agent did not return any tool results."
        )

    assistant_responses = [
        message.content.strip()
        for message in messages
        if isinstance(message, AIMessage)
        and isinstance(message.content, str)
        and message.content.strip()
    ]

    if not assistant_responses:
        raise RuntimeError(
            "Search Agent did not return an initial report draft."
        )

    search_results = "\n\n".join(
        str(content)
        for content in tool_results
    )
    draft_report = assistant_responses[-1]

    print(f"Search results collected: {len(tool_results)} tool responses")
    print(f"Search agent draft generated: {len(draft_report)} characters")

    return search_results, draft_report


# --------------------------------------------------
# SOURCE RETRIEVAL
# --------------------------------------------------

def retrieve_sources(search_candidates: list[dict]) -> list[dict]:
    """
    Scrape usable content while preserving search-result source IDs.

    Each source is stored as a structured record
    containing its URL, content, and evidence type.
    """

    print("\n[2/4] Extracting source URLs...")

    print(f"Unique URLs found: {len(search_candidates)}")

    sources = []

    print("\n[2/4] Scraping sources...")

    for candidate in search_candidates:

        if len(sources) >= MAX_SOURCES:
            break

        url = candidate["url"]

        if not is_valid_url(url):
            print(f"Skipping unsupported URL: {url}")
            continue

        print(f"\nScraping: {url}")

        try:
            content = scrape_url.invoke({
                "url": url
            })

            if not is_usable_content(content):
                print("Skipped: content unavailable, blocked, or too short.")
                continue

            source = {
                "source_id": candidate["source_id"],
                "title": candidate["title"],
                "url": url,
                "content": content.strip(),
                "evidence_type": (
                    "Retrieved webpage text; "
                    "full-document completeness not verified"
                ),
            }

            sources.append(source)

            print(
                f"Successfully retrieved source "
                f"{len(sources)} ({len(content)} characters)"
            )

        except Exception as error:
            print(f"Scraping failed: {error}")
            continue

    print(
        f"\nSuccessfully retrieved "
        f"{len(sources)} usable sources."
    )

    return sources


# --------------------------------------------------
# BUILD RESEARCH INPUT
# --------------------------------------------------


def build_research_context(
    search_candidates: list[dict],
    sources: list[dict],
    ) -> str:

    source_by_url = {
        source["url"]: source
        for source in sources
    }
    research_parts = [
        "Only cite SOURCE IDs listed in this evidence catalog."
    ]

    for source in sources:
        title_line = f"\nTitle: {source['title']}" if source["title"] else ""
        content_prefix = (
            f"SOURCE ID: {source['source_id']}"
            f"{title_line}"
            f"\nURL: {source['url']}"
            f"\nEvidence Type: {source['evidence_type']}"
            "\nRetrieved content: "
        )
        content = source["content"][:MAX_SOURCE_CHARS]
        available_chars = (
            MAX_RESEARCH_CHARS
            - len("\n\n".join(research_parts))
            - len(content_prefix)
            - 2
        )

        if available_chars <= 0:
            break

        research_parts.append(
            content_prefix + content[:available_chars]
        )

    snippet_count = 0

    for candidate in search_candidates:
        if (
            candidate["url"] in source_by_url
            or not candidate["snippet"]
            or snippet_count >= MAX_CONTEXT_SNIPPETS
        ):
            continue

        title_line = f"\nTitle: {candidate['title']}" if candidate["title"] else ""
        snippet_prefix = (
            f"SOURCE ID: {candidate['source_id']}"
            f"{title_line}"
            f"\nURL: {candidate['url']}"
            "\nEvidence Type: Search snippet only; not verified full text."
            "\nSnippet: "
        )
        remaining_chars = (
            MAX_RESEARCH_CHARS
            - len("\n\n".join(research_parts))
            - len(snippet_prefix)
            - 2
        )

        if remaining_chars < 40:
            continue

        research_parts.append(
            snippet_prefix
            + candidate["snippet"][:min(MAX_SNIPPET_CHARS, remaining_chars)]
        )
        snippet_count += 1

    return "\n\n".join(research_parts)


def extract_evidence_sources(research: str) -> list[dict]:
    evidence_sources = []
    source_blocks = re.split(
        r"(?m)(?=^SOURCE ID:\s*S\d+\s*$)",
        research,
    )

    for block in source_blocks:
        source_id_match = re.search(
            r"(?m)^SOURCE ID:\s*(S\d+)\s*$",
            block,
        )
        url_match = re.search(
            r"(?m)^URL:\s*(https?://\S+)",
            block,
        )

        if not source_id_match or not url_match:
            continue

        title_match = re.search(r"(?m)^Title:\s*(.+)$", block)
        evidence_type_match = re.search(
            r"(?m)^Evidence Type:\s*(.+)$",
            block,
        )

        evidence_sources.append({
            "source_id": source_id_match.group(1),
            "title": title_match.group(1).strip() if title_match else "",
            "url": url_match.group(1).strip(),
            "evidence_type": (
                evidence_type_match.group(1).strip()
                if evidence_type_match
                else "Evidence type not specified"
            ),
        })

    return evidence_sources


def linkify_source_citations(
    report: str,
    evidence_sources: list[dict],
) -> str:
    source_urls = {
        source["source_id"]: source["url"]
        for source in evidence_sources
    }

    def replace_citation(match: re.Match) -> str:
        source_id = match.group(1) or match.group(2)
        url = source_urls.get(source_id)

        if not url:
            return match.group(0)

        return f"[{source_id}]({url})"

    return re.sub(
        r"\[\[(S\d+)\]\]|\[(S\d+)\](?!\()",
        replace_citation,
        report,
    )


# --------------------------------------------------
# REPORT VALIDATION
# --------------------------------------------------

def _report_section_pattern(section: str) -> re.Pattern:
    return re.compile(
        rf"(?im)^[ \t]*(?:#{{1,6}}[ \t]+|\*\*[ \t]*)"
        rf"(?:\*\*)?(?:\d{{1,2}}[.)][ \t]*)?"
        rf"(?:\*\*)?{re.escape(section)}\b"
    )


def _normalize_report_text(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[[^\]]+\]", "", text)
    text = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", text)
    text = re.sub(r"[*_`~#]", "", text)
    return " ".join(text.split())


def _has_incomplete_sentence_ending(text: str) -> bool:
    text = re.sub(r"\s+", " ", text).strip()

    if re.search(r"[,;—–-]$", text):
        return True

    return bool(
        re.search(
            r"\b(?:and|or|but|because|although|though|while|which|that|"
            r"to|of|with|for|from|by|as|including|such as)$",
            text,
            flags=re.IGNORECASE,
        )
    )


def validate_report(
    report: str,
    evidence_source_ids: set[str],
) -> list[str]:
    """
    Return completeness problems that should prevent displaying the report.
    """

    report = report.strip()

    if not report:
        return ["The final report is empty."]

    issues = []

    if (
        REPORT_END_MARKER in report
        and report.splitlines()[-1].strip() != REPORT_END_MARKER
    ):
        issues.append(
            "Completion marker is present but not on the final line."
        )

    if report.count("```") % 2:
        issues.append("Output contains an unclosed code fence.")

    section_matches = {}

    for section in REQUIRED_REPORT_SECTIONS:
        matches = list(_report_section_pattern(section).finditer(report))

        if not matches:
            issues.append(f"Missing required section: {section}.")
        else:
            section_matches[section] = matches[-1]

    if len(section_matches) != len(REQUIRED_REPORT_SECTIONS):
        return issues

    ordered_sections = sorted(
        (
            (match.start(), section, match.end())
            for section, match in section_matches.items()
        )
    )
    section_bodies = {}

    for index, (_, section, body_start) in enumerate(ordered_sections):
        body_end = (
            ordered_sections[index + 1][0]
            if index + 1 < len(ordered_sections)
            else len(report)
        )
        body = report[body_start:body_end]

        if section == "Sources":
            body = body.replace(REPORT_END_MARKER, "")

        section_bodies[section] = body

        if not body.strip():
            issues.append(f"Required section is empty: {section}.")
            continue

        if section == "Sources":
            continue

        paragraphs = re.split(r"\n\s*\n", body)

        for paragraph in paragraphs:
            normalized = _normalize_report_text(paragraph)

            if normalized and _has_incomplete_sentence_ending(normalized):
                issues.append(
                    f"{section} may contain an unfinished sentence."
                )
                break

    conclusion = _normalize_report_text(
        section_bodies["Conclusion"].strip().split("\n")[-1]
    )

    if conclusion and not re.search(r"[.!?][\"'”’)]*$", conclusion):
        issues.append(
            "Conclusion does not end with sentence punctuation; "
            "the report may be unfinished."
        )

    sources_heading = section_matches["Sources"]
    inline_source_ids = {
        match.group(1).upper()
        for match in re.finditer(
            r"\[(S\d+)\]",
            report[:sources_heading.start()],
            flags=re.IGNORECASE,
        )
    }
    listed_source_ids = {
        match.group(1).upper()
        for match in re.finditer(
            r"\[(S\d+)\]",
            section_bodies["Sources"],
            flags=re.IGNORECASE,
        )
    }
    cited_source_ids = inline_source_ids | listed_source_ids
    unknown_source_ids = cited_source_ids - evidence_source_ids
    missing_source_entries = inline_source_ids - listed_source_ids

    if not inline_source_ids:
        issues.append("No inline source ID citations were found.")

    if unknown_source_ids:
        issues.append(
            "Report cites source IDs not present in the evidence catalog: "
            + ", ".join(sorted(unknown_source_ids))
            + "."
        )

    if missing_source_entries:
        issues.append(
            "Sources section is missing entries for: "
            + ", ".join(sorted(missing_source_entries))
            + "."
        )

    return issues


# --------------------------------------------------
# CRITIC AGENT
# --------------------------------------------------

def run_critic(
    topic: str,
    draft_report: str,
    research: str,
) -> str:
    """
    Revise the Search Agent's draft into an evidence-grounded final report.
    """

    print("\n[4/4] Critic Agent: verifying evidence and writing final report...")

    final_report = critic_chain.invoke({
        "topic": topic,
        "draft_report": draft_report,
        "research": research,
    })

    if not final_report or not final_report.strip():
        raise RuntimeError(
            "Critic Agent returned an empty final report."
        )

    print(f"Critic final report generated: {len(final_report)} characters")

    return final_report


def extract_accuracy_score(response: str) -> tuple[int, str]:
    score_match = re.match(
        r"\s*(?:\*\*)?Evidence Accuracy Score:\s*(10|[0-9])"
        r"\s*/\s*10(?:\*\*)?\s*(?:\r?\n|$)",
        response,
        flags=re.IGNORECASE,
    )

    if score_match is None:
        raise RuntimeError(
            "Critic Agent did not provide an evidence accuracy "
            "score from 0 to 10 on the first line."
        )

    score = int(score_match.group(1))
    report = response[score_match.end():].lstrip()

    return score, report


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def run_pipeline(topic: str) -> dict:
    """
    Execute the complete multi-agent research workflow.
    """

    state = {
        "topic": topic,
        "search_results": "",
        "search_candidates": [],
        "draft_report": "",
        "sources": [],
        "research": "",
        "evidence_sources": [],
        "report": "",
        "accuracy_score": None,
    }

    print("\n" + "=" * 60)
    print("MULTI-AGENT RESEARCH ASSISTANT")
    print("=" * 60)

    print(f"\nResearch Topic: {topic}")

    try:

        # 1. Search and prepare an initial draft
        (
            state["search_results"],
            state["draft_report"],
        ) = run_search_agent(topic)

        state["search_candidates"] = parse_search_candidates(
            state["search_results"]
        )

        if not state["search_candidates"]:
            raise RuntimeError(
                "Search results did not contain any usable source URLs."
            )

        # 2. Retrieve source content
        state["sources"] = retrieve_sources(
            state["search_candidates"]
        )

        # 3. Prepare evidence for the Critic Agent
        state["research"] = build_research_context(
            state["search_candidates"],
            state["sources"],
        )
        print(
            f"Research context prepared: {len(state['research'])} "
            f"characters (limit: {MAX_RESEARCH_CHARS})"
        )
        state["evidence_sources"] = extract_evidence_sources(
            state["research"]
        )

        # 4. Critic Agent verifies and writes the final report
        state["report"] = run_critic(
            state["topic"],
            state["draft_report"],
            state["research"],
        )

        (
            state["accuracy_score"],
            state["report"],
        ) = extract_accuracy_score(state["report"])

        has_completion_marker = (
            state["report"].rstrip().endswith(REPORT_END_MARKER)
        )

        evidence_source_ids = {
            source["source_id"]
            for source in state["evidence_sources"]
        }
        validation_issues = validate_report(
            state["report"],
            evidence_source_ids,
        )

        if validation_issues:
            issue_list = "\n".join(
                f"- {issue}"
                for issue in validation_issues
            )
            raise RuntimeError(
                "Report completeness validation failed:\n"
                f"{issue_list}"
            )

        state["report"] = linkify_source_citations(
            state["report"],
            state["evidence_sources"],
        )

        if not has_completion_marker:
            print(
                "Warning: Critic omitted the completion marker; "
                "structural checks passed."
            )

        state["report"] = re.sub(
            rf"(?:\r?\n)?{re.escape(REPORT_END_MARKER)}\s*$",
            "",
            state["report"],
        ).rstrip()

        print("\n" + "=" * 60)
        print(f"EVIDENCE ACCURACY SCORE: {state['accuracy_score']}/10")
        print("=" * 60)

        print("\n" + "=" * 60)
        print("FINAL RESEARCH REPORT")
        print("=" * 60)

        print(state["report"])

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED")
        print("=" * 60)

        print(f"Sources retrieved: {len(state['sources'])}")

        return state

    except Exception as error:

        print("\n" + "=" * 60)
        print("PIPELINE FAILED")
        print("=" * 60)

        print(f"Error: {error}")

        raise


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    topic = input(
        "\nEnter your research topic: "
    ).strip()

    if not topic:
        print("Please enter a valid research topic.")

    else:
        run_pipeline(topic)
