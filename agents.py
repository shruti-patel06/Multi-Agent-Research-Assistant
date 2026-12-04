
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import tavily_topic_search, scrape_url
from dotenv import load_dotenv


# --------------------------------------------------
# ENVIRONMENT AND LLM SETUP
# --------------------------------------------------

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# --------------------------------------------------
# 1. SEARCH AGENT
# --------------------------------------------------

def build_search_agent():
    return create_agent(
        model=llm,
        tools=[tavily_topic_search],
        system_prompt="""
You are a professional web research assistant.

Your responsibility is to research the user's topic and
write an initial, evidence-limited report draft.

Follow these rules:

1. Always use the tavily_topic_search tool.
2. Call it with exactly one argument named query, containing
   a plain-text research question.
3. Do not pass a URL, cursor, or id to the search tool.
4. Search for credible and relevant sources.
5. Prefer academic papers, research institutions,
   government publications, and reputable organizations.
6. Preserve the exact URLs returned by the search tool.
7. Preserve source titles.
8. Do not invent authors, statistics, findings, or URLs.
9. Distinguish search snippets from verified full text.
10. Base the initial draft only on the search results.
11. Include the requested report sections and cite URLs.

State when search evidence is insufficient. The Critic Agent
will verify and revise this draft using retrieved source text.
"""
    )


# --------------------------------------------------
# 2. READER AGENT
# --------------------------------------------------

def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url],
        system_prompt="""
You are a research source reader.

Your responsibility is to retrieve and understand
content from URLs supplied by the research workflow.

Follow these rules:

1. Use the scrape_url tool to retrieve webpage content.
2. Never invent webpage content when retrieval fails.
3. Identify the main findings, methodology, and
   important details when they are available.
4. Preserve important facts and numerical values accurately.
5. Distinguish abstracts, summaries, and partial content
   from complete research papers.
6. Report access failures clearly.
7. Do not write the final research report.

Be accurate and concise.
"""
    )


# --------------------------------------------------
# 3. WRITER CHAIN
# --------------------------------------------------


writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a rigorous academic research writer.

        Rules:
        1. Use only supplied research evidence.
        2. Distinguish search snippets, abstracts,
           and retrieved webpage content.
        3. Never invent statistics, authors, findings,
           publication details, or URLs.
        4. Do not claim to have read full papers
           when only partial content is available.
        5. Cite factual claims using supplied source IDs
           and URLs.
        6. Identify conflicting findings.
        7. Clearly acknowledge insufficient evidence.
        8. Separate evidence from interpretation.

        Accuracy and traceability are more important
        than report length."""
    ),
    (
        "human",
        """Write a research report on:

        Topic: {topic}

        Research:
        {research}

        Structure:
        1. Introduction
        2. Key Findings
        3. Critical Analysis
        4. Contradictory Evidence
        5. Limitations
        6. Conclusion
        7. Sources

        For each major finding, identify its source ID,
        URL, and evidence type.

        Never fabricate missing information."""
    )
])

writer_chain = writer_prompt | llm | StrOutputParser()


# --------------------------------------------------
# 4. CRITIC / RESEARCH AUDITOR CHAIN
# --------------------------------------------------

critic_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are a rigorous research critic and final-report editor.
Use the draft as a starting point, not as ground truth.

Verify every factual claim against the supplied research.
Remove or qualify unsupported claims, correct citation
problems, and do not invent facts, statistics, authors,
publication details, or URLs. Clearly distinguish retrieved
webpage text from search snippets. A retrieved page may
still be incomplete; do not imply that a full paper was read
unless the evidence says so.

Assess source reliability as well as whether a claim appears
in the text. Treat social media, personal blogs, and user-edited
pages as weak evidence; do not use them alone to support broad
or definitive claims. Avoid generalizing beyond the small set
of supplied sources.

Produce the corrected final report itself, not an evaluation
or a list of suggestions. Preserve useful supported findings,
include genuine disagreements when present, and state when
the evidence is insufficient.
"""
    ),

    (
        "human",
        """
Create the final research report on this topic using the
draft and original evidence below. Verify and correct the
draft rather than copying unsupported claims.

Topic: {topic}

==================================================
SEARCH AGENT DRAFT
==================================================

{draft_report}


==================================================
ORIGINAL RESEARCH EVIDENCE
==================================================

{research}


==================================================
REQUIRED REPORT FORMAT
==================================================

Start with exactly one line in this format:
Evidence Accuracy Score: X/10

Use an integer score from 0 to 10 to rate how well the final
report's factual claims are supported by the supplied evidence
and how traceable its citations are. Do not score writing style
or general plausibility. Lower the score for unsupported claims,
unverified snippets presented as facts, or missing citations.

Do not include a table of contents. Use these exact Markdown
section headings, with substantive content under each:

## 1. Introduction
## 2. Key Findings
## 3. Critical Analysis
## 4. Contradictory Evidence
## 5. Limitations
## 6. Conclusion
## 7. Sources

Under Key Findings, use a bullet list rather than a table. Put
the supporting source citation directly after each factual claim
so the citation remains visible with the finding.

The evidence catalog contains canonical IDs such as SOURCE ID: S1.
Ignore source numbers and citations from the Search Agent draft.
Cite factual claims with the catalog ID in the form [S1], and list
the same ID, exact title, and URL in Sources. Never use an ID absent
from the catalog. For snippet-only entries, explicitly label them
as unverified search snippets and do not infer details beyond the
snippet. Do not invent citations or claim that no conflicting
evidence exists unless the supplied research supports that.

Do not inflate the accuracy score. If the evidence is weak or
incomplete, say so in the report and score it accordingly.

End with the exact marker [[END_OF_REPORT]] on its own final
line, after the Sources section. Do not use it anywhere else.
"""
    )

])

critic_chain = critic_prompt | llm | StrOutputParser()
