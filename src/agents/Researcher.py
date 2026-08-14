"""
Researcher -- the "research" specialist.

Responsibility: gather background information for a single SubTask.
It only ever handles subtasks routed to it, i.e. where
subtask.assigned_specialist == SpecialistName.research.

Called by: LangGraph, when dispatching a SubTask assigned to "research".
Calls: the shared ToolRegistry (src/tools/setup.py) to run "web_search",
then "fetch_page" on the top few result URLs, then the llm to turn all
of that into the subtask's expected_output_format.

The registry enforces who's allowed to call what, tracks rate limits,
and logs every call -- Researcher itself doesn't have to know any of
that.

Grounding, in two layers (see Prompt log for how we got here):
1. A controlled experiment showed that an explicit "don't state facts
   that aren't in front of you" instruction, by itself, made the model
   stop inventing specs even with nothing but thin search snippets to
   work with -- confirming the earlier hallucinations were as much an
   instruction problem as a data problem.
2. But a follow-up check of a real page (the exact one a search result
   pointed to) showed the honest answer THE MODEL gave ("no tengo cifras
   exactas") was overly cautious -- the real number was sitting in
   plain visible text on that page the whole time, just never fetched.
   So `web_search`'s title/url/snippet alone isn't enough to be both
   honest AND useful -- it needs the actual page content too.

`fetch_page` (src/tools/file_tools.py's read_markdown via MarkItDown)
closes that gap: static HTML only, no JavaScript execution, so pages
whose real content is rendered client-side (interactive comparison
tools, etc.) can still come back incomplete -- the grounding
instruction below is the safety net for exactly that case.
"""
from __future__ import annotations

import re

from src.llm.utils import as_text
from src.schemas.models import SpecialistName, SubTask
from src.tools.setup import registry

_LINK_PATTERN = re.compile(r"\[[^\]]*\]\([^)]*\)")
_UI_CHROME_KEYWORDS = (
    "icon", "caret", "accordion", "click to expand", "click to collapse", "skip to main content",
)


def _strip_navigation_noise(text: str, min_words: int = 6, max_links_per_line: int = 1) -> str:
    """
    Corporate sites bury real content under a huge navigation menu --
    confirmed directly against nvidia.com during testing: "Menu icon",
    "Close icon", "Caret down icon", "Click to expand" repeated
    hundreds of times, plus whole rows of concatenated menu links, ate
    the entire truncation budget before any real sentence showed up.

    A word-count-only filter turned out too weak on its own (verified
    against a reconstruction of the real page): menu rows are packed
    with real link *text* ("La fabrica de IA de NVIDIA en la nube"),
    so they pass a word-count check just as easily as real prose does.
    What actually distinguishes them: a) they're strings of
    [text](url) markdown links back to back, and b) UI chrome has a
    small, recognizable vocabulary ("icon", "caret", "accordion"...).
    Combining both checks with the word-count filter dropped ~53% of a
    reconstructed nav-heavy sample while keeping the one real sentence
    that had the answer.

    Not perfect: a real short line (e.g. a spec table row) could still
    get dropped, and this hasn't been verified against MarkItDown's
    actual output (untested -- no internet in the dev sandbox). A
    dedicated content-extraction library (trafilatura, readability-lxml)
    would do this properly if this heuristic isn't enough in practice.
    """
    kept = []
    for line in text.splitlines():
        lowered = line.lower()
        if any(keyword in lowered for keyword in _UI_CHROME_KEYWORDS):
            continue
        if len(_LINK_PATTERN.findall(line)) > max_links_per_line:
            continue
        if len(line.split()) < min_words:
            continue
        kept.append(line)
    return "\n".join(kept)


class Researcher:

    _MAX_PAGES_TO_FETCH = 2
    _MAX_CHARS_PER_PAGE = 8000

    def __init__(self, llm):
        self.llm = llm

    def research(self, subtask: SubTask) -> str:
        findings = []
        try:
            findings = registry.invoke("web_search", SpecialistName.research, subtask.description)
        except (RuntimeError, ImportError):
            # No SERPAPI_API_KEY configured, or the `serpapi` package
            # isn't installed yet -- degrade gracefully so the rest of
            # the pipeline can still be exercised end-to-end.
            pass

        page_contents = self._fetch_top_pages(findings)

        prompt = (
            f"Task:\n{subtask.description}\n\n"
            f"Expected format:\n{subtask.expected_output_format}\n\n"
            f"Search results (title/url/one-line snippet only, empty if "
            f"no search tool is configured):\n{findings}\n\n"
            f"Full page content fetched from the top results (static "
            f"HTML only, no JavaScript -- may be incomplete for pages "
            f"that need JS to render their real content):\n"
            f"{page_contents or '(no pages could be fetched)'}\n\n"
            f"Prefer the fetched page content over the search snippets "
            f"when both cover the same thing. Base your answer only on "
            f"what's actually stated above. If neither covers something "
            f"the task needs (e.g. specific specs, prices, dates, or "
            f"model names), say so plainly instead of filling the gap "
            f"from memory -- do not state specific numbers or facts that "
            f"aren't present above."
        )

        return as_text(self.llm.invoke(prompt))

    def _fetch_top_pages(self, findings) -> str:
        if not isinstance(findings, list):
            return ""
        sections = []
        for result in findings[: self._MAX_PAGES_TO_FETCH]:
            url = result.get("url") if isinstance(result, dict) else None
            if not url:
                continue
            try:
                content = registry.invoke("fetch_page", SpecialistName.research, url)
            except Exception as exc:
                # One bad URL (blocked, timed out, unsupported content
                # type) shouldn't take down the rest of the research --
                # note the failure and move on to the next result.
                sections.append(f"[{url}]: could not fetch ({exc})")
                continue
            filtered = _strip_navigation_noise(str(content))
            truncated = filtered[: self._MAX_CHARS_PER_PAGE]
            sections.append(f"[{url}]:\n{truncated}")
        return "\n\n".join(sections)
