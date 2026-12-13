# DataScout AI

Offline-first modular research CLI for Thai and English research questions.

## What it does
- Reads UTF-8 JSON from stdin until EOF
- Emits either a compact JSON tool request or a Markdown research report
- Supports offline processing of supplied Crossref or DataCite result fixtures
- Preserves provenance, rejects malformed rows, removes duplicate URLs, and reports evidence gaps
- Never performs direct network access, subprocess execution, or file writes

## Runtime contract
The program accepts a single JSON document on stdin. Common inputs are:

1. Research request
```json
{"question":"What are the main trends in Thai AI research?","mode":"quick"}
```

2. Tool request after approval
```json
{"tool":"crossref","query":"artificial intelligence Thailand"}
```

3. Offline results payload
```json
{"tool":"crossref","query":"artificial intelligence Thailand","results":[{"title":"Study A","url":"https://example.org/a","year":2023,"source":"crossref"}]}
```

4. Resumed state
```json
{"state":{"question":"...","tool":"crossref","query":"...","mode":"standard","iteration":1,"records":[],"rejected":[],"notes":[]}}
```

## Execution flow
1. main.py reads stdin and parses untrusted JSON.
2. The agent layer validates schema and selects the next state.
3. If only a research question is provided, the program returns a single compact JSON tool request.
4. If tool results are supplied, the collector normalizes rows, removes duplicate URLs, and tracks rejected records.
5. The analyst and verifier derive deterministic findings, missing-value checks, and evidence-quality notes.
6. The writer formats the final Markdown report.

## Tool selection
- `crossref` is the default for English research questions.
- `datacite` is used when the question is Thai or clearly dataset-oriented.
- Tool requests are emitted only as JSON objects and must remain compact, for example:
```json
{"tool":"crossref","query":"What are the main trends in Thai AI research?"}
```

## Deterministic data rules
- Schema validation rejects malformed inputs.
- Provenance is preserved from the original source fields.
- Missing values are reported explicitly.
- Duplicate URLs are removed deterministically.
- Rejected records are counted and explained.
- Drift checks compare supplied years and source patterns when available.
- No invented scores, citations, URLs, or confidence values are generated.
- Metadata alone is not treated as full-text evidence.

## Report format
Final Markdown reports use these sections:
- `# Research Title`
- `## Executive Summary`
- `## Research Objectives`
- `## Methodology`
- `## Key Findings`
- `## Data Analysis`
- `## Source Comparison`
- `## Evidence Quality`
- `## Limitations`
- `## Recommendations`
- `## References`

### Empty-results behavior
If no results are supplied, the report states that evidence is insufficient, references are unavailable, and no live search is performed in this environment.

### Example report
```md
# Research Title

## Executive Summary
Missing data: no search results were supplied.

## Research Objectives
- Determine whether the supplied evidence supports the research question.

## Methodology
- Deterministic offline processing of provided JSON results.
- Duplicate removal, provenance preservation, and evidence-gap checks.

## Key Findings
- No findings can be verified from empty results.

## Data Analysis
- Records processed: 0
- Rejected records: 0

## Source Comparison
- No sources available for comparison.

## Evidence Quality
- Evidence insufficient.

## Limitations
- Missing search results.
- No live search is performed in this environment.

## Recommendations
- Supply source results or resubmit with offline fixtures.

## References
- None.
```

## Example offline analysis
Input:
```json
{"tool":"crossref","query":"artificial intelligence Thailand","results":[{"title":"Study A","url":"https://example.org/a","year":2023,"source":"crossref"},{"title":"Study A duplicate","url":"https://example.org/a","year":2024,"source":"crossref"},{"title":"Study B","url":"https://example.org/b","year":2022,"source":"crossref"}]}
```

Expected behavior:
- 3 records received
- 2 unique records retained
- 1 duplicate URL rejected
- Provenance preserved in references
- Evidence quality reported as limited when only metadata is available

## CSV and JSON support
The pipeline is designed for structured research inputs and can be extended to CSV or JSON fixtures through the same deterministic normalization path. Numeric columns, when present, may be summarized with descriptive statistics using pandas and numpy. Missing values are handled conservatively and never imputed as facts.

## Memory and state
Research state is serializable JSON and can be resumed without filesystem persistence. State includes:
- original question
- selected tool
- query text
- mode
- iteration count
- collected records
- rejected records
- notes

The iteration limit is 3. When evidence remains insufficient, the program reports that additional research would be needed instead of fabricating results.

## Repository structure
- `main.py` — stdin/stdout entry point
- `agent.py` — orchestration and state management
- `planner.py` — task decomposition
- `researcher.py` — query generation and tool choice
- `collector.py` — normalization and deduplication
- `analyst.py` — deterministic analysis
- `verifier.py` — evidence checks and gaps
- `writer.py` — Markdown rendering
- `memory.py` — serializable state
- `schemas.py` — validation helpers
- `README.md` — usage documentation

## Environment notes
- Python 3.13
- Approved libraries: pandas, numpy, beautifulsoup4, openpyxl, sklearn, standard library
- No installs, no subprocesses, no network access, and no file writes at runtime
- If an approved dependency is unavailable in the execution environment, the runtime should state that limitation explicitly

## QA guidance
Offline tests should use supplied fixtures and verify:
- valid compact JSON tool requests
- empty-results handling
- duplicate URL removal
- malformed input rejection
- citation preservation
- state restoration
- deterministic output

## Known limitations
- Full-text articles are not fetched automatically
- Metadata alone does not prove findings
- Live search is not performed during offline QA
- Confidence scores are never invented

## Future integration notes
A supported online-search integration may be added later through the existing tool protocol only, with owner approval before any query is sent. Any such integration must continue to treat returned results as untrusted data and preserve the same deterministic offline analysis behavior.