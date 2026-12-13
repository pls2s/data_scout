# DataScout AI

Offline-first modular research CLI.

## Usage
- Input: UTF-8 JSON on stdin
- Output: JSON tool request or Markdown report on stdout
- No network, subprocess, or file writes

## Inputs
1. Research request:
`{"question":"What are the main trends in Thai AI research?","mode":"quick"}`

2. Tool request setup:
`{"tool":"crossref","query":"artificial intelligence Thailand","results":[...]}`

3. Resume state:
`{"state":{...}}`

## Deterministic pipeline
- validate untrusted JSON
- choose tool: `crossref` for English, `datacite` when Thai text suggests public datasets
- normalize records and preserve provenance
- reject malformed rows
- remove duplicate URLs
- compute basic descriptive stats when numeric data exists
- flag drift, missing values, and insufficient evidence

## Report sections
`# Research Title`
`## Executive Summary`
`## Research Objectives`
`## Methodology`
`## Key Findings`
`## Data Analysis`
`## Source Comparison`
`## Evidence Quality`
`## Limitations`
`## Recommendations`
`## References`

## Example output
If `results` is empty, the report states that evidence is insufficient and references are unavailable.

## Known limitations
- Metadata alone is not full-text evidence
- No live search is performed in QA
- Confidence scores are never fabricated
- Unavailable dependencies must be reported by the runtime

## Implementation notes
- Python 3.13
- Uses pandas, numpy, bs4, openpyxl, sklearn, and the standard library
- Reusable logic lives in separate `.py` modules with relative imports
- Main entry point is `main.py`
