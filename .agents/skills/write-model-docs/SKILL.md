---
name: write-model-docs
description: Write or review reproducible documentation of numerical methodologies.
---

## Write new document

When writing a new methodology document, follow this workflow:

1. Inspect the relevant code, tests, and existing model documentation.
2. If the code implements a specific peer-reviewed methodology, collect the relevant articles*.
3. Ask the user to confirm the identified sources and provide any additional clarification before proceeding.
4. Document the implemented methodology using the template and guidelines in Section C.
5. Ask a new agent to review the completed document using the workflow in Section B and address any identified gaps.
6. Save the document in `./docs/methodology/<method>.md`.

\* Some articles are available in `./docs/articles/`.

## Review existing document

When reviewing an existing methodology document, follow this workflow:

1. In an isolated sandbox, reimplement the methodology using only the document and its listed references.
2. Compare the new reimplementation with the repository implementation, reproduce key results, and run the relevant tests.
3. Check the document against the template format and the list of guidelines (see Section C).
4. Report inaccuracies, ambiguities, and omissions without editing the document.

## C. Model Documentation Guidelines

Documentation of a numerical methodology must follow the template and adhere to the following guidelines. Its
primary purpose is to enable reproducibility, not to provide a comprehensive implementation overview.

- Keep the document self-contained and as concise as possible without sacrificing clarity.
- Document what is implemented in the code, rather than relying on docstrings or comments.
- Document the methodology so that readers can reproduce it using only the document and its listed references.
- Clearly cite sources and state all limitations and deviations from the cited peer-reviewed methods.
- Use the same notation as the cited sources where practical, and be consistent throughout the document.
- Keep the "Methodology" section implementation-agnostic and focused on the underlying numerical procedures.
- If the rationale for choosing a particular technique is recorded in a decision document, reference that document.
- Describe how model correctness is verified in unit and integration tests (ignore generic API contract tests).
- List relevant scripts and notebooks from `./examples/` and `./scripts/` that demonstrate the methodology.
- Cite every source in the reference list at least once in the text, using numerical citation style (e.g., [1]).
- Use Markdown and LaTeX for equations, with the `$...$` and `$$...$$` delimiters.
- Use a soft limit of 120 characters per line for readability.

### Template
```
# `<Method>`

## Purpose and Scope
[Provide a short summary.]

## Methodology

### Theoretical Framework
[Describe the mathematical model, its assumptions, and its limitations.]

### Numerical Procedures
[Describe the numerical algorithms, including the inputs, outputs, ordered steps, and hyperparameters.]

## Implementation
[Provide a table listing the main public API functions, with hyperlinks.]

   | Main public API | Module | Responsibility |
   |---|---|---|

### Validation
[Describe how the numerical correctness of the methodology is validated.]

### Scripts and Examples
[List relevant tasks, examples, and notebooks.]

### Configuration
[List relevant default parameters and configurations used in major tasks.]

## References
[List only cited references. Include a DOI or URL where available.]

```