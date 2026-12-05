---
name: spec-implement-review
description: Plan repository implementation work before coding, explain the resulting code in English, and obtain two independent read-only sub-agent reviews before completion. Use for implementing or changing homework code, experiment pipelines, artifact builders, or repository workflows in this repository.
---

# Specify, implement, explain, review

Apply this workflow as the main implementing agent. A sub-agent assigned a
read-only review follows only the reviewer contract below: it must not create
plans, edit explanations, invoke this workflow recursively, or spawn agents.

## 1. Write the specification first

Before implementation edits, inspect the user's request and relevant repository
instructions, then create a task-local `SPEC.md`. Use the homework directory for
homework work, or `docs/workflows/<task>/` for repository workflow changes.
Read-only investigation may precede the specification.

Record the requested outcome, scope, planned changes, acceptance criteria,
validation strategy, and material assumptions or open questions. This is a work
plan, not an extra approval gate; continue with authorized work.

Preserve original requirements. If scope changes, record the reason and effect in
an explicit deviations section. Do not silently revise requirements to match the
implementation. If documenting already-completed work, label the specification
**retrospective**, distinguish the original request from actual coverage, and do
not claim it existed before implementation.

## 2. Implement and explain

Implement the specification and run proportionate checks. Preserve the user's
language requirements for notebook comments, reports, and presentations.

After implementation, write task-local `CODE_EXPLANATION.md` **in English**.
Explain the actual entry points, control/data flow, important functions and
algorithms, inputs and outputs, configuration, dependencies, design decisions,
validation performed, and known limitations. Reference concrete files and
notebook section/cell identifiers. Match detail to the size of the change; this
must explain how the code works, not merely list changed files or repeat the plan.
For a documentation-only workflow, explain how its instructions are discovered
and followed, without inventing executable code.

Keep specification, implementation, and explanation consistent. Mark any unmet
acceptance criteria; documentation is not a substitute for implementing them.

## 3. Launch two independent reviewers

When implementation and explanation appear ready, establish a reviewable state
and spawn **exactly two technical sub-agent reviewers**. Give each the specification,
implementation paths, English explanation, relevant repository instructions,
and the same user requirements. Ask both to compare all three primary inputs
and inspect potential bugs. They may emphasize different areas, but neither may
skip divergence checking or basic code review.

Reviewers work independently. Do not supply one reviewer's conclusions to the
other during the initial pass. Do not mutate review targets while either initial
review is running. The main agent can perform read-only checks meanwhile.

### Reviewer contract

Include these constraints explicitly in both reviewer task messages:

- **READ ONLY: do not create, edit, rename, or delete any files, anywhere.** Do not
  apply patches, format code, save a report, update notebooks, render artifacts,
  install packages, download data, or run training/build/test commands that write
  files or caches. Use inspection and side-effect-free in-memory checks only.
- Do not spawn sub-agents or delegate further. Report only to the main agent.
- Read the specification, code, and English explanation. Check omitted
  requirements, spec/code/explanation disagreement, correctness, edge cases,
  reproducibility, data leakage where relevant, and the adequacy of validation.
- Return actionable findings ordered by severity. For each, provide a file and
  line or notebook section/cell reference, the trigger/evidence, impact, and
  suggested fix. Distinguish confirmed defects, scope gaps, and uncertainties.
- If no actionable findings are found, say so and state the limits of the review.
  Do not claim that inspection proves correctness or that unrun tests passed.

This contract constrains behavior; it is not a claim that the shared filesystem
is technically write-protected. If sub-agent tools are unavailable, disclose that
the required reviews have not occurred; never impersonate two independent agents.

## 4. Resolve findings as the main agent

Collect both reports. Only the main agent changes files. Record their findings
and dispositions in task-local `REVIEW.md`, identifying the two reviewers and the
reviewed state. Fix confirmed defects within scope, run affected checks, and
update the English explanation and explicit deviation record as necessary.
Do not expand an experiment or launch costly training solely to silence a review.

Ask the same reviewers for focused **read-only** follow-up on substantive fixes;
do not spawn extra reviewers. Keep them independent and keep review targets
stable during follow-up. A rejected finding needs a reason with evidence, while
an unresolved finding must remain visible. Iterate until actionable in-scope
issues are resolved or a concrete limitation prevents further progress.

Before the final response, record verification actually performed and unresolved
issues. Report completion honestly and link the specification, explanation, and
review outcome; do not describe unperformed reviews as completed.


## 5. Review the human-facing delivery

For completed documentation, reports, notebooks or presentations, also follow
[the project human-reader skill](../multimodal-human-review/SKILL.md) after
technical findings are resolved. Its separate fresh-context reader is additional
to these two technical reviewers and must not receive their briefs, plans or
findings. A read-only reviewer follows only its assigned contract and never
starts either workflow recursively.
