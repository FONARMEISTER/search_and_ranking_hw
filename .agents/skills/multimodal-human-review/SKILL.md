---
name: multimodal-human-review
description: Review completed human-facing documentation, notebooks, PDF reports and presentations in the multimodal project using a fresh-context, read-only colleague sub-agent before delivery. Also applies to revisions; excludes ordinary chat replies and code-only inspection.
---

# Multimodal human-reader review

Use this as the main agent after completing or revising a human-facing artifact.
The goal is understanding by a competent colleague who did not participate in
this experiment. This complements the two technical reviewers required by
`spec-implement-review`; it replaces neither reviewer nor that skill's
specification/explanation obligations. An assigned reader follows only the
reader brief, without recursively starting this workflow or delegating.

## Prepare the delivery inventory

Finish the content and normal factual/layout checks first. List **all current
PDFs and human-facing documentation in the task's delivery scope**, including
unchanged companion documents needed for understanding: README,
CODE_EXPLANATION, report/notebook narrative, presentation and relevant figures
and tables. Label assignment/reference PDFs as sources, not authored claims.
Mark superseded outputs and unrelated homeworks out of scope. If no PDFs exist,
say so; do not invent a PDF review.

Resolve the inventory against disk and inspect the task directory for omitted
companion deliverables. Do not restrict the reader to selected favorable pages.
Existing page previews may be supplied. Do not supply plans, review logs or
SPEC.md as explanatory context unless they are themselves requested deliverables.

## Start a genuinely new reader

Create a **new** sub-agent with no inherited conversation. With collaboration
spawn_agent use `fork_turns="none"`; never reuse a technical reviewer, author or
an agent already briefed on the implementation. Other harnesses must use an
equivalent isolated context. If isolation/delegation is unavailable, report that
this required review has not happened; do not simulate independence.

Copy [the complete Russian reader brief](references/reviewer-brief.md) into its
task message, then append only:

- A neutral 1-3-sentence description, for example: "Учебный проект по
  мультимодальному обучению. В этой работе исследуется небольшой прототип BLIP
  на Flickr30k и перенос на ROCO."
- Repository root, task directory, intended audience and artifact language.
- Complete scoped artifact/source inventory and optional existing previews.

Do not send conversation history, SPEC/plan, author rationale, previous findings,
expected verdict, suspected weaknesses or intended answers. The reader can read
code, configurations and measurement evidence to investigate independently.
Repository safety/language instructions apply without recursively starting the
main-agent workflow. Do not impose BLIP context on assignments about other models.

## Resolve questions

Keep reviewed artifacts stable during review. The reply contains at most five
prioritized questions with verbatim quotes and locations, followed by exactly
one verdict line from the brief. As main agent, record reviewer identity,
inventory/coverage, findings, dispositions and actual checks in task-local
REVIEW.md.

The **main agent alone** fixes documents/code and regenerates affected exports.
Do not patch only one PDF page, invent data, run costly training or expand the
experiment solely to answer a readability question. If evidence is absent,
state the limitation plainly in the artifact.

After a substantive rewrite, launch a new isolated reader with corrected
artifacts and the same minimal brief, without old findings. A local typo/locator
fix may be verified and recorded directly by the main agent. Finish when the
reader is satisfied and fixes pass normal checks, or disclose concrete unresolved
questions/access limits. A verdict does not prove scientific or clinical validity.
