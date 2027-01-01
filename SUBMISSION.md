# PulseGate submission pack

This document maps the Topic 5.1 requirements to local deliverables and provides reviewable submission copy; GitHub publication is authorized and the repository has been created; registration and ModelScope deployment remain pending.

## Quick links

- Local demo: `http://127.0.0.1:8000`
- [Technical report](docs/TECHNICAL_REPORT.md)
- [Recorded demo](docs/demo.mp4)
- [Evaluation evidence](docs/evaluation.json) and [ASR failure cases](docs/audio-evaluation.json)
- Reproduce: `./scripts/verify.sh`
- Source archive: `python scripts/package_release.py` → `dist/pulsegate-source.zip`
- GitHub repository: [https://github.com/Y15BeTa/pulsegate](https://github.com/Y15BeTa/pulsegate) (public).
- ModelScope repository / Studio: pending publication and owner confirmation.
- Verified source revision: `a603cbc8c1f6a529923bd8d940c67346deb38336`.
- Hosted CI: [Python 3.11 and 3.12 tests, offline evaluation and builds passed](https://github.com/Y15BeTa/pulsegate/actions/runs/52975250337).
- Registration form: https://modelscope.cn/events/455/signup (login required).

## Prepared project description (English)

**Title:** PulseGate — Event-Driven Personal Agent Harness for Low-Concurrency Models

**Summary:** PulseGate organizes asynchronous microphone, screen, device, and office-message events before they reach a low-concurrency language model. Local preprocessing filters silence and unchanged frames; versioned routing rules select immediate alerts, later digests, quiet logs, or ignored events. A bounded priority queue gives interactive chat precedence over queued background summaries while preserving a single shared model slot. The project includes an offline multimodal replay baseline, ablations, a local web console, optional offline speech recognition, and fresh local-model comparison results.

**Distinctive engineering:** Rules execute without LLM calls, ordinary events aggregate into bounded digests, audio recognition runs outside the chat model queue, and model generation is limited independently from event ingestion. The demo makes backend identity and chat queue wait visible. Running model requests are not interrupted; their residual service time can still delay chat.

**Evaluation:** See the generated report for current measured numbers. Mock replay checks routing, queueing, and accounting, not semantic intelligence. Local-model measurements disable response caching. Synthetic English and Chinese speech checks retain a negated-urgency false alarm, rather than claiming perfect alert accuracy.

**Deliverables:** MIT-licensed Python CLI and reusable adapters/scheduler, locked dependencies, tests, CI configuration, reproducible evaluations, optional local ASR, Docker deployment configuration, technical report, and a real local-console recording.

**Contributor statement:** Individual project with AI-assisted implementation and testing. The submitter should review the code, confirm their personal contribution statement, and supply their own identity and contact information in the official form.

## Requirement mapping

| Official requirement | Local evidence | State |
|---|---|---|
| At least three modalities; external hardware and local-device sources | Voice, screen, device metrics, office events; synthetic replay plus opt-in real capture | Implemented; real user microphone/window permissions still require a manual check |
| Reproducible high-frequency stream and Direct-Push baseline | `replay.py`, `pipeline.py`, `pulsegate eval --check` | Verified locally |
| Event structure, filtering, routing, aggregation | `schema.py`, `funnel.py`, `rules.py` | Verified locally |
| Chat remains responsive under signal traffic | Shared bounded scheduler, dedicated ASR worker, queue-wait tests | Verified with stated in-flight limitation |
| Chat rule customization | Structured compiler, optional LLM compiler, rollback, private persistence/export | Verified; tiny local model used deterministic fallback |
| Fixed-model low-concurrency comparison and failure analysis | `docs/evaluation.json`, technical report, audio cases | Verified on a small local model; broader quality evaluation remains future work |
| Independent installation and one-command reproduction | `uv.lock`, `scripts/verify.sh`, wheel/sdist/source ZIP | Verified locally |
| Recording and technical report | `docs/demo.mp4`, `docs/TECHNICAL_REPORT.md` | Prepared locally; inspect before publishing |
| GitHub + ModelScope reciprocal open-source links | GitHub repository created; ModelScope URL pending | GitHub upload authorized; ModelScope pending |
| Proposal approval / Mentor review | Existing Chinese proposal in the private project notes; English outline below | Submission/approval not confirmed |

## One-page proposal outline (English)

**Problem.** High-frequency asynchronous signals can exhaust the one or two inference slots available to a local Personal Agent, increasing chat latency and unnecessary token use.

**Inputs.** Microphone speech (external hardware), system telemetry and shared-window snapshots (host signals), and chat/email/calendar events (office signals). Provide deterministic synthetic replay for zero-hardware review.

**Design.** Normalize inputs to compact events; filter silence, repeated frames, and threshold-flat telemetry; apply versioned zero-token routing rules; batch ordinary events into bounded digests; prioritize user chat over queued background generation. ASR is offline and separately bounded.

**Customization.** Natural-language chat compiles preferences into validated rule patches with immediate threshold synchronization and rollback. Known structured commands have a deterministic fallback when model JSON is invalid.

**Validation.** Compare against Direct-Push using the same model and replay stream under one or two admitted requests. Measure token consumption, queue wait, urgent recall, false alarms, and rule-update behavior. Report mock and real-model evidence separately and include negative cases.

**Outputs.** Independent MIT Python project, reproducible benchmark, web demo and recording, installation scripts, tests, technical report, and owner-approved publication to both platforms.

## External actions remaining

1. Confirm registration status and submitter identity; obtain Mentor review of the proposal and final scope.
2. GitHub publication is complete; preserve a fixed release revision for review.
3. Complete ModelScope publication, create the replay-only Studio, then insert actual reciprocal URLs.
4. Manually check real microphone speech and window sharing on the user's browser.
5. Inspect the final recording and report, then submit the approved links and contribution statement.

Status checked 2027-01-01: the overall registration form is accessible and accepts registration after login; the topic page still displays a not-open label. Registration is not yet confirmed for this account. Required fields include real name, phone, email, WeChat ID, affiliation/title, ModelScope profile, topic preferences, proposal, team preference and discovery channel. Missing personal facts must be supplied by the owner.

The [official Topic 5.1 page](https://yinchao-ms-aiht2027.ms.show/5.1.html) and [competition page](https://yinchao-ms-aiht2027.ms.show/) were checked on 2026-12-31. The competition page lists registration closing on 2027-01-10 at 18:00 Beijing time; the topic-specific button currently says registration is not open. Confirm the account/form status directly before submission.
