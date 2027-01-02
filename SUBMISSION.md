# PulseGate submission pack

This document maps the Topic 5.1 requirements to deliverables and provides reviewable submission copy. Source is published on GitHub and ModelScope, competition registration has been submitted, and the hosted ModelScope Studio public replay Docker app is running with end-to-end online interaction verified.

## Quick links

- Local demo: `http://127.0.0.1:8000`
- [Technical report](docs/TECHNICAL_REPORT.md)
- [Recorded demo](docs/demo.mp4)
- [Evaluation evidence](docs/evaluation.json) and [ASR failure cases](docs/audio-evaluation.json)
- Reproduce: `./scripts/verify.sh`
- Source archive: `python scripts/package_release.py` → `dist/pulsegate-source.zip`
- GitHub repository: [https://github.com/Y15BeTa/pulsegate](https://github.com/Y15BeTa/pulsegate) (public).
- ModelScope source / Studio: [Y15BeTa/pulsegate](https://modelscope.cn/studios/Y15BeTa/pulsegate). Runtime running (`Running`); console, status polling, replay comparison, signal injection, chat, NL rule editing, rollback, and public-demo hardware guards verified live on 2027-01-02.
- ModelScope mirror revision (deployed app): `6497833b6b1a07b7c32c2423d02af1e4aa003360`, synced from GitHub `0996edf85eff25a1dcd51d4cd75d0856e76f0f39` with platform metadata retained.
- Verified runtime & CI source revision: `0996edf85eff25a1dcd51d4cd75d0856e76f0f39` (original local MLX-LM evaluation baseline revision: `a603cbc8c1f6a529923bd8d940c67346deb38336`).
- Hosted CI: [Python 3.11 and 3.12 tests, offline evaluation and builds passed](https://github.com/Y15BeTa/pulsegate/actions/runs/53283688285).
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
| GitHub + ModelScope reciprocal open-source links | Both source repositories published; reciprocal URLs in README | Complete in source documentation |
| Proposal approval / Mentor review | Chinese proposal in private project notes; concise English proposal submitted via official signup form | Registration submitted; awaiting Mentor review |

## One-page proposal outline (English)

**Problem.** High-frequency asynchronous signals can exhaust the one or two inference slots available to a local Personal Agent, increasing chat latency and unnecessary token use.

**Inputs.** Microphone speech (external hardware), system telemetry and shared-window snapshots (host signals), and chat/email/calendar events (office signals). Provide deterministic synthetic replay for zero-hardware review.

**Design.** Normalize inputs to compact events; filter silence, repeated frames, and threshold-flat telemetry; apply versioned zero-token routing rules; batch ordinary events into bounded digests; prioritize user chat over queued background generation. ASR is offline and separately bounded.

**Customization.** Natural-language chat compiles preferences into validated rule patches with immediate threshold synchronization and rollback. Known structured commands have a deterministic fallback when model JSON is invalid.

**Validation.** Compare against Direct-Push using the same model and replay stream under one or two admitted requests. Measure token consumption, queue wait, urgent recall, false alarms, and rule-update behavior. Report mock and real-model evidence separately and include negative cases.

**Outputs.** Independent MIT Python project, reproducible benchmark, web demo and recording, installation scripts, tests, technical report, and owner-approved publication to both platforms.

## External actions remaining

1. Registration submitted successfully (`您已成功提交报名`); await Mentor review of the proposal and initial screening result.
2. GitHub publication (`Y15BeTa/pulsegate`) and hosted ModelScope Studio Docker deployment (`Y15BeTa/pulsegate`) are complete and verified online.
3. Optional local owner check: manually test real physical microphone speech and window sharing on the owner's browser before finals.
4. Inspect `docs/demo.mp4` and `docs/TECHNICAL_REPORT.md`, then submit the final links and personal contribution statement at the finals stage.

Status checked 2027-01-01: the overall registration form is accessible and accepts registration after login; the topic page still displays a not-open label. Registration is not yet confirmed for this account. Required fields include real name, phone, email, WeChat ID, affiliation/title, ModelScope profile, topic preferences, proposal, team preference and discovery channel. Missing personal facts must be supplied by the owner.

Status checked 2027-01-02: ModelScope login and the authorized Y15BeTa account registration succeeded. Public MIT Studio creation and complete source upload were verified in the platform file listing. Saving Docker deployment settings (free CPU, 2 vCPU / 8 GB, port 7860) failed with HTTP 400, code `10011402008`: "空间更新失败,信息:未绑定阿里云账号". No hosted app or successful build is claimed. The competition form is open after login; affiliation, student title, Topic 5.1 and project proposal were entered, but the form has not been submitted. Real name, email, WeChat ID, profile details, backup-topic choice, team preference and discovery channel still require completion or owner confirmation. No personal contact data or credentials are stored here.

Registration update 2027-01-02: the owner supplied the required personal facts and confirmed individual participation. Topic 5.1 was submitted as the main topic; the optional backup topic was left empty. The platform rejected the original long proposal because serialized registration information may contain at most 1024 characters. A concise factual English proposal with the GitHub evidence link was accepted, and the page displayed "您已成功提交报名". This confirms submission, not Mentor acceptance. The verified profile link is https://modelscope.cn/profile/Y15BeTa . Alibaba Cloud phone-login verification is pending; account existence and binding have not yet been confirmed.

Deployment update 2027-01-02: Alibaba Cloud phone login succeeded and the ModelScope identity authorization was accepted. No new Alibaba Cloud registration was needed. The previously blocked Docker settings were saved; the deployment was accepted on free CPU (2 vCPU / 8 GB), port 7860. Platform status is `CreatingBuildingImage`; dependency installation and application packaging passed, with image export in progress. A running app has not yet been verified. No credentials or personal contact data are stored in this repository.

The [official Topic 5.1 page](https://yinchao-ms-aiht2027.ms.show/5.1.html) and [competition page](https://yinchao-ms-aiht2027.ms.show/) were checked on 2026-12-31. The registration page verified on 2027-01-02 lists registration closing on 2027-01-10 at 18:00 Beijing time.

Runtime verification 2027-01-02: the initial hosted deployment returned HTTP 403 (`Cross-origin mutations are not allowed.`) on `POST` endpoints because `same_origin_mutations` compared `Origin` strictly against `Host`, which ModelScope Studio's reverse proxy (`21.0.0.1`) rewrites. Fixed in GitHub `0996edf85eff25a1dcd51d4cd75d0856e76f0f39` (allow `X-Forwarded-Host`/`X-Original-Host` and browser-enforced `Sec-Fetch-Site: same-origin`, keep cross-origin and sibling `same-site` blocked with 403, add `--proxy-headers` to `Dockerfile`, and clarify public-demo mode in the UI), synced to ModelScope Studio `6497833b6b1a07b7c32c2423d02af1e4aa003360`, and redeployed. Full live verification passed on `https://modelscope.cn/studios/Y15BeTa/pulsegate`: `GET /api/status` (200, `public_demo: true`), `POST /api/replay` (200: 258 → 27 LLM calls, 84,517 → 7,107 tokens `-91.6%`, 795.9 → 2.2 ms Chat P95 wait `-99.7%`, 100.0% P0 recall, 0.00% false alarms), `POST /api/ingest` (`+ Storm Noise` L1 drop & `+ P0 Urgent` alert), `POST /api/chat` NL rule update (`v1 → v2`, L1 `mem_pct.warn=90%`) and regular chat (`1.45 ms`, queue wait `0.037 ms`), `POST /api/rules/rollback` (`v2 → v1`), and `POST /api/ingest/live-system` cleanly guarded with 403 in public-demo mode. Use the Studio URL as the public entry; do not publish transient iframe authorization parameters.
