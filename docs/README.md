# PulseGate delivery evidence

This directory contains public-safe technical documentation, generated evaluation snapshots, and the demo recording; private logs and model weights stay outside it.

- [Technical report](TECHNICAL_REPORT.md): architecture, reproduction, measured results, failure cases, and limitations.
- [Evaluation snapshot](evaluation.json): compact machine-readable offline and fresh local-model results.
- [Audio evaluation](audio-evaluation.json): synthetic speech recognition/routing cases, including a false alarm.
- [Demo](demo.mp4): 64.7-second silent local-console recording with English captions; scenario captions distinguish replay, synthetic speech, and live host telemetry.
- [Submission checklist](../SUBMISSION.md): requirement mapping, prepared form text, and external steps not yet performed.

Local verification on 2026-12-31 and 2027-01-02: 40 tests passed; frozen offline evaluation passed; wheel/sdist/source archive built; wheel diagnostics ran in an isolated environment. Browser checks used synthetic media streams and verified track release. The recording shows Mock replay, rule editing/rollback, live host sampling, synthetic speech through real local ASR, and real local-model chat. Hosted CI passed on Python 3.11 and 3.12 ([run](https://github.com/Y15BeTa/pulsegate/actions/runs/53283688285)), and the public replay Docker image is deployed and verified end-to-end on [ModelScope Studio](https://modelscope.cn/studios/Y15BeTa/pulsegate).
