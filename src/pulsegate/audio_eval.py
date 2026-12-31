"""Reproducible macOS TTS → real local ASR → rule-routing acceptance and failure cases."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess


CASES = [
    ("en-urgent", "Samantha", "Emergency! There is an urgent server outage. Please help immediately.", True),
    ("en-normal", "Samantha", "Please make a note to organize the meeting notes this afternoon.", False),
    ("zh-urgent", "Tingting", "紧急，服务器发生故障，请立刻处理。", True),
    ("zh-normal", "Tingting", "今天下午整理一下会议记录。", False),
    ("zh-negation", "Tingting", "故障演练已经结束，不需要处理。", False),
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="eval_outputs/audio-v2")
    args = parser.parse_args(argv)
    if not shutil.which("say") or not shutil.which("ffmpeg"):
        parser.error("This synthetic speech check requires macOS say and ffmpeg; normal replay does not.")
    from fastapi.testclient import TestClient
    from pulsegate import web
    from pulsegate.adapters.audio import synthesize_wav_bytes
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    web.state = web.DemoState()
    rows = []
    with TestClient(web.app) as client:
        silent = client.post("/api/ingest/live-audio", content=synthesize_wav_bytes(voiced=False, duration_sec=1)).json()
        for case_id, voice, text, urgent in CASES:
            aiff, wav = output / f"{case_id}.aiff", output / f"{case_id}.wav"
            subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)], check=True)
            res = client.post("/api/ingest/live-audio", content=wav.read_bytes())
            body = res.json()
            notified = body.get("outcome") == "notify_now"
            rows.append({"case_id": case_id, "input_text": text, "expected_urgent": urgent,
                         "notified": notified, "matched": res.status_code == 200 and notified == urgent,
                         "http_status": res.status_code, "result": body})
    positives = [r for r in rows if r["expected_urgent"]]
    negatives = [r for r in rows if not r["expected_urgent"]]
    payload = {"input_kind": "OS-generated synthetic speech, not microphone recordings",
               "asr": "local multilingual Whisper tiny, CPU int8", "silence": silent, "cases": rows,
               "urgent_recall": sum(r["notified"] for r in positives) / len(positives),
               "false_alarm_rate": sum(r["notified"] for r in negatives) / len(negatives),
               "matched": sum(r["matched"] for r in rows), "total": len(rows),
               "limitations": "Tiny sample; negated urgency illustrates the keyword router's semantic limitation."}
    (output / "report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Local ASR Smoke and Failure Cases", "", "Synthetic TTS input; no real microphone recording.", "",
             "| Case | Expected urgent | Alert | Match | Transcript | ASR ms |", "|---|---|---|---|---|---|"]
    for row in rows:
        result = row["result"]
        lines.append(f"| {row['case_id']} | {row['expected_urgent']} | {row['notified']} | {row['matched']} | {result.get('transcript', '')} | {result.get('asr_ms', 'n/a')} |")
    lines.extend(["", f"Urgent recall: {payload['urgent_recall']:.0%}; false alarm rate: {payload['false_alarm_rate']:.0%}.", "", payload["limitations"], ""])
    (output / "report.md").write_text("\n".join(lines))
    print(f"Audio checks: {payload['matched']}/{payload['total']}; recall={payload['urgent_recall']:.0%}; FAR={payload['false_alarm_rate']:.0%}")
    return 0 if payload["urgent_recall"] == 1 and silent.get("asr_called") is False else 1
