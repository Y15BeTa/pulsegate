"""Read-only environment diagnostics; never prints credentials or sends model requests."""

from importlib.metadata import PackageNotFoundError, version
import json
import platform
import sys

from pulsegate.live_audio import LocalWhisper
from pulsegate.llm import OpenAICompatibleBackend


def diagnose() -> dict:
    packages = {}
    for name in ("pulsegate", "fastapi", "httpx", "faster-whisper"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not installed"
    local = OpenAICompatibleBackend("local")
    return {
        "python": platform.python_version(), "platform": platform.system(),
        "architecture": platform.machine(), "packages": packages,
        "audio": LocalWhisper().status(),
        "local_model_configured": bool(local.profile.model_id),
        "notes": ["No model request was sent.", "Microphone/window permission is requested only by the browser after a click.",
                  "Mock replay works without API keys or ASR weights."],
    }


def main() -> int:
    print(json.dumps(diagnose(), ensure_ascii=False, indent=2))
    return 0 if sys.version_info >= (3, 11) else 1
