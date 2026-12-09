"""Resolve a recognized question through the local dialogue rules."""

from dataclasses import dataclass
import json
import subprocess


@dataclass(frozen=True)
class DialogResult:
    intent: str
    reply: str


def resolve_dialog(dialog, alarms, transcript):
    request = {"text": transcript, "databases": alarms["databases"], "rule_titles": alarms.get("rule_titles", {})}
    process = subprocess.run(
        [str(dialog), "--json"], input=json.dumps(request, ensure_ascii=False) + "\n",
        stdout=subprocess.PIPE, encoding="utf-8", timeout=10, check=True,
    )
    result = json.loads(process.stdout)
    if not isinstance(result, dict) or type(result.get("schema_version")) is not int or result["schema_version"] != 1:
        raise ValueError("Unsupported edge-voice-dialog response version")
    intent, reply = result.get("intent"), result.get("reply")
    if intent not in ("current_alarms", "unknown") or not isinstance(reply, str) or not reply.strip():
        raise ValueError("Invalid edge-voice-dialog response")
    return DialogResult(intent=intent, reply=reply)
