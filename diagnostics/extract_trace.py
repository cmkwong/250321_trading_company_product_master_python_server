"""Extract the raw malformed qwen tool call from an Ollama TRACE log.

Run after `replay_toolcall_xml_failure.py` (with OLLAMA_DEBUG=2). Finds the last
`qwen events parsed` line whose `events` attribute carries a `raw:` tool call, and
prints the Go-unescaped markup verbatim with line numbers.
"""
import json
import os
import sys


def go_unescape(s: str) -> str:
    # slog quotes with Go's strconv.Quote; for ASCII payloads the escapes are a
    # subset of JSON escapes, so a JSON round-trip is the simplest reliable decode.
    try:
        return json.loads('"' + s + '"')
    except Exception:
        out = (
            s.replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace('\\"', '"')
            .replace("\\\\", "\\")
        )
        return out


def main() -> int:
    log = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Ollama", "server.log")
    if not os.path.exists(log):
        print("no server.log at", log)
        return 1

    with open(log, encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    idx = text.rfind('msg="qwen events parsed" events="[{raw:')
    if idx == -1:
        print("no raw tool-call event found")
        return 1

    line = text[idx:].splitlines()[0]
    val = line.split('events="', 1)[1]
    val = val.rsplit('" state=', 1)[0]
    raw = go_unescape(val)

    # Strip the "[{raw:" envelope prefix to reveal just the markup.
    body = raw
    if body.startswith("[{raw:"):
        body = body[len("[{raw:"):]
    # Drop any trailing envelope fragments like "}]" or "}] ..."
    body = body.split("}]", 1)[0] if "}]" in body else body

    print("=== RAW QWEN TOOL CALL (unescaped) ===")
    for n, ln in enumerate(body.split("\n"), 1):
        print(f"{n:3}| {ln}")
    print("=== END ===")
    print("\n(raw log line length:", len(line), "chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
