#!/usr/bin/env python3
"""PTY and MCP host for gateway tests. Never launches Claude or uses credentials."""

import http.client
import json
import os
from pathlib import Path
import select
import socket
import sys
import termios
import tty


def option(name):
    return sys.argv[sys.argv.index(name) + 1]


cfg = Path(os.environ["CLAUDE_CONFIG_DIR"])
resume = "--resume" in sys.argv
sid = option("--resume") if resume else option("--session-id")
if (cfg / "probe-temp").exists():
    assert os.environ["TMPDIR"] == os.environ["CLAUDE_CODE_TMPDIR"]
    images = Path(os.environ["CLAUDE_CODE_TMPDIR"]) / "claude" / sid / "images"
    images.mkdir(parents=True)
    (images / "1.png").touch()
transcript = cfg / "projects" / "fake" / (sid + ".jsonl")
transcript.parent.mkdir(parents=True, exist_ok=True)
system = Path(option("--append-system-prompt-file")).read_text() if "--append-system-prompt-file" in sys.argv else ""
port = cfg / "emulate-port"
tool_reply_path = cfg / "tool-reply.json"
tool_reply = json.loads(tool_reply_path.read_text()) if tool_reply_path.exists() else {}
server = json.loads(option("--mcp-config"))["mcpServers"].get("tools")
tools = []
if server:
    _, socket_path, tools_path, listed = server["args"]
    tools = [{"name": "mcp__tools__" + t["name"], "input_schema": t["inputSchema"]}
             for t in json.loads(Path(tools_path).read_text())]
    Path(listed).touch()


def record(**row):
    with transcript.open("a") as out:
        print(json.dumps(row), file=out)


def read_paste():
    buf = bytearray()
    shown = False
    while True:
        data = os.read(0, 65536)
        if not data:
            raise SystemExit
        buf.extend(data)
        _, start, tail = buf.partition(b"\x1b[200~")
        text, end, rest = tail.partition(b"\x1b[201~")
        if start and end:
            if not shown:
                os.write(1, text)
                shown = True
            if b"\r" in rest:
                return text.decode()


def callback(call, queued):
    # Serial host: accept queued input even while a tool is waiting for its result.
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(socket_path)
        req = {"tool_call_id": call["id"], "name": call["name"], "arguments": call["input"]}
        sock.sendall((json.dumps(req) + "\n").encode())
        while True:
            ready, _, _ = select.select([0, sock], [], [])
            if 0 in ready:
                text = read_paste()
                queued.append({"type": "text", "text": text})
                record(type="queue-operation", operation="enqueue", content=text)
            if sock in ready:
                with sock.makefile() as stream:
                    result = json.loads(stream.readline())
                with (cfg / "results").open("a") as log:
                    print(json.dumps(result), file=log)
                return {"type": "tool_result", "tool_use_id": call["id"],
                        "content": result["content"], "is_error": result["is_error"]}


def reply(messages, turn):
    if port.exists():
        conn = http.client.HTTPConnection("127.0.0.1", int(port.read_text()), timeout=10)
        body = dict(model=option("--model"), max_tokens=int(os.getenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "65536")), system=system,
                    messages=messages, tools=tools)
        body.update(json.loads(os.environ.get("CLAUDE_CODE_EXTRA_BODY", "{}")))
        conn.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json"})
        res = conn.getresponse()
        data = json.loads(res.read(2**20))
        conn.close()
        if res.status != 200:
            raise RuntimeError(data)
        return data
    if tools and turn == 1 and len(messages) == 1:
        if tool_reply:
            return tool_reply["message"]
        content = [{"type": "tool_use", "id": f"call_{i}", "name": t["name"], "input": {}}
                   for i, t in enumerate(tools)]
    else:
        content = [{"type": "text", "text": f"reply-{turn}:{messages[0]['content'].strip()}"}]
    return dict(id=f"msg_{turn}_{len(messages)}", model=option("--model"), role="assistant",
                content=content, usage=dict(input_tokens=12, output_tokens=6))


old = termios.tcgetattr(0)
tty.setraw(0)
try:
    print("\x1b[6nClaude Code Ready\r\n❯\u00a0", end="", flush=True)
    turn = 0
    if resume:
        with transcript.open() as existing:
            rows = [json.loads(line) for line in existing]
            turn = max(
                sum(r.get("subtype") == "turn_duration" for r in rows),
                sum(r.get("type") == "user" for r in rows),
            )
    history = []
    while True:
        turn += 1
        messages = [{"role": "user", "content": read_paste()}]
        record(type="user", message=messages[0])
        api_err_path = cfg / "api-error-once.json"
        if api_err_path.exists():
            api_err = json.loads(api_err_path.read_text())
            api_err_path.unlink()
            record(
                type="assistant",
                isApiErrorMessage=True,
                apiErrorStatus=api_err.get("status", 429),
                message={
                    "id": f"err_{turn}",
                    "model": "<synthetic>",
                    "role": "assistant",
                    "content": [{"type": "text", "text": api_err.get("message", "rate limited")}],
                },
            )
            print("\r\n❯\u00a0", end="", flush=True)
            continue
        while True:
            msg = reply(history + messages, turn)
            messages.append({"role": "assistant", "content": msg["content"]})
            calls = [b for b in msg["content"] if b["type"] == "tool_use"]
            delayed = calls and tool_reply.get("delayed")
            if not delayed:
                record(type="assistant", message=msg)
            if not calls:
                break
            queued = []
            results = [callback(call, queued) for call in calls]
            if delayed:
                # Force the transcript to arrive on resume, without racing a timer.
                record(type="assistant", message=msg)
            messages.append({"role": "user", "content": results + queued})
        if port.exists():
            history.extend(messages)
        record(type="system", subtype="turn_duration", durationMs=50)
        print("\r\n❯\u00a0", end="", flush=True)
finally:
    termios.tcsetattr(0, termios.TCSADRAIN, old)
