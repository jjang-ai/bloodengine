#!/usr/bin/env python3
"""Server test with a small real model (docs/SERVER-TEST.md).

Starts `bloodengine serve` on a free local port and checks: start, chat, streaming,
a tool call, a JSON schema answer, cancel and restart. Stops the server it started.

  python3 scripts/server_test.py --model /path/to/model.gguf

Exit codes: 0 = every step passed, 1 = a step failed, 2 = wrong arguments.
Python 3.9+, standard library only.
"""

import argparse
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# A proxy set for the internet must not get the requests to this machine.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SUM = "What is 17 + 25? Answer with the number only."


class Failed(Exception):
    pass


def check(ok, message):
    if not ok:
        raise Failed(message)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, engine, model, serve_args, timeout, log):
        self.port = free_port()
        self.command = [engine, "serve", "--model", model, "--port", str(self.port),
                        "--max-batch", "1", "--max-context", "4096"] + serve_args
        self.timeout = timeout
        self.log = log
        self.process = None

    def start(self):
        # The engine library is looked up from the repository folder.
        self.process = subprocess.Popen(self.command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                        stdout=self.log, stderr=subprocess.STDOUT)
        end = time.monotonic() + self.timeout
        while time.monotonic() < end:
            code = self.process.poll()
            check(code is None, f"the server ended with exit code {code}")
            try:
                health = self.health()
            except (OSError, ValueError):
                time.sleep(0.2)
                continue
            check(health.get("live_engine") is True, "the server runs without an engine, so the model didn't load")
            return
        raise Failed(f"no answer from the server within {self.timeout} s")

    def stop(self):
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise Failed("the server didn't stop within 15 s and was killed")

    def health(self):
        with OPENER.open(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
            return json.load(r)

    def open_chat(self, prompt, **options):
        body = {"model": "test", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False}, **options}
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                         json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            return OPENER.open(request, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            raise Failed(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")

    def chat(self, prompt, **options):
        with self.open_chat(prompt, **options) as r:
            return json.load(r)["choices"][0]


def test_chat(server):
    choice = server.chat(SUM)
    text = choice["message"]["content"]
    check("42" in text, f"expected 42, got {text[:200]!r}")
    check(choice["finish_reason"] == "stop", f"finish_reason is {choice['finish_reason']!r}, not 'stop'")


def test_stream(server):
    whole = server.chat(SUM)["message"]["content"]
    pieces, finish, done = [], None, False
    with server.open_chat(SUM, stream=True) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            for choice in json.loads(data)["choices"]:
                pieces.append(choice["delta"].get("content") or "")
                finish = choice.get("finish_reason") or finish
    text = "".join(pieces)
    check(done, "the stream ended without [DONE]")
    check(finish == "stop", f"finish_reason is {finish!r}, not 'stop'")
    check(text.strip() == whole.strip(), f"streamed {text[:200]!r}, but {whole[:200]!r} without streaming")


def test_tool_call(server):
    tool = {"type": "function", "function": {
        "name": "get_weather", "description": "Get the weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    # With thinking off, Qwen3-1.7B writes the call as plain text, without its <tool_call> tags.
    choice = server.chat("What is the weather in Warsaw?", tools=[tool], tool_choice="required",
                         max_tokens=2000, chat_template_kwargs={})
    calls = choice["message"].get("tool_calls") or []
    check(len(calls) == 1, f"expected one tool call, got {json.dumps(choice)[:300]}")
    function = calls[0]["function"]
    check(function["name"] == "get_weather", f"called {function['name']!r}")
    arguments = json.loads(function["arguments"])
    check("warsaw" in str(arguments.get("city")).lower(), f"arguments are {arguments}")
    check(choice["finish_reason"] == "tool_calls", f"finish_reason is {choice['finish_reason']!r}, not 'tool_calls'")


def test_json_schema(server):
    # Fixed choices only: with a free number or text, a small model may write until the limit.
    # The prompt doesn't name the fields, so they can only come from the schema.
    schema = {"type": "object", "additionalProperties": False, "required": ["size", "capital"],
              "properties": {"size": {"type": "string", "enum": ["small", "large"]}, "capital": {"type": "boolean"}}}
    choice = server.chat("Tell me about Warsaw.", response_format={
        "type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": schema}})
    text = choice["message"]["content"]
    try:
        answer = json.loads(text)
    except ValueError:
        raise Failed(f"the answer isn't JSON: {text[:200]!r}")
    check(isinstance(answer, dict) and set(answer) == {"size", "capital"} and answer["size"] in ("small", "large")
          and isinstance(answer["capital"], bool), f"the answer doesn't fit the schema: {text[:200]!r}")


def test_cancel(server):
    before = server.health()["client_disconnects"]
    answer = server.open_chat("Count from 1 to 2000, one number per line.", stream=True, max_tokens=3500)
    for _ in range(12):
        check(answer.readline(), "the long answer ended before it could be cancelled")
    answer.close()
    end = time.monotonic() + 10
    while server.health()["client_disconnects"] == before:
        check(time.monotonic() < end, "the server didn't notice the cancelled chat within 10 s")
        time.sleep(0.1)
    test_chat(server)


def test_restart(server):
    before = server.chat(SUM)["message"]["content"]
    old = server.process.pid
    server.stop()
    server.start()
    check(server.process.pid != old, "the server wasn't restarted")
    after = server.chat(SUM)["message"]["content"]
    check(after == before, f"answered {before[:200]!r} before the restart and {after[:200]!r} after it")


STEPS = [("start", Server.start), ("chat", test_chat), ("stream", test_stream), ("tool call", test_tool_call),
         ("JSON schema", test_json_schema), ("cancel", test_cancel), ("restart", test_restart), ("stop", Server.stop)]


def run_step(name, step, server):
    began = time.monotonic()
    try:
        step(server)
        error = ""
    except Failed as e:
        error = str(e)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        error = f"unexpected answer or lost connection: {e!r}"
    print(f"{'FAIL' if error else 'PASS'}  {name:<12} {time.monotonic() - began:5.1f} s  {error}".rstrip(), flush=True)
    return not error


def main():
    parser = argparse.ArgumentParser(description="Test the chat server with a small real model.")
    parser.add_argument("--model", required=True, help=".gguf file or model folder")
    parser.add_argument("--engine", help="bloodengine program (default: ./bloodengine in the repository, then PATH)")
    parser.add_argument("--serve-args", default="", help='more arguments for serve, for example "--spec off"')
    parser.add_argument("--timeout", type=int, default=120, help="seconds to wait for a start or an answer (default: 120)")
    args = parser.parse_args()

    built = os.path.join(ROOT, "bloodengine")
    engine = args.engine or (built if os.path.isfile(built) else shutil.which("bloodengine"))
    if not engine or not os.path.isfile(engine):
        parser.error("bloodengine wasn't found. Build it with: blood build bloodengine.cli.main -o ./bloodengine")
    if not os.path.exists(args.model):
        parser.error(f"there is no model at {args.model}")

    with tempfile.NamedTemporaryFile("w", prefix="bloodengine-server-test-", suffix=".log", delete=False) as log:
        server = Server(os.path.abspath(engine), os.path.abspath(args.model), shlex.split(args.serve_args), args.timeout, log)
        failed = 0
        try:
            for name, step in STEPS:
                if not run_step(name, step, server):
                    failed += 1
                    if name == "start" or server.process.poll() is not None:
                        print("The server isn't running, so the other steps were left out.")
                        break
        finally:
            try:
                server.stop()
            except Failed as e:
                failed += 1
                print(f"FAIL  {e}")
    if failed:
        with open(log.name, errors="replace") as f:
            print(f"\nLast lines of the server log ({log.name}):\n" + "".join(f.readlines()[-15:]))
        return 1
    os.remove(log.name)
    print("All steps passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
