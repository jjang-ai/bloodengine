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
import signal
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
# How a process ends after terminate(). Windows has no signals: it ends the process with exit code 1.
TERMINATED = 1 if os.name == "nt" else -signal.SIGTERM
SUM = "What is 9 + 14? Answer with the number only."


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
            check(self.running(), "another server answered on this port")
            check(health.get("live_engine") is True, "the server runs without an engine, so the model didn't load")
            return
        raise Failed(f"no answer from the server within {self.timeout} s")

    def running(self):
        return self.process is not None and self.process.poll() is None

    def stop(self):
        if not self.running():
            return
        self.process.terminate()
        try:
            self.process.wait(15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise Failed("the server didn't stop within 15 s and was killed")

    def stop_cleanly(self):
        check(self.running(), f"the server had already ended with exit code {self.process.returncode}")
        self.stop()
        code = self.process.returncode
        check(code in (0, TERMINATED), f"the server crashed while stopping, exit code {code}")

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

    def lines(self, answer):
        """The lines of a stream. The socket's own limit starts again with every line, so this adds one for the whole."""
        end = time.monotonic() + self.timeout
        for line in answer:
            check(time.monotonic() < end, f"the stream didn't end within {self.timeout} s")
            yield line.decode().strip()


def test_chat(server):
    choice = server.chat(SUM)
    text = choice["message"]["content"]
    check("23" in text, f"expected 23, got {text[:200]!r}")
    check(choice["finish_reason"] == "stop", f"finish_reason is {choice['finish_reason']!r}, not 'stop'")


def test_stream(server):
    prompt = "Name ten animals, one per line."
    whole = server.chat(prompt)["message"]["content"]
    pieces, finish, done = [], None, False
    with server.open_chat(prompt, stream=True) as r:
        for line in server.lines(r):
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
    check(sum(map(bool, pieces)) > 1, "the whole answer came in one piece")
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
    # ignore_eos keeps the model writing, so a server that misses the cancel stays busy for much longer than 3 s.
    with server.open_chat("Count from 1 to 2000, one number per line.", stream=True, max_tokens=3500, ignore_eos=True) as r:
        pieces = 0
        for line in server.lines(r):
            pieces += line.startswith("data:")
            if pieces == 5:
                break
        check(pieces == 5, "the long answer ended before it could be cancelled")
    end = time.monotonic() + 3
    while server.health()["client_disconnects"] == before:
        check(time.monotonic() < end, "the server didn't notice the cancelled chat within 3 s")
        time.sleep(0.1)
    test_chat(server)


def test_restart(server):
    before = server.chat(SUM)["message"]["content"]
    server.stop_cleanly()
    server.start()
    after = server.chat(SUM)["message"]["content"]
    check(after == before, f"answered {before[:200]!r} before the restart and {after[:200]!r} after it")


STEPS = [("start", Server.start), ("chat", test_chat), ("stream", test_stream), ("tool call", test_tool_call),
         ("JSON schema", test_json_schema), ("cancel", test_cancel), ("restart", test_restart), ("stop", Server.stop_cleanly)]


def run_step(name, step, server):
    began = time.monotonic()
    try:
        step(server)
        error = ""
    except Failed as e:
        error = str(e)
    except Exception as e:  # a broken server can send anything, and each step must report it
        error = f"unexpected answer or lost connection: {e!r}"
    print(f"{'FAIL' if error else 'PASS'}  {name:<12} {time.monotonic() - began:5.1f} s  {error}".rstrip(), flush=True)
    return not error


def interrupted(signum, frame):
    raise SystemExit(128 + signum)  # so that main() still stops the server


def split_serve_args(text):
    """Split --serve-args, keeping backslashes in Windows paths."""
    if os.name != "nt":
        return shlex.split(text)
    args = shlex.split(text, posix=False)
    for i, arg in enumerate(args):
        if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in ("'", '"'):
            args[i] = arg[1:-1]
    return args


def main():
    parser = argparse.ArgumentParser(description="Test the chat server with a small real model.")
    parser.add_argument("--model", required=True, help=".gguf file or model folder")
    parser.add_argument("--engine", help="bloodengine program (default: ./bloodengine in the repository, then PATH)")
    parser.add_argument("--serve-args", default="", help='more arguments for serve, for example --serve-args="--spec off"')
    parser.add_argument("--timeout", type=int, default=120, help="seconds to wait for a start or an answer (default: 120)")
    args = parser.parse_args()

    built = os.path.join(ROOT, "bloodengine.exe" if os.name == "nt" else "bloodengine")
    engine = args.engine or (built if os.path.isfile(built) else shutil.which("bloodengine"))
    if not engine or not os.path.isfile(engine):
        parser.error("bloodengine wasn't found. Build it with: blood build bloodengine.cli.main -o ./bloodengine")
    if not os.path.exists(args.model):
        parser.error(f"there is no model at {args.model}")

    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):  # Windows has no SIGHUP
            signal.signal(getattr(signal, name), interrupted)
    with tempfile.NamedTemporaryFile("w", prefix="bloodengine-server-test-", suffix=".log", delete=False) as log:
        server = Server(os.path.abspath(engine), os.path.abspath(args.model), split_serve_args(args.serve_args), args.timeout, log)
        failed = 0
        try:
            for name, step in STEPS:
                if not run_step(name, step, server):
                    failed += 1
                    if name == "start" or server.process.poll() is not None:
                        print("The server isn't running, so the other steps were left out.")
                        break
        except SystemExit:
            print(f"Interrupted. The server log is {log.name}")
            raise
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
