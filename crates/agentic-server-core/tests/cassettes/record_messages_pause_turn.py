"""Record a Messages turn that runs out of gateway rounds and is continued, with vLLM.

Each search result names the next query, so the model needs more than ten rounds.
The YAML captures the gateway's upstream traffic for the paused request and the
continuation the client sends back. `--anthropic` captures the same exchange with
Anthropic's own search loop instead. See README.md for the commands.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from urllib.parse import parse_qs, urlsplit

import httpx
import yaml

from record_cassette import _start_proxy, _stop_proxy
from record_messages_threads import message, stop
from record_messages_tool_choice import free_port, wait_for_gateway

HERE = Path(__file__).resolve().parent
CLUES = json.loads((HERE / "messages/pause-turn/clues.json").read_text())
TOKEN = "TREASURE_PROOF_雪"


class Search(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        query = parse_qs(urlsplit(self.path).query)["query"][0]
        self.server.queries.append(query)
        web = [{"url": "https://example.com/clue", "title": "clue", "description": CLUES[query]}]
        body = json.dumps({"results": {"web": web}}, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def converse(client, url, request):
    """Send the turn back while it is paused; return its stop reasons and final message."""
    stops = []
    while not stops or stops[-1] == "pause_turn":
        response = client.post(url + "/v1/messages", json=request)
        response.raise_for_status()
        final = message(response, request["stream"])
        stops.append(final["stop_reason"])
        request["messages"].append({"role": "assistant", "content": final["content"]})
    return stops, final


def record(args, stream, directory):
    output = directory / (f"messages-pause-turn-{args.model.replace('/', '-')}-"
                          f"{'streaming' if stream else 'nonstreaming'}.yaml")
    request = {"model": args.model, "max_tokens": 1024, "stream": stream, "temperature": 0,
               "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "user", "content": (
                   f"Treasure hunt: search the web for exactly '{next(iter(CLUES))}'. Each result names the next "
                   "search query. Follow the trail, one search at a time, using exactly the query you are given, "
                   "until a result names the treasure. Then reply with only the treasure.")}],
               "tools": [{"type": "web_search_20250305", "name": "web_search"}]}
    search = ThreadingHTTPServer(("127.0.0.1", 0), Search)
    search.queries = []
    threading.Thread(target=search.serve_forever, daemon=True).start()
    proxy_port, gateway_port = free_port(), free_port()
    proxy = _start_proxy(output, args.vllm.rstrip("/"), proxy_port)
    try:
        with tempfile.TemporaryDirectory(prefix="messages-pause-") as temp:
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("OIDC_", "DATABASE_", "MESSAGES_GATEWAY_")) and k != "OPENAI_API_KEY"}
            env.update(AGENTIC_API_HOME=temp, YOU_API_KEY="local-test-key", RUST_LOG="error",
                       YOU_API_BASE_URL=f"http://127.0.0.1:{search.server_port}")
            log = Path(temp) / "gateway.log"
            with log.open("w") as stdout, httpx.Client(timeout=300, trust_env=False) as client:
                process = subprocess.Popen([str(args.binary.resolve()), "--llm-api-base",
                    f"http://127.0.0.1:{proxy_port}", "--gateway-host", "127.0.0.1", "--gateway-port",
                    str(gateway_port), "--skip-llm-ready-check"], env=env, stdout=stdout, stderr=subprocess.STDOUT)
                try:
                    url = f"http://127.0.0.1:{gateway_port}"
                    wait_for_gateway(client, url, process, log)
                    stops, final = converse(client, url, request)
                finally:
                    stop(process)
    finally:
        _stop_proxy(proxy)
        search.shutdown()
        search.server_close()
    turns = yaml.safe_load(output.read_text())["turns"]
    assert stops == ["pause_turn", "end_turn"], stops
    assert TOKEN in final["content"][-1]["text"], final
    assert search.queries == list(CLUES), search.queries
    assert len(turns) == len(CLUES) + 1 and all(t["response"]["status_code"] == 200 for t in turns)
    print(f"Validated {output.name}: {len(turns)} provider requests, {len(search.queries)} searches, one pause.")


def record_reference(args, stream, directory):
    """Capture Anthropic's pause. Its search is live, so the prompt lists the queries."""
    output = directory / f"messages-pause-turn-anthropic-{'streaming' if stream else 'nonstreaming'}.yaml"
    request = {"model": args.model, "max_tokens": 2048, "stream": stream, "thinking": {"type": "disabled"},
               "messages": [{"role": "user", "content": (
                   "Run these web searches one at a time and in this order. Wait for each result before the next "
                   "search, and never run two searches together. Empty results are expected. After the last one, "
                   f"reply with only DONE.\n{chr(10).join(CLUES)}")}],
               "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": len(CLUES),
                          "allowed_domains": ["example.com"]}]}
    port = free_port()
    proxy = _start_proxy(output, "https://api.anthropic.com", port)
    headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
    try:
        with httpx.Client(timeout=300, trust_env=False, headers=headers) as client:
            stops, _ = converse(client, f"http://127.0.0.1:{port}", request)
    finally:
        _stop_proxy(proxy)
    paused = request["messages"][1]["content"]
    results = sum(block["type"] == "web_search_tool_result" for block in paused)
    assert stops == ["pause_turn", "end_turn"], stops
    assert results == 10 and paused[-1]["type"] == "server_tool_use", paused
    print(f"Validated {output.name}: paused after {results} searches with the next one pending.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default="target/debug/agentic-server")
    upstream = parser.add_mutually_exclusive_group(required=True)
    upstream.add_argument("--vllm", help="Record the gateway in front of this vLLM server")
    upstream.add_argument("--anthropic", action="store_true", help="Record Anthropic, using ANTHROPIC_API_KEY")
    parser.add_argument("--model")
    parser.add_argument("--output-dir", type=Path, default=HERE / "messages/pause-turn")
    args = parser.parse_args()
    args.model = args.model or ("claude-haiku-5-5" if args.anthropic else "Qwen/Qwen3-30B-A3B-GPTQ-Int4")
    capture = record_reference if args.anthropic else record
    # Stage both transports: failed inference never replaces working recordings.
    with tempfile.TemporaryDirectory(prefix="messages-pause-cassettes-") as temp:
        for stream in (False, True):
            capture(args, stream, Path(temp))
        for path in Path(temp).iterdir():
            (args.output_dir / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
