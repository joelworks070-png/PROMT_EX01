#!/usr/bin/env python3
"""
Exercise 1 — Console-Based Chatbot (Ollama local + OpenRouter cloud)

Features
--------
- Works with either OpenRouter API (cloud) or Ollama (local)
- Maintains chat history for contextual responses (in-memory + JSON file)
- Prints responses in a conversational format with simple colors
- Lightweight: only stdlib required (uses 'requests' if available; otherwise falls back to stdlib 'urllib')

Usage Examples
--------------
# OpenRouter (requires OPENROUTER_API_KEY env var)
$ export OPENROUTER_API_KEY=your_key_here
$ python console_chatbot_ex1.py --backend openrouter --model openai/gpt-3.5-turbo --session my_chat.json

# Ollama (requires local Ollama running and the model pulled)
$ ollama pull phi3:mini
$ python console_chatbot_ex1.py --backend ollama --model phi3:mini --session local_chat.json
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import sys
import textwrap
import time
from typing import List, Dict, Any, Optional

# Try 'requests' for convenience; fall back to urllib if not present
try:
    import requests  # type: ignore
except Exception:  # pragma: no cover
    requests = None
    import urllib.request
    import urllib.error

# -----------------------------
# Data models
# -----------------------------

@dataclasses.dataclass
class Message:
    role: str  # 'user' | 'assistant' | 'system'
    content: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Message":
        return Message(role=d["role"], content=d["content"])


class ChatHistory:
    def __init__(self):
        self.messages: List[Message] = []

    def add(self, role: str, content: str) -> None:
        self.messages.append(Message(role=role, content=content))

    def clear(self) -> None:
        self.messages.clear()

    def save(self, path: str) -> None:
        payload = {
            "version": 1,
            "saved_at": dt.datetime.utcnow().isoformat() + "Z",
            "messages": [m.to_dict() for m in self.messages],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        msgs = payload.get("messages", [])
        self.messages = [Message.from_dict(m) for m in msgs]


# -----------------------------
# LLM Backends
# -----------------------------

class LLMBackend:
    name = "base"

    def generate(self, history: ChatHistory) -> str:
        raise NotImplementedError


class OpenRouterBackend(LLMBackend):
    """Minimal REST client for OpenRouter."""

    name = "openrouter"

    def __init__(self, model: str = "openai/gpt-3.5-turbo", api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is required for OpenRouter backend.")

    @staticmethod
    def _http_post(url: str, headers: Dict[str, str], data: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(data).encode("utf-8")
        if requests:
            resp = requests.post(url, headers=headers, data=body, timeout=60)
            resp.raise_for_status()
            return resp.json()
        else:  # pragma: no cover
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=60) as r:  # nosec B310
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"OpenRouter HTTP error: {e.read().decode('utf-8')}")

    def generate(self, history: ChatHistory) -> str:
        msgs = [{"role": m.role, "content": m.content} for m in history.messages]

        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "http://localhost",   # required by OpenRouter
            "X-Title": "Console Chatbot",         # required by OpenRouter
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": msgs,
        }
        data = self._http_post(url, headers, payload)

        try:
            choice = data.get("choices", [])[0]
            return choice["message"]["content"].strip()
        except Exception as e:
            raise RuntimeError(f"Failed to parse OpenRouter response: {e}; raw={data}")


class OllamaBackend(LLMBackend):
    name = "ollama"

    def __init__(self, model: str = "phi3:mini", host: Optional[str] = None):
        self.model = model
        self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")

    @staticmethod
    def _http_post(url: str, headers: Dict[str, str], data: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(data).encode("utf-8")
        if requests:
            resp = requests.post(url, headers=headers, data=body, timeout=300)
            resp.raise_for_status()
            return resp.json()
        else:  # pragma: no cover
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=300) as r:  # nosec B310
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"Ollama HTTP error: {e.read().decode('utf-8')}")

    def generate(self, history: ChatHistory) -> str:
        url = f"{self.host}/api/chat"
        headers = {"Content-Type": "application/json"}
        msgs = [{"role": m.role, "content": m.content} for m in history.messages]
        payload = {
            "model": self.model,
            "messages": msgs,
            "stream": False,
        }
        data = self._http_post(url, headers, payload)
        try:
            msg = data.get("message", {})
            return msg.get("content", "").strip()
        except Exception as e:
            raise RuntimeError(f"Failed to parse Ollama response: {e}; raw={data}")


# -----------------------------
# UI helpers
# -----------------------------

def color(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m"


a_user = "36"       # cyan
an_assistant = "35"  # magenta
asys = "33"          # yellow
adim = "90"          # dim gray


def print_banner(backend: LLMBackend, model: str, session_path: Optional[str]):
    print(color("Chatbot Exercise 1", "1"))
    print(color(f"Backend: {backend.name} | Model: {model}", adim))
    if session_path:
        print(color(f"Session file: {session_path}", adim))
    print(color("Type /help for commands.", adim))


def format_wrap(text: str, width: int = 100) -> str:
    return "\n".join(textwrap.wrap(text, width=width)) if text else ""


def print_turn(role: str, text: str):
    prefix = "You" if role == "user" else ("Assistant" if role == "assistant" else "System")
    code = a_user if role == "user" else (an_assistant if role == "assistant" else asys)
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(color(f"{prefix} [{ts}]", code))
    print(format_wrap(text))
    print()


# -----------------------------
# Main REPL
# -----------------------------

BACKENDS = {
    "openrouter": OpenRouterBackend,
    "ollama": OllamaBackend,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Console Chatbot (OpenRouter or Ollama)")
    p.add_argument("--backend", choices=BACKENDS.keys(), default="ollama")
    p.add_argument("--model", default=None, help="Model name (e.g., openai/gpt-3.5-turbo or phi3:mini)")
    p.add_argument("--session", default=None, help="Path to JSON file to persist chat history")
    p.add_argument("--system", default=None, help="Optional system prompt to prime the assistant")
    return p.parse_args()


def build_backend(name: str, model: Optional[str]) -> LLMBackend:
    if name == "openrouter":
        return OpenRouterBackend(model=model or "openai/gpt-3.5-turbo")
    elif name == "ollama":
        return OllamaBackend(model=model or "phi3:mini")
    else:
        raise ValueError(f"Unknown backend: {name}")


def run():
    args = parse_args()
    backend = build_backend(args.backend, args.model)
    model_name = args.model or (backend.model if hasattr(backend, "model") else "")

    history = ChatHistory()
    if args.system:
        history.add("system", args.system)

    if args.session and os.path.exists(args.session):
        try:
            history.load(args.session)
        except Exception as e:
            print(color(f"Failed to load session file: {e}", "31"))

    print_banner(backend, model_name, args.session)

    # REPL Loop
    while True:
        try:
            user_in = input(color("You > ", a_user))
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        cmd = user_in.strip()
        if not cmd:
            continue

        # Commands
        if cmd == "/help":
            print("""
Commands:
  /new                 Clear in-memory history
  /save                Save history to --session file
  /load <file>         Load history from JSON file
  /switch <backend>    Switch to 'openrouter' or 'ollama'
  /model <name>        Change model name on current backend
  /exit                Quit
            """)
            continue
        if cmd == "/exit":
            print("Goodbye!")
            break
        if cmd == "/new":
            history.clear()
            if args.system:
                history.add("system", args.system)
            print(color("Started a fresh conversation.", adim))
            continue
        if cmd == "/save":
            if not args.session:
                print(color("No --session path provided.", "31"))
            else:
                try:
                    history.save(args.session)
                    print(color(f"Saved to {args.session}", adim))
                except Exception as e:
                    print(color(f"Failed to save: {e}", "31"))
            continue
        if cmd.startswith("/load "):
            _, path = cmd.split(" ", 1)
            try:
                history.load(path)
                print(color(f"Loaded {path}", adim))
                args.session = path
            except Exception as e:
                print(color(f"Failed to load: {e}", "31"))
            continue
        if cmd.startswith("/switch "):
            _, name = cmd.split(" ", 1)
            name = name.strip().lower()
            if name not in BACKENDS:
                print(color(f"Unknown backend '{name}'. Use: openrouter | ollama", "31"))
                continue
            backend = build_backend(name, None)
            model_name = backend.model if hasattr(backend, "model") else ""
            print(color(f"Switched to backend: {name} (model={model_name})", adim))
            continue
        if cmd.startswith("/model "):
            _, name = cmd.split(" ", 1)
            name = name.strip()
            backend = build_backend(backend.name, name)
            model_name = name
            print(color(f"Switched model to: {model_name}", adim))
            continue

        # Regular user message turn
        history.add("user", cmd)
        print_turn("user", cmd)

        # Call LLM
        try:
            start = time.time()
            reply = backend.generate(history)
            elapsed = time.time() - start
        except Exception as e:
            reply = f"Error from backend '{backend.name}': {e}"

        history.add("assistant", reply)
        print_turn("assistant", reply)

        # Auto-save if a session file is provided
        if args.session:
            try:
                history.save(args.session)
            except Exception as e:
                print(color(f"Auto-save failed: {e}", "31"))


if __name__ == "__main__":
    run()
