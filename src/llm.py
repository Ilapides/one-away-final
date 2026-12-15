"""Thin Ollama client with an on-disk response cache.

Every request is cached under cache/llm/<key>.json, where the key is built from
(tag, prompt version, sample index) plus a hash of the full request payload, so a
re-run never re-queries unless the prompt (or model/options) actually changes.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .data import ROOT

CACHE_DIR = ROOT / "cache" / "llm"
EMB_CACHE_DIR = ROOT / "cache" / "emb"


def _candidate_hosts() -> list[str]:
    hosts = []
    if os.environ.get("OLLAMA_HOST"):
        h = os.environ["OLLAMA_HOST"]
        hosts.append(h if h.startswith("http") else f"http://{h}")
    hosts.append("http://localhost:11434")
    try:  # WSL NAT mode: Windows host is the default gateway
        gw = subprocess.run(["ip", "route"], capture_output=True, text=True).stdout.split()
        hosts.append(f"http://{gw[gw.index('via') + 1]}:11434")
    except Exception:
        pass
    try:  # WSL: Windows host is often the resolv.conf nameserver
        for line in open("/etc/resolv.conf"):
            if line.startswith("nameserver"):
                hosts.append(f"http://{line.split()[1]}:11434")
    except Exception:
        pass
    return hosts


_HOST: str | None = None
_SESSION = requests.Session()
_SESSION.trust_env = False  # proxy handling is decided explicitly in host()
_HOST_LOCK = threading.Lock()


def host() -> str:
    """Find a reachable Ollama server, directly or through $HTTP_PROXY.

    The explicit proxy fallback is for sandboxes whose NO_PROXY covers the
    Windows-host address but whose network is only reachable via the proxy.
    """
    global _HOST
    with _HOST_LOCK:
        return _HOST or _find_host()


def _find_host() -> str:
    global _HOST
    if _HOST is None:
        proxy = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
        routes = [None] + ([{"http": proxy}] if proxy else [])
        for h in _candidate_hosts():
            for proxies in routes:
                try:
                    if _SESSION.get(f"{h}/api/version", timeout=3, proxies=proxies).ok:
                        _SESSION.proxies = proxies or {}
                        _HOST = h
                        break
                except requests.RequestException:
                    continue
            if _HOST is not None:
                break
        if _HOST is None:
            raise RuntimeError(f"Ollama not reachable at any of {_candidate_hosts()}")
    return _HOST


def _post(path: str, payload: dict, retries: int = 4) -> dict:
    for attempt in range(retries):
        try:
            url = f"{host()}{path}"
            r = _SESSION.post(url, json=payload, timeout=600)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError


def chat(messages: list[dict], *, model: str, tag: str, prompt_version: str, sample: int = 0,
         temperature: float = 0.0, fmt: dict | str | None = None, num_predict: int = 2048) -> str:
    """Return the assistant message content, cached on disk."""
    options = {"temperature": temperature, "seed": sample, "num_predict": num_predict, "num_ctx": 4096}
    payload = {"model": model, "messages": messages, "stream": False, "options": options}
    if fmt is not None:
        payload["format"] = fmt
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    safe_tag = tag.replace("/", "_").replace(":", "_")
    path = CACHE_DIR / prompt_version / f"{safe_tag}__s{sample}__{digest}.json"
    if path.exists():
        return json.loads(path.read_text())["content"]
    t0 = time.time()
    resp = _post("/api/chat", payload)
    content = resp["message"]["content"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"payload": payload, "content": content, "seconds": time.time() - t0,
                               "eval_count": resp.get("eval_count")}))
    tmp.replace(path)
    return content


def embed(texts: list[str], *, model: str, prefix: str = "") -> list[list[float]]:
    """Embed a list of strings, caching each string's vector on disk."""
    out: list[list[float] | None] = [None] * len(texts)
    todo = []
    for i, t in enumerate(texts):
        key = hashlib.sha256(f"{model}|{prefix}{t}".encode()).hexdigest()[:20]
        p = EMB_CACHE_DIR / model.replace(":", "_") / f"{key}.json"
        if p.exists():
            out[i] = json.loads(p.read_text())
        else:
            todo.append((i, p))
    if todo:
        vecs = _post("/api/embed", {"model": model, "input": [prefix + texts[i] for i, _ in todo]})["embeddings"]
        for (i, p), v in zip(todo, vecs):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(v))
            out[i] = v
    return out  # type: ignore[return-value]


def parallel_map(fn, items, workers: int = 4):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))
