"""Minimal async client for llama.cpp's OpenAI-compatible server, with a disk cache.

Decoding is greedy (temperature 0) for solver calls, but batched inference can still
vary across calls. The cache reuses a stored output for each request key, while the
run's scorer retains its first score for each (artifact, item). Proposer calls use temperature > 0 and a seed field
in the key so distinct samples are cached separately.
"""
import asyncio
import hashlib
import json
import os
import re
import sqlite3
import threading
import time

import aiohttp

CACHE_PATH = os.environ.get("LLM_CACHE_PATH", os.path.join(os.path.dirname(__file__), "..", "results", "llm_cache.sqlite"))


class Cache:
    def __init__(self, path=CACHE_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=300)
        self.db.execute("PRAGMA busy_timeout=300000")  # many concurrent runs share this cache
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self.lock = threading.Lock()

    @staticmethod
    def key(*parts):
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()

    def _retry(self, fn):
        for attempt in range(30):
            try:
                with self.lock:
                    return fn()
            except sqlite3.OperationalError:  # locked by another process despite busy_timeout
                time.sleep(1 + attempt)
        with self.lock:
            return fn()

    def get(self, k):
        row = self._retry(lambda: self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone())
        return None if row is None else row[0]

    def put_many(self, items):
        self._retry(lambda: self.db.executemany("INSERT OR REPLACE INTO c VALUES (?,?)", items))


class LLM:
    def __init__(self, url, model_tag, concurrency=32, cache=None, model_name=None, api_key=None):
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.model_tag = model_tag
        self.model_name = model_name  # required by vLLM; ignored by llama-server
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.concurrency = concurrency
        self.cache = cache or Cache()
        self.stats = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}

    async def _call(self, session, system, user, max_tokens, temperature, seed):
        payload = {
            "messages": ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1.0 if temperature == 0 else 0.95,
            "seed": seed,
            "cache_prompt": True,
        }
        if self.model_name:
            payload["model"] = self.model_name
            if re.match(r"Qwen/Qwen3[.\-]", self.model_name):  # Qwen3.x: non-thinking mode (Qwen2.5 unaffected)
                payload["chat_template_kwargs"] = {"enable_thinking": False}
        for attempt in range(40):  # survives server restarts on a shared GPU (~10 min)
            try:
                async with self.sem:
                    async with session.post(self.url, json=payload, headers=self.headers,
                                            timeout=aiohttp.ClientTimeout(total=600)) as r:
                        d = await r.json()
                u = d.get("usage", {})
                self.stats["prompt_tokens"] += u.get("prompt_tokens", 0)
                self.stats["completion_tokens"] += u.get("completion_tokens", 0)
                return re.sub(r"^\s*<think>.*?</think>\s*", "", d["choices"][0]["message"]["content"] or "", flags=re.S)
            except Exception as e:  # server hiccup: back off and retry
                if attempt == 39:
                    raise
                await asyncio.sleep(min(20, 2 * (attempt + 1)))

    async def batch(self, requests, max_tokens=256, temperature=0.0):
        """requests: list of (system, user, seed). Returns list of completions (same order)."""
        keys = [Cache.key(self.model_tag, s, u, max_tokens, temperature, seed if temperature > 0 else 0)
                for s, u, seed in requests]
        out = [self.cache.get(k) for k in keys]
        todo = [i for i, o in enumerate(out) if o is None]
        self.stats["calls"] += len(requests)
        self.stats["cached"] += len(requests) - len(todo)
        if todo:
            self.sem = asyncio.Semaphore(self.concurrency)  # bound to the current loop
            t0 = time.time()
            async with aiohttp.ClientSession() as session:
                res = await asyncio.gather(*[
                    self._call(session, requests[i][0], requests[i][1], max_tokens, temperature, requests[i][2])
                    for i in todo])
            self.stats["seconds"] += time.time() - t0
            for i, r in zip(todo, res):
                out[i] = r
            self.cache.put_many([(keys[i], out[i]) for i in todo])
        return out


def run(coro):
    return asyncio.run(coro)
