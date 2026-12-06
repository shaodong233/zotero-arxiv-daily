"""Recent digest delivery state; store keyed digests, not paper IDs or addresses."""

import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import unquote, urlsplit


_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5}|[a-z][a-z.\-]*/\d{7})(?:v\d+)?", re.I)
_RETENTION = 90 * 24 * 60 * 60


def canonical_arxiv_id(paper):
    if paper.source != "arxiv":
        return None
    for url in (paper.url, paper.pdf_url):
        if not url:
            continue
        parsed = urlsplit(url)
        if parsed.hostname not in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
            continue
        parts = unquote(parsed.path).strip("/").split("/", 1)
        if len(parts) == 2 and parts[0] in {"abs", "pdf", "html"}:
            if match := _ARXIV_ID.fullmatch(parts[1].removesuffix(".pdf")):
                return match[1].lower()
    return None


class DeliveryHistory:
    def __init__(self, path, secret, scope):
        self.path = Path(path)
        if not secret:
            raise ValueError("A delivery-history key is required when state is enabled")
        self.key = hmac.digest(secret.encode(), ("zotero-digest-v1\0" + scope).encode(), "sha256")
        try:
            with self.path.open() as stream:
                self.state = json.load(stream)
        except FileNotFoundError:
            self.state = {"version": 1, "papers": {}, "batches": {}}
        if self.state.get("version") != 1 or any(
            not isinstance(self.state.get(field), dict)
            or any(not isinstance(v, (int, float)) for v in self.state[field].values())
            for field in ("papers", "batches")
        ):
            raise ValueError("Invalid digest delivery history")
        self.now = int(time.time())
        for field in ("papers", "batches"):
            self.state[field] = {
                k: v for k, v in self.state[field].items() if v >= self.now - _RETENTION
            }

    def _digest(self, value):
        return hmac.new(self.key, value.encode(), hashlib.sha256).hexdigest()

    def _paper_key(self, paper):
        arxiv_id = canonical_arxiv_id(paper)
        return self._digest("paper:" + arxiv_id) if arxiv_id else None

    def candidates(self, papers):
        keys = [self._paper_key(paper) for paper in papers]
        # Unknown sources are allowed through and cannot suppress an entire mixed batch.
        batch = self._digest("batch:" + ",".join(sorted(set(keys)))) if keys and all(keys) else None
        if batch in self.state["batches"]:
            return [], batch
        seen = set(self.state["papers"])
        filtered = []
        for paper, key in zip(papers, keys):
            if key is None or key not in seen:
                filtered.append(paper)
                if key:
                    seen.add(key)
        return filtered, batch

    def record_delivery(self, papers, batch):
        for paper in papers:
            if key := self._paper_key(paper):
                self.state["papers"][key] = self.now
        if batch:
            self.state["batches"][batch] = self.now
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, separators=(",", ":")) + "\n")
        os.replace(temporary, self.path)
