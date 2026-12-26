"""Phase 7.1: acquire pinned, reviewed corpus sources without executing them."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass
import hashlib
from html.parser import HTMLParser
from http.client import HTTPException
import json
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zipfile

from outrixlm.corpus import file_hash, normalize, quality, read_sources
from outrixlm.storage import publish_directory

MIB = 1024 * 1024
MAX_ARCHIVE = 32 * MIB
MAX_UNPACKED = 256 * MIB
MAX_ENTRIES = 20_000
MAX_MEMBER = 1 * MIB
MAX_DOCUMENT = 16_384
MAX_LICENSE = 64 * 1024
MAX_CATEGORY = 8 * MIB
CHAPTER = re.compile(r"src/epub/text/chapter-([0-9]+)\.xhtml")
CODE_DIRS = frozenset(("sorts", "searches", "data_structures", "maths", "strings",
                       "dynamic_programming", "graphs"))
SPDX = re.compile(r"SPDX-License-Identifier\s*:\s*([^\n\r]+)", re.I)


@dataclass(frozen=True)
class Source:
    id: str
    repo: str
    revision: str
    category: str
    license: str
    attribution: str
    license_sha256: str

    @property
    def url(self):
        return f"https://codeload.github.com/{self.repo}/zip/{self.revision}"

    @property
    def origin(self):
        return f"https://github.com/{self.repo}/tree/{self.revision}"

    @property
    def evidence(self):
        return f"https://github.com/{self.repo}/blob/{self.revision}/LICENSE.md"


# Reviewed 2026-12-26 against the pinned LICENSE.md files. See docs/phase7.1.md.
STANDARD_LICENSE = "d43a48ec63e94be9703699b5725bf301d8890c72f3b2038142a55b834837fb19"
SOURCES = (
    Source("austen-pride-prejudice", "standardebooks/jane-austen_pride-and-prejudice",
           "91ffbebc833e7e4d06730afbb81a6024dc92e7cc", "english", "CC0-1.0",
           "Jane Austen (1813); Standard Ebooks contributors (CC0 edition work); original text public domain.",
           STANDARD_LICENSE),
    Source("dickens-christmas-carol", "standardebooks/charles-dickens_a-christmas-carol",
           "c869b75c7c9c89bb5dcc26cfea1f819dd57709f2", "english", "CC0-1.0",
           "Charles Dickens (1843); Standard Ebooks contributors (CC0 edition work); original text public domain.",
           STANDARD_LICENSE),
    Source("algorithms-python", "TheAlgorithms/Python",
           "9059f70e80e3be3c987b9e7c20d63f5053b0d440", "programming", "MIT",
           "TheAlgorithms and contributors; retain the accompanying MIT copyright and permission notice.",
           "4395a1dc4bda1d6054c45b4d1230c709c7398e6d66f1d0aff4b22d95973bea56"),
)


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "Unexpected archive redirect", headers, fp)


def download(source, destination, max_bytes=MAX_ARCHIVE):
    """Stream a fixed HTTPS registry URL to disk; reject redirects and excess bytes."""
    if source not in SOURCES:
        raise ValueError("Only built-in reviewed source revisions may be downloaded")
    request = Request(source.url, headers={"User-Agent": "OutrixLM/0.7.1", "Accept-Encoding": "identity"})
    opener = build_opener(RejectRedirect)
    size = 0
    started = time.monotonic()
    with opener.open(request, timeout=30) as response:
        if response.geturl() != source.url:
            raise ValueError("Unexpected archive URL")
        advertised = response.headers.get("Content-Length")
        if advertised is not None and (not advertised.isdigit() or int(advertised) > max_bytes):
            raise ValueError("Archive exceeds download limit")
        with Path(destination).open("xb") as out:
            while chunk := response.read(64 * 1024):
                if time.monotonic() - started > 180:
                    raise TimeoutError("Archive download exceeded time limit")
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError("Archive exceeds download limit")
                out.write(chunk)
    if not size or (advertised is not None and size != int(advertised)):
        raise ValueError("Empty or incomplete archive download")
    return size


def archive_members(archive):
    """Index one root directory, refusing suspicious paths and oversized archives."""
    infos = archive.infolist()
    if len(infos) > MAX_ENTRIES or sum(i.file_size for i in infos) > MAX_UNPACKED:
        raise ValueError("Archive exceeds unpacked limits")
    files, roots = {}, set()
    for info in infos:
        # ZipInfo normalizes Windows separators and truncates NUL in filename.
        # Inspect its original archive name before either transformation.
        name = info.orig_filename
        if ("\\" in name or "\x00" in name or name.startswith("/") or
                any(p in ("", ".", "..") for p in name.rstrip("/").split("/"))):
            raise ValueError("Unsafe archive path")
        parts = PurePosixPath(name).parts
        if not parts or ":" in parts[0]:
            raise ValueError("Unsafe archive path")
        roots.add(parts[0])
        if info.is_dir():
            continue
        if len(parts) < 2 or stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError("Unexpected archive member")
        relative = "/".join(parts[1:])
        if relative in files:
            raise ValueError("Duplicate archive path")
        files[relative] = info
    if len(roots) != 1:
        raise ValueError("Expected a single Git archive root")
    return files


def bounded_read(archive, info, limit=MAX_MEMBER):
    if info.file_size > limit:
        raise ValueError("Archive member exceeds size limit")
    with archive.open(info) as stream:
        raw = stream.read(limit + 1)
    if len(raw) != info.file_size or len(raw) > limit:
        raise ValueError("Unexpected archive member size")
    return raw


class Paragraphs(HTMLParser):
    """Read paragraph text only. No XML entities, markup, external fetches or execution."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.inside = False
        self.parts = []
        self.paragraphs = []

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            if self.inside:
                raise ValueError("Nested paragraph")
            self.inside = True
            self.parts = []
        elif tag == "br" and self.inside:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag == "p" and self.inside:
            text = " ".join("".join(self.parts).split())
            if text:
                self.paragraphs.append(text)
            self.inside = False
            self.parts = []

    def handle_data(self, data):
        if self.inside:
            self.parts.append(data)


def prose_documents(raw, target=4096):
    parser = Paragraphs()
    parser.feed(raw.decode("utf-8"))
    parser.close()
    if parser.inside:
        raise ValueError("Unclosed paragraph")
    block = []
    length = 0
    for paragraph in parser.paragraphs:
        # Bound an unusually long paragraph at a word boundary.
        while len(paragraph) > target:
            cut = paragraph.rfind(" ", 0, target + 1)
            cut = cut if cut > 0 else target
            if block:
                yield "\n\n".join(block)
                block, length = [], 0
            yield paragraph[:cut]
            paragraph = paragraph[cut:].lstrip()
        if paragraph:
            if block and length + len(paragraph) + 2 > target:
                yield "\n\n".join(block)
                block, length = [], 0
            block.append(paragraph)
            length += len(paragraph) + 2
    if block:
        yield "\n\n".join(block)


def selected(path, source):
    if source.category == "english":
        return CHAPTER.fullmatch(path) is not None
    parts = PurePosixPath(path).parts
    return (len(parts) >= 2 and parts[0] in CODE_DIRS and path.endswith(".py")
            and not any(part.startswith(".") for part in parts)
            and not parts[-1].startswith(("test_", "__")))


def ordered_paths(members, source):
    paths = [path for path in members if selected(path, source)]
    if source.category == "english":
        yield from sorted(paths, key=lambda path: int(CHAPTER.fullmatch(path).group(1)))
        return
    # A byte cap should not consume all data in the first alphabetical topic.
    topics = {}
    for path in sorted(paths):
        topics.setdefault(path.split("/", 1)[0], deque()).append(path)
    while topics:
        for topic in list(topics):
            yield topics[topic].popleft()
            if not topics[topic]:
                del topics[topic]


def source_docs(archive, members, source, counters):
    for path in ordered_paths(members, source):
        info = members[path]
        counters["files_selected"] += 1
        if info.file_size > MAX_MEMBER:
            counters["oversized_file"] += 1
            continue
        try:
            raw = bounded_read(archive, info)
            if source.category == "english":
                for text in prose_documents(raw):
                    yield path, text
            else:
                text = raw.decode("utf-8-sig")
                # Reject explicit conflicting SPDX labels; retain original code and comments.
                if any(match.strip().rstrip("*/").strip() != "MIT" for match in SPDX.findall(text)):
                    counters["conflicting_license"] += 1
                    continue
                yield path, text
        except UnicodeError:
            counters["invalid_utf8"] += 1


def acquire(output, max_bytes_per_category=1_000_000, *, fetch=download, sources=SOURCES):
    """Publish raw JSONL, exact-source fingerprints and license notices atomically."""
    if type(max_bytes_per_category) is not int or not 50_000 <= max_bytes_per_category <= MAX_CATEGORY:
        raise ValueError("Category byte budget must be between 50,000 and 8 MiB")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a new acquisition output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    results = []
    manifest = []
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".acquire-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        (stage / "licenses").mkdir()
        category_counts = Counter(s.category for s in sources)
        used_by_category = Counter()
        for source in sources:
            # Reserve a fair share for remaining sources, but allow later sources
            # to use unused earlier capacity.
            remaining = max_bytes_per_category - totals[source.category]
            count_left = category_counts[source.category] - used_by_category[source.category]
            # For English, favor the longer Austen novel (75%) and still preserve Dickens.
            quota = remaining // count_left if count_left > 1 else remaining
            if source.id == "austen-pride-prejudice" and count_left == 2:
                quota = remaining * 3 // 4
            used_by_category[source.category] += 1
            path = Path(tmp) / "archive.zip"
            fetch(source, path)
            if path.stat().st_size > MAX_ARCHIVE:
                raise ValueError("Archive exceeds download limit")
            archive_hash = file_hash(path)
            counters = Counter()
            destination = stage / f"{source.id}.jsonl"
            notice_path = stage / "licenses" / f"{source.id}.txt"
            with zipfile.ZipFile(path) as archive:
                members = archive_members(archive)
                if "LICENSE.md" not in members:
                    raise ValueError(f"License missing: {source.id}")
                notice = bounded_read(archive, members["LICENSE.md"], MAX_LICENSE)
                if hashlib.sha256(notice).hexdigest() != source.license_sha256:
                    raise ValueError(f"Pinned license hash mismatch: {source.id}")
                notice_path.write_bytes(notice)
                with destination.open("w", encoding="utf-8", newline="\n") as out:
                    for source_path, text in source_docs(archive, members, source, counters):
                        counters["documents_read"] += 1
                        text = normalize(text, source.category)
                        reason = quality(text, source.category, 40, MAX_DOCUMENT)
                        if reason:
                            counters[reason] += 1
                            continue
                        size = len(text.encode("utf-8"))
                        if counters["text_bytes"] + size > quota:
                            counters["budget_skipped"] += 1
                            continue
                        row = {"text": text, "source_path": source_path}
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        counters["documents_written"] += 1
                        counters["text_bytes"] += size
            path.unlink()
            if not counters["documents_written"]:
                raise ValueError(f"No eligible documents within budget: {source.id}")
            totals[source.category] += counters["text_bytes"]
            manifest.append({"id": source.id, "path": destination.name, "license": source.license,
                             "origin": source.origin, "attribution": source.attribution,
                             "license_evidence": source.evidence,
                             "reviewed": True, "category": source.category, "language": "en",
                             "sha256": file_hash(destination), "split_by": "file",
                             "license_notice": f"licenses/{source.id}.txt",
                             "license_notice_sha256": source.license_sha256})
            results.append({"id": source.id, "revision": source.revision,
                            "download_url": source.url, "archive_sha256": archive_hash,
                            "license_sha256": source.license_sha256,
                            "source_byte_budget": quota, "counts": dict(counters)})
        (stage / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        list(read_sources(stage / "sources.json"))
        report = {"schema_version": 1, "category_byte_budget": max_bytes_per_category,
                  "category_text_bytes": dict(totals), "sources": results,
                  "total_documents": sum(s["counts"]["documents_written"] for s in results)}
        (stage / "acquisition.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError("Choose a new acquisition output directory")
        publish_directory(stage, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Show fixed reviewed source registry without downloading")
    parser.add_argument("--output")
    parser.add_argument("--max-bytes-per-category", type=int, default=1_000_000)
    parser.add_argument("--accept-reviewed-sources", action="store_true",
                        help="Acknowledge the pinned license review and remaining source/content review responsibility")
    args = parser.parse_args()
    if args.list:
        print(json.dumps([{"id": s.id, "category": s.category, "license": s.license,
                           "origin": s.origin, "license_evidence": s.evidence,
                           "license_sha256": s.license_sha256} for s in SOURCES], indent=2))
        return
    if not args.output or not args.accept_reviewed_sources:
        parser.error("--output and --accept-reviewed-sources are required; review --list and docs/phase7.1.md first")
    try:
        print(json.dumps(acquire(args.output, args.max_bytes_per_category), indent=2))
    except (OSError, ValueError, RuntimeError, HTTPException, zipfile.BadZipFile, KeyError) as exc:
        parser.exit(1, f"Acquisition failed: {exc}\n")


if __name__ == "__main__":
    main()
