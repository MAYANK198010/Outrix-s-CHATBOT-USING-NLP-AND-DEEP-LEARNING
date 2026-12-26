"""Phase 7.1: acquire pinned, reviewed corpus sources without executing them."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass, replace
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
MAX_CATEGORY = 32 * MIB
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
    topics: tuple = ()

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


# Phase 8.3: pinned additional public-domain editions. All 29 LICENSE.md blobs
# were verified identical to STANDARD_LICENSE and chapter paths checked.
NANO_V2_BOOKS = (
    ("h-g-wells-the-time-machine", "standardebooks/h-g-wells_the-time-machine",
     "fbd98543d4195ffdd8dbb90facb4309223bcb147", "H. G. Wells"),
    ("h-g-wells-the-invisible-man", "standardebooks/h-g-wells_the-invisible-man",
     "58775131dd1a3a1f55f871d9f4a01c18b5f0b482", "H. G. Wells"),
    ("kenneth-grahame-the-wind-in-the-willows", "standardebooks/kenneth-grahame_the-wind-in-the-willows",
     "719d61fdd8bc496b1ffb886f1fb759555e5e8375", "Kenneth Grahame"),
    ("stephen-leacock-sunshine-sketches-of-a-little-town", "standardebooks/stephen-leacock_sunshine-sketches-of-a-little-town",
     "448d70729dc973225f2b835237507a42bc0d0e7a", "Stephen Leacock"),
    ("frances-hodgson-burnett-a-little-princess", "standardebooks/frances-hodgson-burnett_a-little-princess",
     "abc4991b27ab7410904e528705ebf39bd73a1e54", "Frances Hodgson Burnett"),
    ("robert-louis-stevenson-treasure-island", "standardebooks/robert-louis-stevenson_treasure-island",
     "5fcd77dc7a3814c11d258ad2364b9303c387b687", "Robert Louis Stevenson"),
    ("george-eliot-silas-marner", "standardebooks/george-eliot_silas-marner",
     "15982d3197e8a06ab7f938be59529ec424e5742f", "George Eliot"),
    ("booker-t-washington-up-from-slavery", "standardebooks/booker-t-washington_up-from-slavery",
     "8c2a43f371e9ebff52aaed0bfc6b7fbbbb84950c", "Booker T. Washington"),
    ("mark-twain-the-adventures-of-tom-sawyer", "standardebooks/mark-twain_the-adventures-of-tom-sawyer",
     "ec755afdc6639a0141da9418a1b9574b73487752", "Mark Twain"),
    ("anthony-trollope-the-warden", "standardebooks/anthony-trollope_the-warden",
     "c0b132dc125b62c31f71fcda0af1f3476850e04e", "Anthony Trollope"),
    ("jane-austen-northanger-abbey", "standardebooks/jane-austen_northanger-abbey",
     "04dd8991635862573deae71bd05f6e8c0a06a720", "Jane Austen"),
    ("frances-hodgson-burnett-the-secret-garden", "standardebooks/frances-hodgson-burnett_the-secret-garden",
     "092c49544e2120ebbd6f5f3a270bacb919285015", "Frances Hodgson Burnett"),
    ("jane-austen-persuasion", "standardebooks/jane-austen_persuasion",
     "bfb6a80fb30d5f5925fcaffc451bb80ac18a9e07", "Jane Austen"),
    ("l-m-montgomery-anne-of-avonlea", "standardebooks/l-m-montgomery_anne-of-avonlea",
     "a33e1bf862eb5092a072dad08da1cd90dcdca293", "L. M. Montgomery"),
    ("l-m-montgomery-anne-of-green-gables", "standardebooks/l-m-montgomery_anne-of-green-gables",
     "ad1a2d7555fe1399a6ed380f7c3b4b8847b55cfc", "L. M. Montgomery"),
    ("jane-austen-sense-and-sensibility", "standardebooks/jane-austen_sense-and-sensibility",
     "e6aa99ad084e9c04464657f289be38852d9641b9", "Jane Austen"),
    ("thomas-hardy-far-from-the-madding-crowd", "standardebooks/thomas-hardy_far-from-the-madding-crowd",
     "0709d2384a1cd650c8d6b014b68b0bceef75f69a", "Thomas Hardy"),
    ("jane-austen-mansfield-park", "standardebooks/jane-austen_mansfield-park",
     "e868a48f290f017e071b9c26c3ea62a7dc618e23", "Jane Austen"),
    ("jane-austen-emma", "standardebooks/jane-austen_emma",
     "68be953da29805a3f0474027f65727c917064c03", "Jane Austen"),
    ("charles-dickens-oliver-twist", "standardebooks/charles-dickens_oliver-twist",
     "67f11fe3c47929935889ceccd635438abf6cb9b7", "Charles Dickens"),
    ("charles-dickens-great-expectations", "standardebooks/charles-dickens_great-expectations",
     "deff5fe62fd63779be728da541874268a0ba6458", "Charles Dickens"),
    ("charlotte-bronte-jane-eyre", "standardebooks/charlotte-bronte_jane-eyre",
     "6a2cb554ef80e6fd0882dcecab4fc06ce2298526", "Charlotte Brontë"),
    ("louisa-may-alcott-little-women", "standardebooks/louisa-may-alcott_little-women",
     "279cdbb9a6885afd1b1321d8c1b687d6448199cf", "Louisa May Alcott"),
    ("elizabeth-gaskell-north-and-south", "standardebooks/elizabeth-gaskell_north-and-south",
     "4d91d2441d622d658277657e9f7ddde07597eace", "Elizabeth Gaskell"),
    ("charles-darwin-the-voyage-of-the-beagle", "standardebooks/charles-darwin_the-voyage-of-the-beagle",
     "c475474cf0a2820b0a1de19b7256e8221b0406fe", "Charles Darwin"),
    ("anthony-trollope-barchester-towers", "standardebooks/anthony-trollope_barchester-towers",
     "f1fae00bebaf6cb7bb7ec3fd2b95c0409a8f1216", "Anthony Trollope"),
    ("george-eliot-middlemarch", "standardebooks/george-eliot_middlemarch",
     "2e392f168d49b54abfca7c2731a52847c5e96863", "George Eliot"),
    ("charles-dickens-david-copperfield", "standardebooks/charles-dickens_david-copperfield",
     "b0ee4276f9d8e9b736c2cc9d12d41c1abcd0796c", "Charles Dickens"),
    ("charles-dickens-bleak-house", "standardebooks/charles-dickens_bleak-house",
     "0c7fa087cd6e0641231680f0ac310042b4090693", "Charles Dickens"),
)
NANO_V2_CODE_DIRS = tuple(sorted(CODE_DIRS | {
    "backtracking", "bit_manipulation", "boolean_algebra", "conversions",
    "divide_and_conquer", "greedy_methods", "linear_algebra", "matrix",
    "geometry", "knapsack", "scheduling", "cellular_automata",
    "data_compression", "machine_learning", "neural_network",
}))
NANO_V2_SOURCES = SOURCES[:2] + tuple(
    Source(id, repo, revision, "english", "CC0-1.0",
           f"{author}; public-domain original; Standard Ebooks contributors (CC0 edition work).",
           STANDARD_LICENSE)
    for id, repo, revision, author in NANO_V2_BOOKS
) + (replace(SOURCES[-1], topics=NANO_V2_CODE_DIRS),)
COLLECTIONS = {"starter": SOURCES, "nano-v2": NANO_V2_SOURCES}


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "Unexpected archive redirect", headers, fp)


def download(source, destination, max_bytes=MAX_ARCHIVE):
    """Stream a fixed HTTPS registry URL to disk; reject redirects and excess bytes."""
    if source not in SOURCES + NANO_V2_SOURCES:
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
    return (len(parts) >= 2 and parts[0] in (source.topics or CODE_DIRS) and path.endswith(".py")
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
        raise ValueError("Category byte budget must be between 50,000 and 32 MiB")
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
    parser.add_argument("--collection", choices=tuple(COLLECTIONS), default="starter")
    parser.add_argument("--max-bytes-per-category", type=int, help="Default: 1 MB for starter, 32 MiB for nano-v2")
    parser.add_argument("--accept-reviewed-sources", action="store_true",
                        help="Acknowledge the pinned license review and remaining source/content review responsibility")
    args = parser.parse_args()
    sources = COLLECTIONS[args.collection]
    if args.list:
        print(json.dumps([{"id": s.id, "category": s.category, "license": s.license,
                           "origin": s.origin, "license_evidence": s.evidence,
                           "license_sha256": s.license_sha256} for s in sources], indent=2))
        return
    if not args.output or not args.accept_reviewed_sources:
        parser.error("--output and --accept-reviewed-sources are required; review --list and docs/phase7.1.md first")
    try:
        budget = args.max_bytes_per_category if args.max_bytes_per_category is not None else (1_000_000 if args.collection == "starter" else MAX_CATEGORY)
        print(json.dumps(acquire(args.output, budget, sources=sources), indent=2))
    except (OSError, ValueError, RuntimeError, HTTPException, zipfile.BadZipFile, KeyError) as exc:
        parser.exit(1, f"Acquisition failed: {exc}\n")


if __name__ == "__main__":
    main()
