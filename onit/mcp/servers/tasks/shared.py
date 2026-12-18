"""
# Copyright 2025 Rowel Atienza. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

Shared utilities for MCP task servers.

Common helper functions and tool logic shared between the bash and filesystem
MCP servers. Server-specific behavior (path validation, command execution) is
injected via callable parameters so each server retains its own security model.
"""

import ipaddress
import json
import os
import re
import shlex
import socket
import tempfile
import urllib.parse
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable

import logging

logger = logging.getLogger(__name__)

# Default constants (servers may override via their own module-level values)
# 32k chars ≈ 8k tokens; the result store holds the rest behind a handle.
MAX_OUTPUT_SIZE = 32000

# How long a server holds an idle keep-alive connection open before closing it.
#
# uvicorn closes one after 5s by default and httpx expires a pooled connection
# after 5s as well, so both timers fire at the same mark.  When the gap between
# two tool calls lands near five seconds — an ordinary model turn — the client
# picks a connection it still believes is good, writes a POST into one the
# server has just sent a FIN for, and reads back nothing.  On the client that
# surfaces as "Error in post_writer ... httpx.ReadError", and it leaves the MCP
# session half-dead: its write stream closes while the SSE reader keeps running,
# so the client still reports itself connected.
#
# Holding the server end open far longer than any client will reuse a
# connection removes the overlap.  The client expires its own end early
# (_KEEPALIVE_EXPIRY in onit/type/tools.py) so nothing is left dangling.
KEEPALIVE_TIMEOUT = 300


def uvicorn_config(quiet: bool = True) -> Dict[str, Any]:
    """The uvicorn settings every OnIt MCP server runs with.

    Args:
        quiet: When True, silence the access log and drop uvicorn to warnings.

    Returns:
        Keyword settings for ``mcp.run(uvicorn_config=...)``.
    """
    config: Dict[str, Any] = {"timeout_keep_alive": KEEPALIVE_TIMEOUT}
    if quiet:
        config.update({"access_log": False, "log_level": "warning"})
    return config


# =============================================================================
# SHARED HELPER FUNCTIONS
# =============================================================================


def truncate_output(text: str, max_size: int = MAX_OUTPUT_SIZE) -> str:
    """Truncate output if it exceeds max size."""
    if len(text) > max_size:
        return text[:max_size] + f"\n\n... [OUTPUT TRUNCATED - {len(text)} bytes total]"
    return text


def secure_makedirs(dir_path: str) -> None:
    """Create directory with owner-only permissions (0o700)."""
    os.makedirs(dir_path, mode=0o700, exist_ok=True)


# ── SSRF guard ────────────────────────────────────────────────────────────────
# Model-supplied URLs are untrusted: a page can steer a fetch at the cloud
# metadata service (169.254.169.254), loopback, or RFC-1918 space. Shared here
# (moved from ui/api.py) so every server that fetches a URL uses the same
# screen. Two layers:
#   1. _url_shape_ok   — cheap structural screen (scheme, dotful host, literal
#                        private names). No network traffic.
#   2. _host_resolves_public — DNS resolution; every resolved address must be
#                        globally routable. Catches public-looking names that
#                        resolve inward (DNS-rebinding's first hop).
# Outbound fetches must go through safe_fetch(), which disables automatic
# redirects and re-screens every hop, so a public page cannot 302 its way
# inside.

_PRIVATE_HOST_RE = re.compile(
    r"^(localhost$|127\.|0\.|10\.|192\.168\.|169\.254\."
    r"|172\.(1[6-9]|2\d|3[01])\.|\[?::1\]?$|\[?f[cde])",
    re.IGNORECASE,
)


def _url_shape_ok(url: str) -> bool:
    """Cheap structural screen before any network probe."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    if parts.scheme not in ("http", "https"):
        return False
    host = parts.hostname or ""
    # A bare word ("manual") can't be a public site; dotless hosts are
    # either typos or internal names we refuse to probe anyway.
    if "." not in host:
        return False
    return not _PRIVATE_HOST_RE.match(host)


def _host_resolves_public(host: str) -> bool:
    """True only if *host* resolves exclusively to public IP addresses.

    The structural screen (_url_shape_ok) rejects literal private hosts, but a
    public-looking name can still resolve to a loopback, RFC-1918, link-local
    or otherwise reserved address (e.g. cloud metadata at 169.254.169.254).
    Resolving here and rejecting any non-global result closes that SSRF gap."""
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError, ValueError, OSError):
        return False
    if not infos:
        return False
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr.split("%")[0])
        except ValueError:
            return False
        # is_global alone: every reserved range is also non-global, so the
        # is_reserved conjunct added nothing — until Python 3.13 moved the
        # NAT64 prefix 64:ff9b::/96 into the reserved list.  On an IPv6-only
        # network every host resolves to a NAT64-synthesized address, so the
        # extra conjunct rejected the whole internet and every fetch died in
        # this guard.  NAT64 addresses are global and safe to fetch.
        if not ip.is_global:
            return False
    return True


def assert_public_url(url: str) -> None:
    """Raise ValueError when *url* may not be fetched: not http(s), a literal
    private host, or a name that resolves to any non-global address."""
    if not _url_shape_ok(url):
        raise ValueError(f"refused non-public URL: {url!r}")
    host = urllib.parse.urlsplit(url).hostname or ""
    if not _host_resolves_public(host):
        raise ValueError(f"refused URL whose host does not resolve public: {url!r}")


# requests is imported lazily so shared.py stays importable in servers that
# don't fetch (and in test sandboxes without the package).
try:
    import requests as _requests
    from requests import exceptions as _requests_exceptions

    _HAS_REQUESTS = True
except ImportError:  # pragma: no cover
    _requests = None
    _requests_exceptions = None
    _HAS_REQUESTS = False

_MAX_REDIRECT_HOPS = 5


def safe_fetch(method: str, url: str, timeout, **kwargs):
    """requests.request with the SSRF screen applied to the URL and to every
    redirect hop.

    Automatic redirects are disabled; each Location is re-screened with
    assert_public_url before the next request is issued, so a public page
    cannot 302 its way to loopback or the metadata service. Raises ValueError
    for a non-public URL and requests.exceptions.RequestException when a
    redirect is blocked or too deep."""
    if not _HAS_REQUESTS:
        raise RuntimeError("requests not installed")
    assert_public_url(url)
    kwargs.setdefault("allow_redirects", False)
    resp = _requests.request(method, url, timeout=timeout, **kwargs)
    hops = 0
    while resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
        hops += 1
        if hops > _MAX_REDIRECT_HOPS:
            raise _requests_exceptions.RequestException("too many redirects")
        loc = resp.headers.get("Location", "")
        if not loc:
            break
        next_url = urllib.parse.urljoin(resp.url, loc)
        assert_public_url(next_url)
        # 303 always becomes GET; 302 becomes GET unless it was a HEAD.
        if resp.status_code == 303 or (resp.status_code == 302 and method.upper() != "HEAD"):
            method = "GET"
            kwargs.pop("stream", None)
            kwargs.pop("data", None)
            kwargs.pop("json", None)
        resp = _requests.request(method, next_url, timeout=timeout, **kwargs)
    return resp


def validate_required(**kwargs) -> str:
    """Check for missing required arguments. Returns JSON error string or empty string."""
    missing = [name for name, value in kwargs.items() if value is None]
    if missing:
        return json.dumps(
            {"error": f"Missing required argument(s): {', '.join(missing)}.", "status": "error"}
        )
    return ""


def extract_pdf_text(file_path: str) -> str:
    """Extract text from PDF file."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)
        return "\n\n".join(pages)
    except ImportError:
        logger.warning("pypdf not installed")
        return ""
    except Exception as e:
        logger.error(f"Failed to read PDF: {e}")
        return ""


def extract_pdf_tables(file_path: str) -> List[Dict[str, Any]]:
    """Extract tables from PDF using pdfplumber."""
    tables = []
    try:
        import pdfplumber

        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                page_tables = page.extract_tables()
                for table_idx, table in enumerate(page_tables, 1):
                    if table and len(table) > 0:
                        headers = table[0] if table else []
                        rows = table[1:] if len(table) > 1 else []
                        tables.append(
                            {
                                "page": page_num,
                                "table_index": table_idx,
                                "headers": headers,
                                "rows": rows,
                                "row_count": len(rows),
                            }
                        )
        return tables
    except ImportError:
        logger.warning("pdfplumber not installed. Run: pip install pdfplumber")
        return []
    except Exception as e:
        logger.error(f"Failed to extract tables from PDF: {e}")
        return []


def extract_markdown_tables(content: str) -> List[Dict[str, Any]]:
    """Extract tables from markdown content."""
    tables = []
    table_pattern = r"(\|[^\n]+\|\n\|[-:\| ]+\|\n(?:\|[^\n]+\|\n)*)"

    matches = re.finditer(table_pattern, content)
    for idx, match in enumerate(matches, 1):
        table_text = match.group(1)
        lines = table_text.strip().split("\n")

        if len(lines) >= 2:
            headers = [cell.strip() for cell in lines[0].split("|")[1:-1]]
            rows = []
            for line in lines[2:]:
                cells = [cell.strip() for cell in line.split("|")[1:-1]]
                if cells:
                    rows.append(cells)

            tables.append(
                {
                    "table_index": idx,
                    "headers": headers,
                    "rows": rows,
                    "row_count": len(rows),
                    "raw": table_text,
                }
            )

    return tables


def get_file_content(file_path: str) -> tuple[str, str]:
    """Get file content and format. Returns (content, format)."""
    file_path = os.path.abspath(os.path.expanduser(file_path))

    if not os.path.isfile(file_path):
        return "", "error"

    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        return extract_pdf_text(file_path), "pdf"
    else:
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            if ext == ".md":
                return content, "markdown"
            else:
                return content, "text"
        except Exception as e:
            logger.error(f"Failed to read file: {e}")
            return "", "error"


# =============================================================================
# SHARED TOOL LOGIC
# =============================================================================

# Each function below implements the core logic of an MCP tool. The caller
# (bash or filesystem server) passes in its own _validate_read_path,
# _validate_dir_path, _run_command, etc. so security behaviour stays
# server-specific.


# Resource guards for the recursive grep. A model can point this tool at a
# huge tree (node_modules, model weights, data dumps); unbounded grep there
# has exhausted production servers. Three defenses, in order of impact:
#   1. HARD_RESULT_CAP — the model may pass max_results=100000; the server
#      clamps it so `head -n` stops the pipeline early.
#   2. -I (binary-files=without-match) — skips binaries instead of scanning
#      and printing "Binary file matches", which also avoids megabyte lines
#      from bundles (the 300-char clip below is the second line of defense).
#      The flag comes from scan_guard so the bash tool applies the same rule.
#   3. Excluded directories + nice — heavyweight dependency/cache dirs are
#      skipped even when not hidden, and grep runs at low CPU priority so a
#      worst-case scan cannot starve the host while it runs.
#   4. Network-mount refusal — a recursive scan of an NFS/CIFS tree streams
#      every byte over the link (one grep over /raid sustained ~300 MB/s and
#      slowed the whole host). nice/ionice cannot throttle that, so the scan
#      is refused unless the caller narrows the path or opts in.
from onit.mcp.servers.tasks.fs_guard import network_scan_refusal
from onit.mcp.servers.tasks.resource_guard import nice_prefix, rate_limit_prefix, scan_io_cap
from onit.mcp.servers.tasks.scan_guard import grep_binary_flags
from onit.mcp.servers.tasks.text_scope import include_shell_fragment

HARD_RESULT_CAP = 500
GREP_MAX_FILE_MB = 50
# Wall-clock ceiling for a recursive scan. A local scan of a sane tree
# finishes in seconds; anything still running after this is walking a tree
# nobody meant to walk, and the pipeline is killed rather than left to
# stream bytes for the rest of the turn.
GREP_TIMEOUT_S = 120
GREP_EXCLUDE_DIRS = (
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    "target",
    ".git",
    ".onit",
)


def search_directory_impl(
    directory: Optional[str],
    pattern: Optional[str],
    file_pattern: str,
    case_sensitive: bool,
    include_hidden: bool,
    max_results: int,
    validate_dir_path: Callable[[str], str],
    run_command: Callable[..., Dict[str, Any]],
    allow_network: bool = False,
    timeout: int = GREP_TIMEOUT_S,
) -> str:
    """Core logic for search_directory tool."""
    if err := validate_required(directory=directory, pattern=pattern):
        return err
    try:
        dir_path = validate_dir_path(directory)

        if not os.path.isdir(dir_path):
            return json.dumps(
                {
                    "error": f"Directory not found: {dir_path}",
                    "directory": directory,
                    "status": "error",
                }
            )

        if not allow_network:
            refusal = network_scan_refusal(dir_path, "search_directory")
            if refusal:
                return json.dumps(
                    {
                        "error": refusal,
                        "directory": dir_path,
                        "status": "refused",
                        "hint": "narrow the path, or pass allow_network=true",
                    }
                )

        # find prunes heavyweight directories (hidden dirs unless requested,
        # plus the known dependency/cache list), skips files larger than
        # GREP_MAX_FILE_MB, and feeds grep via NUL-delimited xargs so odd
        # filenames survive. -H keeps the "file:line:content" shape even when
        # grep is handed a single file. -I skips binaries: a checkpoint or a
        # .so cannot match a text pattern, so reading it buys nothing and
        # costs the bytes (see scan_guard). nice keeps a worst-case scan from
        # starving the host.
        max_results = max(1, min(int(max_results), HARD_RESULT_CAP))

        prune = r"-path '*/.*' -o -name .onit"
        if include_hidden:
            prune = r"-name .onit"
        for d in GREP_EXCLUDE_DIRS:
            if d == ".onit":
                continue
            prune += f" -o -name {shlex.quote(d)}"

        binary_flags = "".join(f.lstrip("-") for f in grep_binary_flags("grep"))
        # One bundle, no repeated letters: -n, -I, -E, -H, and -i when the
        # search is case-insensitive. Built as a set so re-running the guard
        # over this pipeline cannot produce -nIEHii. No hyphen inside the
        # bundle: BSD grep reads "-n-IEH" as the long option "--IEH".
        grep_flags = "".join(
            dict.fromkeys(["n", *binary_flags, "E", "H"] + ([] if case_sensitive else ["i"]))
        )
        # The limiter sits between find and grep: find's -print0 stream is
        # what carries the file *names*, so capping it bounds how fast grep
        # is fed, and grep's back-pressure bounds the reads. Without it a
        # text tree streams at whatever the device or link allows.
        #
        # The default scope is applied only when the caller asked for every
        # file ("*"). A caller who named a pattern has already chosen, and
        # adding --include on top would silently narrow their search.
        scope = include_shell_fragment() if file_pattern in ("*", "") else ""
        cmd = (
            f"{nice_prefix('find .')} \\( {prune} \\) -prune -o -type f "
            f"-size -{GREP_MAX_FILE_MB}M -name {shlex.quote(file_pattern or '*')} -print0 "
            f"| {rate_limit_prefix()}xargs -0 grep -{grep_flags} {scope}"
            f"-- {shlex.quote(pattern)} 2>/dev/null "
            f"| head -n {max_results}"
        )

        result = run_command(cmd, cwd=dir_path, timeout=timeout)

        if result.get("status") == "timeout":
            return json.dumps(
                {
                    "error": (
                        f"Search stopped after {timeout}s. The tree is too large to "
                        f"scan recursively — narrow the directory or the file_pattern."
                    ),
                    "directory": dir_path,
                    "pattern": pattern,
                    "status": "timeout",
                }
            )

        if result.get("status") == "error":
            return json.dumps(result)

        results = []
        output = result.get("stdout", "")

        if output:
            for line in output.split("\n"):
                if ":" in line:
                    parts = line.split(":", 2)
                    if len(parts) >= 3:
                        results.append(
                            {
                                "file": parts[0],
                                "line_number": int(parts[1]) if parts[1].isdigit() else parts[1],
                                # Clip the match line: a minified bundle or a
                                # data blob matched by a loose pattern can carry
                                # a megabyte on one line, and grep results are
                                # re-read, not quoted.  300 chars is a full
                                # sentence of context; the file is one read away.
                                "content": parts[2].strip()[:300],
                            }
                        )

        return json.dumps(
            {
                "results": results,
                "total_matches": len(results),
                "pattern": pattern,
                "directory": dir_path,
                "file_pattern": file_pattern,
                "truncated": len(results) >= max_results,
                # Say whether the read rate was actually bounded: a scan that
                # ran uncapped (no pv) should not look like one that was.
                "io_cap": scan_io_cap(),
                # And which files were eligible: a caller who got no match on
                # a tree full of exotic text formats needs to know the scan
                # was scoped, not that the pattern is absent.
                "scope": scope,
                "status": "success",
            }
        )

    except Exception as e:
        return json.dumps({"error": str(e), "directory": directory, "status": "error"})


def extract_tables_impl(
    path: Optional[str],
    table_index: Optional[int],
    output_format: str,
    validate_read_path: Callable[[str], str],
) -> str:
    """Core logic for extract_tables tool."""
    if err := validate_required(path=path):
        return err
    try:
        file_path = validate_read_path(path)

        if not os.path.isfile(file_path):
            return json.dumps(
                {"error": f"File not found: {file_path}", "path": path, "status": "error"}
            )

        ext = Path(file_path).suffix.lower()
        tables = []

        if ext == ".pdf":
            tables = extract_pdf_tables(file_path)
        elif ext in [".md", ".markdown"]:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            tables = extract_markdown_tables(content)
        else:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                tables = extract_markdown_tables(content)
            except Exception:
                return json.dumps(
                    {
                        "error": "File format not supported for table extraction",
                        "path": path,
                        "supported_formats": ["pdf", "md", "markdown"],
                        "status": "error",
                    }
                )

        if table_index is not None:
            if 1 <= table_index <= len(tables):
                tables = [tables[table_index - 1]]
            else:
                return json.dumps(
                    {
                        "error": f"Table index {table_index} out of range (1-{len(tables)})",
                        "total_tables": len(tables),
                        "status": "error",
                    }
                )

        if output_format == "markdown":
            md_tables = []
            for table in tables:
                headers = table.get("headers", [])
                rows = table.get("rows", [])

                if headers:
                    md = "| " + " | ".join(str(h) for h in headers) + " |\n"
                    md += "| " + " | ".join("---" for _ in headers) + " |\n"
                    for row in rows:
                        md += "| " + " | ".join(str(c) for c in row) + " |\n"
                    md_tables.append(
                        {
                            "table_index": table.get("table_index"),
                            "page": table.get("page"),
                            "markdown": md,
                        }
                    )
            tables = md_tables

        return json.dumps(
            {
                "tables": tables,
                "total_tables": len(tables),
                "file": file_path,
                "format": ext.lstrip("."),
                "status": "success",
            }
        )

    except Exception as e:
        return json.dumps({"error": str(e), "path": path, "status": "error"})


def find_files_impl(
    directory: str,
    name_pattern: Optional[str],
    file_type: Optional[str],
    max_depth: Optional[int],
    size_filter: Optional[str],
    modified_days: Optional[int],
    max_results: int,
    validate_dir_path: Callable[[str], str],
    run_command: Callable[..., Dict[str, Any]],
    allow_network: bool = False,
    timeout: int = GREP_TIMEOUT_S,
) -> str:
    """Core logic for find_files tool."""
    try:
        dir_path = validate_dir_path(directory)

        if not os.path.isdir(dir_path):
            return json.dumps(
                {
                    "error": f"Directory not found: {dir_path}",
                    "directory": directory,
                    "status": "error",
                }
            )

        if not allow_network:
            refusal = network_scan_refusal(dir_path, "find_files")
            if refusal:
                return json.dumps(
                    {
                        "error": refusal,
                        "directory": dir_path,
                        "status": "refused",
                        "hint": "narrow the path, or pass allow_network=true",
                    }
                )

        max_results = int(max_results)
        if max_results <= 0:
            max_results = 100

        if max_depth is not None:
            max_depth = int(max_depth)
            if max_depth < 0:
                return json.dumps({"error": "max_depth must be non-negative", "status": "error"})

        if modified_days is not None:
            modified_days = int(modified_days)
            if modified_days < 0:
                return json.dumps(
                    {"error": "modified_days must be non-negative", "status": "error"}
                )

        allowed_file_types = {"f", "d", "l", "b", "c", "p", "s"}
        if file_type and file_type not in allowed_file_types:
            return json.dumps(
                {
                    "error": f"Invalid file_type: {file_type}. Must be one of: {', '.join(sorted(allowed_file_types))}",
                    "status": "error",
                }
            )

        if size_filter and not re.match(r"^[+-]?\d+[bcwkMG]?$", size_filter):
            return json.dumps(
                {
                    "error": f"Invalid size_filter: {size_filter}. Expected format: [+-]N[bcwkMG]",
                    "status": "error",
                }
            )

        cmd_parts = ["find", shlex.quote(dir_path)]

        # find_files returns names, not contents, so it never reads a file's
        # bytes -- there is nothing for a binary skip to save here. It still
        # gets the same directory pruning as the grep scan, so a walk of a
        # project tree does not descend into node_modules/.git/venv, which is
        # where the entry count (and the stat calls) actually go.
        prune = ["-name .onit"]
        for d in GREP_EXCLUDE_DIRS:
            if d != ".onit":
                prune += ["-o", "-name", shlex.quote(d)]
        cmd_parts.append(f"\\( {' '.join(prune)} \\) -prune -o")

        if max_depth is not None:
            cmd_parts.append(f"-maxdepth {max_depth}")

        if file_type:
            cmd_parts.append(f"-type {file_type}")

        if name_pattern:
            cmd_parts.append(f"-name {shlex.quote(name_pattern)}")

        if size_filter:
            cmd_parts.append(f"-size {size_filter}")

        if modified_days is not None:
            cmd_parts.append(f"-mtime -{modified_days}")

        cmd = " ".join(cmd_parts) + f" 2>/dev/null | head -n {max_results}"

        result = run_command(cmd, cwd=dir_path, timeout=timeout)

        if result.get("status") == "timeout":
            return json.dumps(
                {
                    "error": (
                        f"Search stopped after {timeout}s. The tree is too large to "
                        f"walk recursively — narrow the directory or set max_depth."
                    ),
                    "directory": dir_path,
                    "status": "timeout",
                }
            )

        if result.get("status") == "error":
            return json.dumps(result)

        output = result.get("stdout", "")
        files = [f.strip() for f in output.split("\n") if f.strip()]

        file_info = []
        for f in files:
            try:
                stat = os.stat(f)
                file_info.append(
                    {
                        "path": f,
                        "name": os.path.basename(f),
                        "size_bytes": stat.st_size,
                        "is_dir": os.path.isdir(f),
                    }
                )
            except Exception:
                file_info.append({"path": f, "name": os.path.basename(f)})

        return json.dumps(
            {
                "files": file_info,
                "total_files": len(file_info),
                "directory": dir_path,
                "pattern": name_pattern,
                "truncated": len(files) >= max_results,
                "status": "success",
            }
        )

    except Exception as e:
        return json.dumps({"error": str(e), "directory": directory, "status": "error"})


def transform_text_impl(
    input_text: Optional[str],
    operation: Optional[str],
    expression: Optional[str],
    is_file: bool,
    data_path: str,
    validate_read_path: Callable[[str], str],
    run_command: Callable[..., Dict[str, Any]],
) -> str:
    """Core logic for transform_text tool."""
    if err := validate_required(input_text=input_text, operation=operation, expression=expression):
        return err
    try:
        if operation not in ["sed", "awk", "tr"]:
            return json.dumps(
                {
                    "error": f"Invalid operation: {operation}. Use 'sed', 'awk', or 'tr'",
                    "status": "error",
                }
            )

        temp_path = None
        if is_file:
            file_path = validate_read_path(input_text)
            if not os.path.isfile(file_path):
                return json.dumps({"error": f"File not found: {file_path}", "status": "error"})
            input_source = f"cat {shlex.quote(file_path)}"
        else:
            tmp_dir = os.path.join(os.path.abspath(os.path.expanduser(data_path)), "tmp")
            secure_makedirs(tmp_dir)
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False, dir=tmp_dir
            ) as f:
                f.write(input_text)
                temp_path = f.name
            os.chmod(temp_path, 0o600)
            input_source = f"cat {shlex.quote(temp_path)}"

        if operation == "sed":
            cmd = f"{input_source} | sed {shlex.quote(expression)}"
        elif operation == "awk":
            cmd = f"{input_source} | awk {shlex.quote(expression)}"
        elif operation == "tr":
            try:
                tr_args = shlex.split(expression)
                quoted_tr_args = " ".join(shlex.quote(arg) for arg in tr_args)
                cmd = f"{input_source} | tr {quoted_tr_args}"
            except ValueError as e:
                return json.dumps({"error": f"Invalid tr expression: {e}", "status": "error"})

        result = run_command(cmd)

        if not is_file and temp_path:
            try:
                os.unlink(temp_path)
            except Exception:
                pass

        if result.get("status") == "error":
            return json.dumps(result)

        output = truncate_output(result.get("stdout", ""))

        return json.dumps(
            {
                "output": output,
                "operation": operation,
                "expression": expression,
                "status": "success",
            }
        )

    except Exception as e:
        return json.dumps({"error": str(e), "operation": operation, "status": "error"})


def get_document_context_impl(
    path: Optional[str],
    query: Optional[str],
    keywords: Optional[str],
    context_chars: int,
    max_sections: int,
    validate_read_path: Callable[[str], str],
) -> str:
    """Core logic for get_document_context tool."""
    if err := validate_required(path=path, query=query):
        return err
    try:
        file_path = validate_read_path(path)

        if not os.path.isfile(file_path):
            return json.dumps(
                {"error": f"File not found: {file_path}", "path": path, "status": "error"}
            )

        content, file_format = get_file_content(file_path)

        if file_format == "error" or not content:
            return json.dumps({"error": "Failed to read file", "path": path, "status": "error"})

        search_terms = set()

        stopwords = {
            "the",
            "and",
            "for",
            "are",
            "but",
            "not",
            "you",
            "all",
            "can",
            "had",
            "her",
            "was",
            "one",
            "our",
            "out",
            "has",
            "have",
            "been",
            "what",
            "when",
            "where",
            "which",
            "who",
            "how",
            "this",
            "that",
            "with",
            "from",
            "they",
            "will",
            "would",
            "there",
            "their",
        }

        for word in re.findall(r"\b\w+\b", query.lower()):
            if len(word) > 3 and word not in stopwords:
                search_terms.add(word)

        if keywords:
            for kw in keywords.split(","):
                kw = kw.strip().lower()
                if kw:
                    search_terms.add(kw)

        if not search_terms:
            search_terms = {w.lower() for w in query.split() if len(w) > 2}

        matches = []
        content_lower = content.lower()

        for term in search_terms:
            for match in re.finditer(re.escape(term), content_lower):
                matches.append({"position": match.start(), "term": term})

        matches.sort(key=lambda x: x["position"])

        sections = []
        used_ranges = []

        for match in matches:
            pos = match["position"]

            is_covered = any(start <= pos <= end for start, end in used_ranges)
            if is_covered:
                continue

            start = max(0, pos - context_chars // 2)
            end = min(len(content), pos + context_chars // 2)

            if start > 0:
                sentence_start = content.rfind(".", start - 100, start)
                if sentence_start > start - 100:
                    start = sentence_start + 1

            if end < len(content):
                sentence_end = content.find(".", end, end + 100)
                if sentence_end != -1:
                    end = sentence_end + 1

            section_content = content[start:end].strip()

            section_keywords = [t for t in search_terms if t in section_content.lower()]

            sections.append(
                {
                    "content": section_content,
                    "relevance_keywords": section_keywords,
                    "position": pos,
                    "char_range": [start, end],
                }
            )

            used_ranges.append((start, end))

            if len(sections) >= max_sections:
                break

        return json.dumps(
            {
                "sections": sections,
                "total_sections": len(sections),
                "query": query,
                "search_terms": list(search_terms),
                "file": file_path,
                "format": file_format,
                "status": "success",
            }
        )

    except Exception as e:
        return json.dumps({"error": str(e), "path": path, "status": "error"})


# =============================================================================
# EXTRACT PDF IMAGES
# =============================================================================


def extract_pdf_images_impl(
    pdf_path: Optional[str],
    output_dir: str,
    min_size: int,
    validate_read_path: Callable[[str], str],
    validate_write_path: Callable[[str], str],
    default_output_dir: str,
) -> str:
    """Core logic for extracting embedded images from a PDF.

    Lived in the web-search server, which meant the only tool that could reach
    it was the one that server exposed — so the consolidated ``read_file``
    could offer ``mode="images"`` and the bash server's could not, and the two
    read_file tools disagreed about what they accepted.  It is a document
    operation, not a web one; here both servers can offer the same contract.
    """
    if err := validate_required(pdf_path=pdf_path):
        return err
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return json.dumps(
            {"error": "PyMuPDF not installed. Run: pip install PyMuPDF", "pdf_path": pdf_path}
        )

    try:
        output_path = validate_write_path(output_dir) if output_dir else default_output_dir
        secure_makedirs(output_path)

        # Handle URL or local path
        if pdf_path.startswith(("http://", "https://")):
            # Imported here rather than at module scope: this module is also
            # the sandbox filesystem server's dependency, and it should not
            # acquire an HTTP stack just by being imported.
            from urllib.parse import urlparse

            assert_public_url(pdf_path)
            response = safe_fetch("GET", pdf_path, timeout=30)
            response.raise_for_status()
            expected = response.headers.get("Content-Length")
            if expected and len(response.content) < int(expected):
                return json.dumps(
                    {
                        "error": f"Incomplete PDF download "
                        f"({len(response.content)}/{expected} bytes)",
                        "pdf_path": pdf_path,
                    }
                )
            doc = fitz.open(stream=response.content, filetype="pdf")
            pdf_name = os.path.basename(urlparse(pdf_path).path) or "document"
        else:
            local_path = validate_read_path(pdf_path)
            if not os.path.exists(local_path):
                return json.dumps({"error": f"PDF not found: {local_path}"})
            doc = fitz.open(local_path)
            pdf_name = os.path.splitext(os.path.basename(local_path))[0]

        extracted_images = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images(full=True)

            for img_index, img_info in enumerate(image_list):
                xref = img_info[0]

                try:
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    width = base_image["width"]
                    height = base_image["height"]

                    # Skip small images (likely icons/artifacts)
                    if width < min_size or height < min_size:
                        continue

                    image_filename = f"{pdf_name}_p{page_num + 1}_img{img_index + 1}.{image_ext}"
                    image_path = os.path.join(output_path, image_filename)

                    # Owner-only permissions
                    fd = os.open(image_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                    with os.fdopen(fd, "wb") as f:
                        f.write(image_bytes)

                    extracted_images.append(
                        {
                            "path": image_path,
                            "width": width,
                            "height": height,
                            "format": image_ext,
                            "page": page_num + 1,
                        }
                    )

                except Exception:
                    # Skip images that can't be extracted
                    continue

        doc.close()

        return json.dumps(
            {
                "pdf_path": pdf_path,
                "output_dir": output_path,
                "images": extracted_images,
                "image_count": len(extracted_images),
                "status": "success" if extracted_images else "no images found",
            }
        )

    except Exception as e:
        return json.dumps({"error": str(e), "pdf_path": pdf_path, "status": "failed"})


# =============================================================================
# READ FILE  (one definition, registered by every server that offers it)
# =============================================================================

# The single description for the read_file tool.  Shared rather than written
# out per server on purpose: two servers offering the same name with different
# text is a tool-name collision to ToolRegistry, and a model shown two
# conflicting descriptions of one tool learns to guess at its parameters.
READ_FILE_DESCRIPTION = """Read a file or extract structured content from it.

Args:
- path: FULL absolute file path within the session working directory (required).
  Always use the complete path — never a relative one.
- mode: "text" (default), "tables", or "images"
  - "text"   : File content. Text files and PDFs; binary files return metadata.
  - "tables" : Extract tables from PDF or markdown. Structured rows/headers.
  - "images" : Extract embedded images from a PDF and save them locally.
- encoding: Text encoding for "text" mode
- max_chars: Max characters for "text" mode (no offset/limit paging — bound a
  large file with this)
- table_index: For "tables" — specific table (1-based, default: all)
- output_format: For "tables" — "json" or "markdown"
- output_dir: For "images" — directory to save extracted images
- min_size: For "images" — minimum image dimension in pixels
- data_path: Session working directory — set automatically by the harness; leave unset.

Returns JSON, varying by mode:
  text:   {content, path, size_bytes, format, status}
  tables: {tables, total_tables, file, format, status}
  images: {pdf_path, output_dir, images, image_count, status}"""

READ_FILE_MODES = ("text", "tables", "images")

# The single description for the serve tool.  Both servers that offer serve
# register the same name with the same signature, so per-server text would be
# the same tool-name collision READ_FILE_DESCRIPTION exists to prevent.
SERVE_DESCRIPTION = """Run anything that takes longer than a few minutes, in the background.

USE THIS INSTEAD OF bash for any command that may run past bash's 300-second
timeout — installs, builds, test suites, downloads — and for web servers and
daemons, which never exit on their own. A process started here is detached and
keeps running between tool calls; poll with "status" and "logs". Running such
a command through bash instead just burns the timeout and gets it killed
partway through.

Actions: start (launch; returns name, pid, log paths), stop, status, logs,
list, restart (stop then re-start using the saved command).

Args:
- action  : "start"|"stop"|"status"|"logs"|"list"|"restart" (required)
- command : Shell command — required for "start" (e.g., "uvicorn main:app --port 8080")
- name    : Label used to reference the process later
- pid     : Alternative to name for stop/status/logs
- cwd     : Working directory for the process
- lines   : Log lines to return for "logs"
- data_path : Session working directory — set automatically by the harness; leave unset.

A command that finishes on its own reports status "stopped" — that means done,
not failed. To know whether it succeeded, append "echo EXIT=$?" to the command
and read the log tail once status is "stopped"."""

GITHUB_REPO_DESCRIPTION = """Create, get, list, fork, or delete GitHub repositories via the GitHub API.

Requires GITHUB_TOKEN (personal access token with repo scope).

Actions: create, get, list, fork, delete (admin).

Args:
- action      : "create"|"get"|"list"|"fork"|"delete" (required)
- name        : Repository name — required for get/fork/delete (owner/repo)
- description : Repository description (create only)
- private     : Make repo private (create only)
- auto_init   : Initialize with a README (create only)
- gitignore_template : e.g. "Python" (create only)
- license_template   : e.g. "mit" (create only)
- org         : Target an org instead of the user (create/list)
- per_page    : Results per page for list (max: 100)

Returns JSON: repo details for create/get/fork; list for list; status for delete."""


def read_file_impl(
    path: Optional[str],
    mode: str,
    encoding: str,
    max_chars: int,
    table_index: Optional[int],
    output_format: str,
    output_dir: str,
    min_size: int,
    *,
    read_text: Callable[..., str],
    extract_tables: Callable[..., str],
    extract_images: Callable[..., str],
) -> str:
    """Route a read_file call to the reader its ``mode`` asks for.

    The three readers are injected because each server jails paths its own
    way; the routing — which mode means which reader, and what an unknown mode
    does — is the part that has to be identical everywhere, so it lives here.
    """
    if err := validate_required(path=path):
        return err
    if mode == "text":
        return read_text(path=path, encoding=encoding, max_chars=max_chars)
    if mode == "tables":
        return extract_tables(path=path, table_index=table_index, output_format=output_format)
    if mode == "images":
        return extract_images(pdf_path=path, output_dir=output_dir, min_size=min_size)
    return json.dumps(
        {"error": f"Unknown mode '{mode}'. Use: {', '.join(READ_FILE_MODES)}", "status": "error"}
    )
