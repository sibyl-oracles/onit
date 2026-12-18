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

Web Search and Content MCP Server - Consolidated API

Search the web, fetch content, extract media, and get weather information.

Requires:
    pip install ddgs geopy requests beautifulsoup4 pypdf PyMuPDF python-dateutil

    Environment variables:
    - OPENWEATHER_API_KEY or OPENWEATHERMAP_API_KEY for weather data

4 Core Tools:
1. search - Unified web search (news or general)
2. fetch_content - Extract content and media URLs from any webpage
3. get_weather - Weather with automatic location detection
4. extract_pdf_images - Extract images from PDF files
"""

import os
import re
import json
import time
import hashlib
import mimetypes
import tempfile
import requests
from typing import Optional
from io import BytesIO
from bs4 import BeautifulSoup
from datetime import datetime
from dateutil import parser
from urllib.parse import urljoin, urlparse
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from fastmcp import FastMCP

from onit.mcp.servers.tasks.shared import (
    assert_public_url,
    extract_pdf_images_impl,
    safe_fetch,
    uvicorn_config,
)

from .web_search import WebSearch

import logging

logging.basicConfig(level=logging.ERROR, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

try:
    from ddgs import DDGS

    logging.getLogger("primp").setLevel(logging.WARNING)
except ImportError:
    raise ImportError("`ddgs` not installed. Please install using `pip install ddgs`")

try:
    from geopy.geocoders import Nominatim
except ImportError:
    raise ImportError("`geopy` not installed. Please install using `pip install geopy`")

# Get OpenWeather API key from environment
openweather_api_key = os.environ.get("OPENWEATHER_API_KEY") or os.environ.get(
    "OPENWEATHERMAP_API_KEY"
)

mcp = FastMCP("Web Search MCP Server")

# Constants
CONNECT_TIMEOUT = 10
READ_TIMEOUT = 60
MAX_SIZE = 5 * 1024 * 1024  # 5MB limit

# Data path for file creation (set via options['data_path'] in run())
# All file writes are confined to this directory. Never use home folder.
DATA_PATH = os.path.join(tempfile.gettempdir(), "onit", "data")
DEFAULT_MEDIA_DIR = None  # Set in run() based on DATA_PATH

# Common image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg", ".ico"}
VIDEO_EXTENSIONS = {".mp4", ".webm", ".ogg", ".mov", ".avi"}

# Preferred extensions for common Content-Types (mimetypes.guess_extension can
# return oddities like '.jpe' for image/jpeg depending on the platform)
CONTENT_TYPE_EXTENSIONS = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/svg+xml": ".svg",
    "image/bmp": ".bmp",
    "application/pdf": ".pdf",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "text/html": ".html",
    "text/plain": ".txt",
}


def _secure_makedirs(dir_path: str) -> None:
    """Create directory with owner-only permissions (0o700)."""
    os.makedirs(dir_path, mode=0o700, exist_ok=True)


def _validate_required(**kwargs) -> str:
    """Check for missing required arguments. Returns JSON error string or empty string."""
    missing = [name for name, value in kwargs.items() if value is None]
    if missing:
        return json.dumps(
            {"error": f"Missing required argument(s): {', '.join(missing)}.", "status": "error"}
        )
    return ""


def _in_container() -> bool:
    """True when running inside the onit container (ONIT_CONTAINER=1). In that
    case the container is the filesystem boundary, so DATA_PATH-only path
    allowlists are relaxed."""
    return os.environ.get("ONIT_CONTAINER") == "1"


def _session_base(data_path: str | None = None) -> str:
    """Resolve the jail root for a tool call.

    ``data_path`` is the session working directory injected by the OnIt
    harness (it overwrites any model-supplied value, so it is trusted). It
    must live inside the server-wide DATA_PATH so one session cannot reach a
    sibling session's folder. Falls back to DATA_PATH when absent."""
    abs_data = os.path.realpath(os.path.expanduser(DATA_PATH))
    if not data_path:
        return abs_data
    base = os.path.realpath(os.path.expanduser(data_path))
    if _in_container():
        return base
    if base != abs_data and not base.startswith(abs_data + os.sep):
        raise ValueError(
            f"data_path must be within the server data directory {abs_data}. Got: {base}"
        )
    return base


def _validate_write_path(file_path: str, base: str | None = None) -> str:
    """Validate that the write path is within the jail root (the per-session
    ``base`` when given, else DATA_PATH). Returns absolute path.
    Raises ValueError if outside allowed directory."""
    abs_path = os.path.realpath(os.path.expanduser(file_path))
    if _in_container():
        return abs_path
    abs_data = base or os.path.realpath(os.path.expanduser(DATA_PATH))
    if not abs_path.startswith(abs_data + os.sep) and abs_path != abs_data:
        raise ValueError(f"Write path must be within: {abs_data}. Got: {abs_path}")
    return abs_path


def _validate_read_path(file_path: str, base: str | None = None) -> str:
    """Validate that the read path is within the jail root (the per-session
    ``base`` when given, else DATA_PATH). Returns absolute path.
    Raises ValueError if outside allowed directory."""
    abs_path = os.path.realpath(os.path.expanduser(file_path))
    if _in_container():
        return abs_path
    abs_data = base or os.path.realpath(os.path.expanduser(DATA_PATH))
    if not abs_path.startswith(abs_data + os.sep) and abs_path != abs_data:
        raise ValueError(f"Read access denied. Path must be within: {abs_data}. Got: {abs_path}")
    return abs_path


def _get_media_dir(base: str | None = None) -> str:
    """Get the media directory path within the jail root."""
    root = base or os.path.abspath(os.path.expanduser(DATA_PATH))
    return os.path.join(root, "media")


def _get_session():
    """Create a requests session with retry logic."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
    )
    adapter = HTTPAdapter(max_retries=Retry(total=2, backoff_factor=0.5))
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _read_pdf(url: str) -> str:
    """Extract text content from a PDF URL."""
    try:
        assert_public_url(url)
        response = safe_fetch("GET", url, timeout=READ_TIMEOUT, stream=True)
        response.raise_for_status()

        # Refuse before buffering.  response.content would pull the whole body
        # into memory first, so a large PDF (or a hostile endpoint) could
        # exhaust it before any size check ran.
        expected = response.headers.get("Content-Length")
        if expected and int(expected) > MAX_SIZE:
            return f"Error reading PDF: file too large ({expected} bytes)"

        body = bytearray()
        for chunk in response.iter_content(chunk_size=8192):
            if not chunk:
                continue
            body.extend(chunk)
            if len(body) > MAX_SIZE:
                return f"Error reading PDF: file too large (exceeded {MAX_SIZE} bytes)"
        body = bytes(body)

        # Verify download is complete if Content-Length was provided
        if expected and len(body) < int(expected):
            return f"Error reading PDF: incomplete download ({len(body)}/{expected} bytes)"

        from pypdf import PdfReader

        pdf_file = BytesIO(body)
        reader = PdfReader(pdf_file)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return text.strip()[:24000]
    except requests.exceptions.RequestException:
        return "Error reading PDF: request failed (network error; details withheld)"
    except Exception as e:
        return f"Error reading PDF: {_redact_secrets(str(e))[:200]}"


def _get_location_from_ip():
    """Get location from IP address.

    Uses an https-capable provider (geojs.io) so the user's IP is never sent
    in cleartext to a third party. ip-api.com's free tier is http-only, which
    disclosed the user's IP on every place-less weather call."""
    try:
        response = requests.get("https://get.geojs.io/v1/ip/geo.json", timeout=5)
        data = response.json()
        lat = data.get("latitude")
        lon = data.get("longitude")
        if lat is not None and lon is not None:
            return (float(lat), float(lon), data.get("city"), data.get("country"))
    except Exception:
        pass
    return None, None, None, None


def _get_coordinates(place_name: str):
    """Get coordinates from place name."""
    try:
        geolocator = Nominatim(user_agent="weather_app")
        location = geolocator.geocode(place_name)
        if location:
            return location.latitude, location.longitude, location.address
    except Exception:
        pass
    return None, None, None


_APPID_RE = re.compile(r"(appid=)[^&\s'\"]+", re.IGNORECASE)


def _redact_secrets(text: str) -> str:
    """Strip API keys from anything that might echo a request URL.

    OpenWeather's appid rides in the query string, and requests exceptions
    embed the full URL — so an error message can carry the key into the tool
    result and from there into the conversation. Redact the parameter value
    wherever it appears."""
    return _APPID_RE.sub(r"\1***", text or "")


def _safe_error(e: Exception, prefix: str) -> str:
    """Fixed-shape error for weather failures: exception class + redacted
    message, never a raw str(e) of a request exception (which embeds the
    authenticated URL)."""
    msg = _redact_secrets(str(e))
    # requests exceptions embed the full request URL; keep only the class
    # name and a short generic cause.
    if isinstance(e, requests.exceptions.RequestException):
        return f"{prefix}: {type(e).__name__} (network or API error; details withheld)"
    return f"{prefix}: {msg[:200]}"


def _extract_media_urls(soup: BeautifulSoup, base_url: str) -> dict:
    """Extract image and video URLs from parsed HTML."""
    images = []
    videos = []

    # Extract images
    for img in soup.find_all("img"):
        src = img.get("src") or img.get("data-src") or img.get("data-lazy-src")
        if src:
            full_url = urljoin(base_url, src)
            # Filter out tiny images, icons, trackers
            width = img.get("width", "999")
            height = img.get("height", "999")
            try:
                if int(width) < 50 or int(height) < 50:
                    continue
            except (ValueError, TypeError):
                pass

            # Skip common tracking/icon patterns
            if any(
                x in full_url.lower()
                for x in ["pixel", "tracker", "beacon", "1x1", "spacer", "blank"]
            ):
                continue

            if full_url not in images:
                images.append(full_url)

    # Extract from srcset
    for img in soup.find_all(["img", "source"]):
        srcset = img.get("srcset")
        if srcset:
            for part in srcset.split(","):
                url_part = part.strip().split()[0]
                if url_part:
                    full_url = urljoin(base_url, url_part)
                    if full_url not in images:
                        images.append(full_url)

    # Extract background images from style attributes
    for tag in soup.find_all(style=True):
        style = tag.get("style", "")
        urls = re.findall(r'url\(["\']?([^"\'()]+)["\']?\)', style)
        for url in urls:
            full_url = urljoin(base_url, url)
            if any(full_url.lower().endswith(ext) for ext in IMAGE_EXTENSIONS):
                if full_url not in images:
                    images.append(full_url)

    # Extract videos
    for video in soup.find_all("video"):
        src = video.get("src")
        if src:
            videos.append(urljoin(base_url, src))
        for source in video.find_all("source"):
            src = source.get("src")
            if src:
                full_url = urljoin(base_url, src)
                if full_url not in videos:
                    videos.append(full_url)

    # Extract YouTube/Vimeo embeds
    for iframe in soup.find_all("iframe"):
        src = iframe.get("src", "")
        if "youtube.com" in src or "youtu.be" in src:
            videos.append(src)
        elif "vimeo.com" in src:
            videos.append(src)
        elif "player" in src and any(x in src for x in ["video", "embed"]):
            videos.append(src)

    return {"images": images[:50], "videos": videos[:20]}  # Limit results


def _download_file(url: str, output_dir: str, timeout: int = 30) -> dict:
    """Download a file and return info about it."""
    try:
        _secure_makedirs(output_dir)

        # Generate filename from URL
        parsed = urlparse(url)
        filename = os.path.basename(parsed.path) or "download"

        # Download
        assert_public_url(url)
        response = safe_fetch(
            "GET",
            url,
            timeout=timeout,
            stream=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        )
        response.raise_for_status()

        # Check content type and size
        content_type = response.headers.get("Content-Type", "")
        content_length = response.headers.get("Content-Length")

        if not os.path.splitext(filename)[1]:
            # No extension in the URL — derive one from the Content-Type
            ct = content_type.split(";")[0].strip().lower()
            ext = CONTENT_TYPE_EXTENSIONS.get(ct) or mimetypes.guess_extension(ct) or ".bin"
            filename += ext

        # Make filename unique using hash
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        name, ext = os.path.splitext(filename)
        filename = f"{name}_{url_hash}{ext}"
        filepath = os.path.join(output_dir, filename)

        if content_length and int(content_length) > MAX_SIZE:
            return {"error": f"File too large: {content_length} bytes"}

        # Write to file with owner-only permissions.
        #
        # The Content-Length check above is advisory: a chunked response, or a
        # server that omits the header, skips it entirely.  The cap has to be
        # enforced on the bytes actually received, or a model-supplied URL can
        # fill the disk.  Stop at MAX_SIZE and discard the partial file.
        fd = os.open(filepath, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        bytes_written = 0
        with os.fdopen(fd, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                bytes_written += len(chunk)
                if bytes_written > MAX_SIZE:
                    f.close()
                    os.unlink(filepath)
                    return {"url": url, "error": f"File too large: exceeded {MAX_SIZE} bytes"}
                f.write(chunk)

        # Verify complete download if Content-Length was provided
        if content_length and bytes_written < int(content_length):
            os.unlink(filepath)
            return {
                "url": url,
                "error": f"Incomplete download ({bytes_written}/{content_length} bytes)",
            }

        return {
            "url": url,
            "path": filepath,
            "size_bytes": os.path.getsize(filepath),
            "content_type": content_type,
        }
    except requests.exceptions.RequestException:
        return {"url": url, "error": "request failed (network error; details withheld)"}
    except Exception as e:
        return {"url": url, "error": _redact_secrets(str(e))[:200]}


# =============================================================================
# TOOL 1: UNIFIED SEARCH
# =============================================================================


def _search_impl(query: str = None, type: str = "web", max_results: int = 5) -> str:
    """Core search implementation (always defined for import by other modules)."""
    if err := _validate_required(query=query):
        return err

    try:
        max_results = min(max_results, 10)
        ddgs = DDGS(timeout=10)

        if type == "news":
            results = ddgs.news(query=query, max_results=max_results)
            formatted = []
            for r in results:
                date_pub = r.get("date", "")
                try:
                    dt = parser.parse(date_pub)
                    date_pub = dt.strftime("%B %d, %Y")
                except Exception:
                    pass
                # Snippets are capped: ranking + dates are the evidence, and
                # the full body is one fetch_content away. Uncapped, a
                # 10-result news page could carry ~20k chars of body text.
                snippet = (r.get("body", "") or "")[:300]
                formatted.append(
                    {
                        "title": r.get("title", ""),
                        "snippet": snippet,
                        "date": date_pub,
                        "source": r.get("source", ""),
                        "url": r.get("url", ""),
                    }
                )
            return json.dumps(formatted)
        else:
            # Use the existing WebSearch for general queries
            search_tool = WebSearch(max_results=max_results)
            return search_tool.search(query)

    except Exception as e:
        # Same contract as the no-results return below in web_search.py: a
        # deterministic failure is flagged retryable=False so the harness's
        # repeated-call guard can bail at two identical calls rather than
        # five, and the guidance tells the model what to do instead.
        return json.dumps(
            {
                "error": f"Search failed: {_redact_secrets(str(e))[:200]}",
                "retryable": False,
                "guidance": (
                    "This search failed and the identical query will fail "
                    "the same way. Do not repeat it unchanged. Reword or "
                    "narrow the query, fetch a known URL with fetch_content "
                    "instead, or tell the user the web search is unavailable."
                ),
            }
        )


# Shared with the unified ToolsMCPServer re-registration (tools/mcp_server.py)
SEARCH_TOOL_DESCRIPTION = """Search the web for news or general information. Web search uses the
Ollama web search API with DuckDuckGo fallback; news search uses DuckDuckGo.
Do NOT use this for internal, company, or private documents — when a
local_search tool is available, call local_search first and use web search
only for information the local documents cannot answer (news, public facts,
verification of local results).

Choosing `type`: "web" results carry NO date — use "news" (results carry a
`date`) whenever the answer depends on recency; use "web" for facts that do not move.

If a search returns an error or zero results, do not repeat the identical
query — reword or narrow it, fetch a known URL with fetch_content instead,
or tell the user the web search is unavailable.

Args:
- query: Search terms (e.g., "AI regulations 2024", "how to bake bread")
- type: "news" for dated, recent items, "web" for general undated search
- max_results: Number of results (max: 10)

Returns JSON: [{title, snippet, url, source}] for "web";
[{title, snippet, url, source, date}] for "news"."""


# Register as MCP tool only when search is not disabled
if not os.environ.get("ONIT_DISABLE_WEB_SEARCH"):

    @mcp.tool(title="Search the Web", description=SEARCH_TOOL_DESCRIPTION)
    def search(query: str = None, type: str = "web", max_results: int = 5) -> str:
        return _search_impl(query=query, type=type, max_results=max_results)
else:
    # Provide a plain function alias so imports (e.g. from tools/mcp_server.py) still work
    search = _search_impl


# =============================================================================
# TOOL 2: FETCH CONTENT WITH MEDIA EXTRACTION
# =============================================================================


@mcp.tool(
    title="Fetch Web Content",
    description="""Fetch content from a URL. Extracts text, images, and video links. Handles PDFs.

Args:
- url: Webpage URL to fetch (e.g., "https://example.com/article")
- extract_media: Extract image/video URLs
- download_media: Download media files locally
- output_dir: Save location for downloads within data_path folder
- media_limit: Max files to download
- data_path: Session working directory — set automatically by the harness; leave unset.

Returns JSON: {title, url, content, images, videos, downloaded}""",
)
def fetch_content(
    url: str = None,
    extract_media: bool = True,
    download_media: bool = False,
    output_dir: str = "",
    media_limit: int = 10,
    data_path: str = "",
) -> str:
    if err := _validate_required(url=url):
        return err
    try:
        # Normalize URL
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        # Handle unsupported extensions
        unsupported = (".docx", ".xlsx", ".pptx", ".zip", ".tar", ".gz")
        if url.lower().endswith(unsupported):
            return json.dumps({"error": f"Unsupported file type", "url": url})

        # Handle PDFs
        if url.lower().endswith(".pdf"):
            pdf_text = _read_pdf(url)
            return json.dumps(
                {
                    "title": "PDF Document",
                    "url": url,
                    "content": pdf_text,
                    "content_type": "application/pdf",
                }
            )

        # Fetch the page
        assert_public_url(url)
        session = _get_session()
        try:
            response = safe_fetch(
                "GET",
                url,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
                headers={"Connection": "close"},
                stream=True,
            )
            response.raise_for_status()
        except requests.exceptions.Timeout:
            return json.dumps({"error": "Request timed out", "url": url})
        except requests.exceptions.RequestException:
            return json.dumps(
                {"error": "Request failed (network error; details withheld)", "url": url}
            )
        finally:
            session.close()

        # Check size
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > MAX_SIZE:
            return json.dumps({"error": "File too large", "url": url})

        # Read content with timeout protection
        start_time = time.time()
        chunks = []
        total_size = 0

        for chunk in response.iter_content(chunk_size=8192):
            if time.time() - start_time > READ_TIMEOUT:
                break
            if chunk:
                total_size += len(chunk)
                if total_size > MAX_SIZE:
                    break
                chunks.append(chunk)

        # Decode bytes to string
        raw_content = b"".join(chunks)
        # Try to detect encoding from response, fallback to utf-8
        encoding = response.encoding or "utf-8"
        try:
            html = raw_content.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            html = raw_content.decode("utf-8", errors="replace")

        # Parse HTML
        soup = BeautifulSoup(html, "html.parser")

        # Extract title
        title = "No title"
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        # Extract media URLs
        media = {"images": [], "videos": []}
        if extract_media:
            media = _extract_media_urls(soup, url)

        # Clean and extract text content
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
            tag.decompose()

        # Try to find main content
        main_content = (
            soup.find("main")
            or soup.find("article")
            or soup.find("div", {"class": re.compile(r"content|article|post", re.I)})
        )
        if main_content:
            text = main_content.get_text(separator="\n")
        else:
            text = soup.get_text(separator="\n")

        # Clean up text
        lines = (line.strip() for line in text.splitlines())
        content = "\n".join(line for line in lines if line)

        # Build result
        result = {
            "title": title,
            "url": url,
            "content": content[:24000],  # Limit content length
        }

        if extract_media:
            result["images"] = media["images"]
            result["videos"] = media["videos"]
            result["image_count"] = len(media["images"])
            result["video_count"] = len(media["videos"])

        # Download media if requested
        if download_media and media["images"]:
            base = _session_base(data_path)
            output_path = (
                _validate_write_path(output_dir, base=base) if output_dir else _get_media_dir(base)
            )
            downloaded = []
            for img_url in media["images"][:media_limit]:
                dl_result = _download_file(img_url, output_path)
                if "path" in dl_result:
                    downloaded.append(dl_result)
            result["downloaded"] = downloaded
            result["download_dir"] = output_path

        return json.dumps(result)

    except ValueError as e:
        # SSRF guard refusal — the URL itself was rejected, so echoing it is
        # safe and useful.
        return json.dumps({"error": str(e), "url": url})
    except Exception as e:
        return json.dumps({"error": _redact_secrets(str(e))[:200], "url": url})


# =============================================================================
# TOOL 3: WEATHER (WITH BUILT-IN LOCATION)
# =============================================================================


def _get_weather_impl(place: str = None, forecast: bool = False) -> str:
    """Core weather implementation (always defined for import by other modules)."""
    global openweather_api_key

    # Re-check env in case it was set via CLI after module load
    if not openweather_api_key:
        openweather_api_key = os.environ.get("OPENWEATHER_API_KEY") or os.environ.get(
            "OPENWEATHERMAP_API_KEY"
        )

    if not openweather_api_key:
        return json.dumps(
            {
                "error": "OpenWeather API key not set",
                "help": "Set OPENWEATHERMAP_API_KEY or use --openweathermap-api-key CLI option",
            }
        )

    try:
        # Get coordinates
        if place and place.strip():
            lat, lon, address = _get_coordinates(place)
            city = address or place
            country = None
        else:
            lat, lon, city, country = _get_location_from_ip()

        if lat is None or lon is None:
            return json.dumps({"error": "Could not determine location coordinates"})

        location_name = f"{city}, {country}" if (city and country) else (city or "Unknown")

        # Fetch current weather
        url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={openweather_api_key}&units=metric"
        weather = requests.get(url, timeout=10).json()

        if weather.get("cod") != 200:
            return json.dumps(
                {"error": f"Weather API error: {weather.get('message', 'Unknown error')}"}
            )

        # Format sunrise/sunset
        sunrise = datetime.fromtimestamp(weather["sys"]["sunrise"]).strftime("%I:%M %p")
        sunset = datetime.fromtimestamp(weather["sys"]["sunset"]).strftime("%I:%M %p")

        result = {
            "location": location_name,
            "coordinates": {"lat": lat, "lon": lon},
            "current": {
                "description": weather["weather"][0]["description"],
                "temperature_c": weather["main"]["temp"],
                "feels_like_c": weather["main"]["feels_like"],
                "humidity_percent": weather["main"]["humidity"],
                "wind_speed_ms": weather["wind"]["speed"],
                "sunrise": sunrise,
                "sunset": sunset,
            },
            "source": f"https://openweathermap.org/city/{weather['id']}",
        }

        # Fetch forecast if requested
        if forecast:
            forecast_url = f"https://api.openweathermap.org/data/2.5/forecast?lat={lat}&lon={lon}&appid={openweather_api_key}&units=metric"
            forecast_data = requests.get(forecast_url, timeout=10).json()

            if forecast_data.get("cod") == "200":
                forecast_list = []
                for entry in forecast_data["list"]:
                    dt = datetime.fromtimestamp(entry["dt"])
                    forecast_list.append(
                        {
                            "datetime": dt.strftime("%Y-%m-%d %H:%M"),
                            "day": dt.strftime("%A"),
                            "description": entry["weather"][0]["description"],
                            "temperature_c": entry["main"]["temp"],
                        }
                    )
                result["forecast_5day"] = forecast_list

        return json.dumps(result)

    except Exception as e:
        return json.dumps({"error": _safe_error(e, "Weather fetch failed")})


# Register as MCP tool only when weather is not disabled
if not os.environ.get("ONIT_DISABLE_WEATHER"):

    @mcp.tool(
        title="Get Weather",
        description="""Get current weather and optional 5-day forecast. Auto-detects location if not specified.

    Args:
    - place: City or location (e.g., "Tokyo, Japan"). Auto-detects from IP if omitted
    - forecast: Include 5-day forecast

    Returns JSON: {location, current: {description, temperature_c, humidity_percent, wind_speed_ms, sunrise, sunset}, forecast_5day}

    Requires: OPENWEATHER_API_KEY environment variable.""",
    )
    def get_weather(place: Optional[str] = None, forecast: bool = False) -> str:
        return _get_weather_impl(place=place, forecast=forecast)
else:
    # Provide a plain function alias so imports still work
    get_weather = _get_weather_impl


# =============================================================================
# TOOL 4: EXTRACT IMAGES FROM PDF
# =============================================================================


@mcp.tool(
    title="Extract PDF Images",
    description="""Extract all images from a PDF file and save them locally.

Args:
- pdf_path: Path to PDF file within data_path folder or URL (required)
- output_dir: Directory within data_path folder to save extracted images
- min_size: Minimum image dimension in pixels to extract
- data_path: Session working directory — set automatically by the harness; leave unset.

Returns JSON: {pdf_path, output_dir, images: [{path, width, height, format}], image_count, status}""",
)
def extract_pdf_images(
    pdf_path: str = None,
    output_dir: str = "",
    min_size: int = 100,
    data_path: str = "",
) -> str:
    """Thin wrapper over the shared implementation.

    The body moved to ``tasks/shared.py`` so the bash server can offer
    ``read_file(mode="images")`` too — while it lived here, only the servers
    that imported the web-search module could extract PDF images, which is why
    the two read_file tools disagreed about their parameters.
    """
    base = _session_base(data_path)
    return extract_pdf_images_impl(
        pdf_path=pdf_path,
        output_dir=output_dir,
        min_size=min_size,
        validate_read_path=_validate_read_path,
        validate_write_path=lambda p: _validate_write_path(p, base=base),
        default_output_dir=os.path.join(base, "pdf_images"),
    )


# =============================================================================
# SERVER ENTRY POINT
# =============================================================================


def run(
    transport: str = "sse",
    host: str = "0.0.0.0",
    port: int = 18201,
    path: str = "/sse",
    options: dict = None,
) -> None:
    """Run the MCP server."""
    options = options or {}
    global DATA_PATH, DEFAULT_MEDIA_DIR

    if "verbose" in options:
        logger.setLevel(logging.INFO)
    else:
        logger.setLevel(logging.ERROR)

    if "data_path" in options:
        DATA_PATH = options["data_path"]
    elif os.environ.get("ONIT_DATA_PATH"):
        DATA_PATH = os.environ["ONIT_DATA_PATH"]
    abs_data = os.path.abspath(os.path.expanduser(DATA_PATH))
    DEFAULT_MEDIA_DIR = os.path.join(abs_data, "media")
    _secure_makedirs(abs_data)

    logger.info(f"Starting Web Search MCP Server at {host}:{port}{path}")
    logger.info(f"Data path: {DATA_PATH}")
    logger.info("4 Core Tools: search, fetch_content, get_weather, extract_pdf_images")

    quiet = "verbose" not in options
    if quiet:
        import uvicorn.config

        uvicorn.config.LOGGING_CONFIG["loggers"]["uvicorn.access"]["level"] = "WARNING"
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
        logging.getLogger("uvicorn.error").setLevel(logging.WARNING)

    if transport == "stdio":
        # stdout is the protocol channel on stdio: no socket, no banner.
        mcp.run(transport="stdio", show_banner=False)
        return

    mcp.run(
        transport=transport,
        host=host,
        port=port,
        path=path,
        uvicorn_config=uvicorn_config(quiet=quiet),
    )


if __name__ == "__main__":
    run()
