"""Download NHS England Referral-to-Treatment (RTT) monthly full CSV extracts.

Each financial year has a page listing one "Full CSV data file" zip per month. A month is sometimes
republished (a revised file); the last link for a month on the page is the one kept.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import requests

BASE = "https://www.england.nhs.uk/statistics/statistical-work-areas/rtt-waiting-times/"
HEADERS = {"User-Agent": "Mozilla/5.0 (research; nhs-waiting-list-survival)"}

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}

LINK_RE = re.compile(r'href="([^"]*Full-CSV-data-file[^"]*\.zip)"', re.IGNORECASE)
MONTH_RE = re.compile(r"Full-CSV-data-file-([A-Za-z]{3})(\d{2})", re.IGNORECASE)


def year_pages(first_fy: int, last_fy: int) -> list[str]:
    """Pages for financial years first_fy-(first_fy+1) ... last_fy-(last_fy+1), e.g. 2022 -> rtt-data-2022-23."""
    return [f"{BASE}rtt-data-{y}-{str(y + 1)[-2:]}/" for y in range(first_fy, last_fy + 1)]


def month_key(url: str) -> str | None:
    """'...Full-CSV-data-file-Apr25-ZIP-3779K.zip' -> '2025-04'."""
    m = MONTH_RE.search(url)
    if not m or m.group(1).lower() not in MONTHS:
        return None
    return f"20{m.group(2)}-{MONTHS[m.group(1).lower()]:02d}"


def find_links(html: str) -> dict[str, str]:
    """Map month -> zip URL. Later links for the same month (revisions) replace earlier ones."""
    out: dict[str, str] = {}
    for url in LINK_RE.findall(html):
        key = month_key(url)
        if key:
            if url.startswith("/"):
                url = "https://www.england.nhs.uk" + url
            out[key] = url
    return out


def get(url: str, session: requests.Session, tries: int = 4) -> requests.Response:
    for i in range(tries):
        try:
            r = session.get(url, headers=HEADERS, timeout=120)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                r.raise_for_status()
        except requests.RequestException:
            if i == tries - 1:
                raise
        time.sleep(3 * (i + 1))
    r.raise_for_status()
    return r


def list_months(first_fy: int, last_fy: int, session: requests.Session) -> dict[str, str]:
    links: dict[str, str] = {}
    for page in year_pages(first_fy, last_fy):
        try:
            html = get(page, session).text
        except requests.HTTPError:
            print(f"  no page yet: {page}")
            continue
        found = find_links(html)
        print(f"  {page.rstrip('/').rsplit('/', 1)[-1]}: {len(found)} months")
        links.update(found)
    return dict(sorted(links.items()))


def download(url: str, dest: Path, session: requests.Session) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(get(url, session).content)
    tmp.rename(dest)
    return dest
