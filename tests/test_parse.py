import io
import zipfile
from pathlib import Path

import pandas as pd

from rttsurv.collect import find_links, month_key, year_pages
from rttsurv.parse import band_cols, band_name, harmonise_top_band, parse_csv, parse_zip

FIX = Path(__file__).parent / "fixtures" / "rtt_sample.csv"


def test_band_names():
    assert band_name("Gt 00 To 01 Weeks SUM 1") == "w000"
    assert band_name("Gt 103 To 104 Weeks SUM 1") == "w103"
    assert band_name("Gt 104 Weeks SUM 1") == "w104p"
    assert band_name("Total") is None


def test_commissioners_summed_out():
    df = parse_csv(FIX, "2025-04")
    assert len(df) == 3  # RA1 Part_2, RA1 Part_1A, RB2 Part_2
    ra1 = df[(df.provider_code == "RA1") & (df.part == "Part_2")].iloc[0]
    assert ra1.w000 == 15 and ra1.w005 == 5 and ra1.w104p == 1
    assert ra1.total == 21 and ra1.unknown_start == 4
    assert len(band_cols(df.columns)) == 105


def test_total_filled_for_incomplete(tmp_path):
    raw = pd.read_csv(FIX)
    raw["Total"] = raw["Total"].where(raw["RTT Part Type"] != "Part_2", 0)  # as in the real extract
    f = tmp_path / "x.csv"
    raw.to_csv(f, index=False)
    df = parse_csv(f, "2025-04")
    assert df[df.part == "Part_2"].total.sum() == 21 + 7


def test_parse_zip(tmp_path):
    z = tmp_path / "m.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(FIX, "20250430-RTT-April-2025-full-extract.csv")
    df = parse_zip(z, "2025-04")
    assert df.total.sum() == 21 + 4 + 7


def test_links_and_months():
    html = ('<a href="https://www.england.nhs.uk/statistics/wp-content/uploads/sites/2/2025/06/'
            'Full-CSV-data-file-Apr25-ZIP-3779K.zip">a</a>'
            '<a href="/statistics/wp-content/uploads/sites/2/2025/08/Full-CSV-data-file-Apr25-ZIP-3780K-revised.zip">b</a>'
            '<a href="x/Full-CSV-data-file-May25-ZIP-3800K.zip">c</a><a href="x/other.xlsx">d</a>')
    links = find_links(html)
    assert set(links) == {"2025-04", "2025-05"}
    assert links["2025-04"].endswith("revised.zip") and links["2025-04"].startswith("https://")
    assert month_key("Full-CSV-data-file-Dec22-ZIP.zip") == "2022-12"
    assert year_pages(2022, 2023)[-1].endswith("rtt-data-2023-24/")


def test_harmonise_top_band():
    a = pd.DataFrame({"month": ["m1"], "w051": [1], "w052": [2], "w104p": [3]})
    b = pd.DataFrame({"month": ["m2"], "w051": [4], "w052p": [5]})
    h = harmonise_top_band(pd.concat([a, b], ignore_index=True))
    assert list(h.w052p) == [5, 5] and "w104p" not in h
