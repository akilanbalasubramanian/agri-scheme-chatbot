"""
Step 1: Full Web Scraper for TNAU Paddy Agricultural Schemes
Target URL: https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html
Output:     data/agri_schemes.md

Key features:
- Strips all hyperlink URLs while keeping meaningful anchor text
- Removes top/bottom navigation bars and movement references (Top, Back, Home, etc.)
- Handles legacy nested layout tables vs. actual scheme data tables
- Expands rowspan/colspan so every scheme row stays self-contained for Vector RAG, BM25, and KG RAG
"""

import os
import re
from pathlib import Path
from typing import List, Set

import requests
import urllib3
from bs4 import BeautifulSoup, NavigableString, Tag

# Suppress warnings only if SSL fallback is triggered on legacy .ac.in servers
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

TARGET_URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
OUTPUT_MD_PATH = Path("data/agri_schemes.md")

# Exact standalone movement / navigation phrases to discard
NAV_AND_MOVEMENT_EXACT: Set[str] = {
    "top",
    "back to top",
    "go to top",
    "move to top",
    "bottom",
    "home",
    "about us",
    "contact us",
    "feedback",
    "sitemap",
    "site map",
    "faq",
    "faqs",
    "faq's",
    "previous",
    "prev",
    "next",
    "back",
    "print",
    "related links",
    "disclaimer",
    "privacy policy",
    "menu",
    "skip to content",
    "↑",
    "▲",
    "▼",
    "↓",
    "«",
    "»",
    "|",
    "·",
}

# Regex patterns for top/bottom header, footer, or movement lines
NOISE_LINE_PATTERNS = [
    re.compile(r"^\s*(?:home|about\s*us|contact\s*us|sitemap|faq'?s?|related\s*links|feedback)(?:\s*[|·•/\-]\s*(?:home|about\s*us|contact\s*us|sitemap|faq'?s?|related\s*links|feedback))*\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:back\s+to\s+top|go\s+to\s+top|move\s+to\s+top|top\s*[\^↑▲]?|[\^↑▲]\s*top)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:©|copyright|all\s+rights\s+reserved|best\s+viewed\s+in|last\s+updated|updated\s+on|developed\s+by|powered\s+by).*$", re.IGNORECASE),
    re.compile(r"^\s*(?:previous|next|back)\s*(?:page)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-_=|·•*]{3,}\s*$"),
]

# Raw URL and Markdown link sanitizers
RAW_URL_REGEX = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.IGNORECASE)
MAILTO_REGEX = re.compile(r"\bmailto:\S+", re.IGNORECASE)
MD_LINK_REGEX = re.compile(r"\[([^\]]+)\]\((?:[^)]+)\)")


def fetch_html(url: str) -> str:
    """Fetch HTML content with clean headers, encoding detection, and SSL fallback."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        response = requests.get(url, headers=headers, timeout=30, verify=True)
        response.raise_for_status()
    except requests.exceptions.SSLError:
        print("[WARN] SSL certificate verification failed; retrying without strict SSL verification...")
        response = requests.get(url, headers=headers, timeout=30, verify=False)
        response.raise_for_status()

    # Use apparent encoding so legacy ISO-8859-1 / Windows-1252 / UTF-8 pages decode cleanly
    response.encoding = response.apparent_encoding or "utf-8"
    return response.text


def normalize_text(text: str) -> str:
    """Clean whitespace, non-breaking spaces, and residual URLs from inline text."""
    if not text:
        return ""
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = RAW_URL_REGEX.sub("", text)
    text = MAILTO_REGEX.sub("", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def is_noise_text(text: str) -> bool:
    """Check whether a text string is a navigation bar, footer, or movement marker."""
    cleaned = normalize_text(text)
    if not cleaned:
        return True

    lower = cleaned.lower().strip(" .:-•|·[]()<>«»")
    if lower in NAV_AND_MOVEMENT_EXACT:
        return True

    for pattern in NOISE_LINE_PATTERNS:
        if pattern.match(cleaned):
            return True

    return False


def clean_soup(soup: BeautifulSoup) -> BeautifulSoup:
    """
    Remove non-content tags, top/bottom movement anchors, navigation elements,
    images, and strip hyperlink URLs while preserving meaningful anchor text.
    """
    # 1. Remove purely non-content tags
    for tag_name in [
        "script", "style", "noscript", "iframe", "svg",
        "canvas", "form", "input", "button", "select",
        "header", "footer", "nav", "aside", "img", "map", "area", "object", "embed",
    ]:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # 2. Remove HTML elements explicitly named as header/footer/nav/top-link by id or class
    nav_attr_pattern = re.compile(
        r"(?:^|[\-_])(nav|navbar|menu|header|footer|breadcrumb|back[\-_]?to[\-_]?top|gotop|scroll[\-_]?top|copyright)(?:$|[\-_])",
        re.IGNORECASE,
    )
    for tag in list(soup.find_all(True)):
        if tag.attrs is None:
            continue
        tag_id = tag.get("id", "") or ""
        tag_classes = " ".join(tag.get("class", [])) if tag.get("class") else ""
        if nav_attr_pattern.search(tag_id) or nav_attr_pattern.search(tag_classes):
            # Guard against accidentally deleting the whole body or main wrapper
            if tag.name not in {"html", "body", "main"}:
                tag.decompose()

    # 3. Process all <a> tags:
    #    - Decompose top/bottom/nav jump links completely
    #    - Unwrap content links so text stays but URL is completely removed
    for a_tag in list(soup.find_all("a")):
        href = (a_tag.get("href") or "").strip().lower()
        name_attr = (a_tag.get("name") or "").strip().lower()
        anchor_text = normalize_text(a_tag.get_text(" ", strip=True))

        # Pure anchor bookmarks like <a name="top"></a> or <a href="#top">Top</a>
        if not anchor_text:
            a_tag.decompose()
            continue

        is_jump_href = (
            href.startswith("#")
            or href.startswith("javascript:")
            or any(token in href for token in ["index.html", "home.html", "about", "contact", "sitemap", "feedback"])
        )
        is_movement_anchor = (
            name_attr in {"top", "bottom"}
            or is_noise_text(anchor_text)
            or (href in {"#top", "#bottom", "#"} and len(anchor_text) <= 25)
        )

        if is_movement_anchor or (is_jump_href and len(anchor_text) <= 30 and is_noise_text(anchor_text)):
            a_tag.decompose()
        else:
            # Keep the readable text, completely strip the hyperlink URL
            a_tag.unwrap()

    return soup


def is_layout_table(table: Tag) -> bool:
    """
    Legacy sites like TNAU wrap the entire page inside layout <table> tags.
    If a table contains nested tables, treat it as a layout container rather than a data table.
    """
    return table.find("table") is not None


def expand_html_table(table: Tag) -> List[List[str]]:
    """
    Convert an HTML table into a 2D grid of strings while properly expanding
    rowspan and colspan attributes.
    """
    rows = table.find_all("tr", recursive=False)
    # Also handle tables with explicit <thead>, <tbody>, <tfoot>
    if not rows:
        rows = []
        for section in table.find_all(["thead", "tbody", "tfoot"], recursive=False):
            rows.extend(section.find_all("tr", recursive=False))
    if not rows:
        rows = table.find_all("tr")

    grid: List[List[str]] = []
    # Track cells carried downward by rowspan: (row_idx, col_idx) -> text
    span_map = {}

    for r_idx, tr in enumerate(rows):
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue

        current_row: List[str] = []
        c_idx = 0

        for cell in cells:
            # Fill any columns occupied by a rowspan from previous rows
            while (r_idx, c_idx) in span_map:
                current_row.append(span_map.pop((r_idx, c_idx)))
                c_idx += 1

            # Extract cell text cleanly (preserve line breaks within cell as '; ' or space)
            raw_parts = [
                normalize_text(line)
                for line in cell.get_text("\n", strip=True).splitlines()
            ]
            clean_parts = [p for p in raw_parts if p and not is_noise_text(p)]
            cell_text = " ".join(clean_parts)
            # Escape Markdown pipe characters inside cells
            cell_text = cell_text.replace("|", "\\|")

            try:
                rowspan = max(1, int(cell.get("rowspan", 1)))
            except (ValueError, TypeError):
                rowspan = 1
            try:
                colspan = max(1, int(cell.get("colspan", 1)))
            except (ValueError, TypeError):
                colspan = 1

            for col_offset in range(colspan):
                target_col = c_idx + col_offset
                # Only put text in the first spanned column for horizontal spans
                # (we check merged header rows separately)
                value = cell_text if col_offset == 0 else ""
                current_row.append(value)

                # Propagate text downward for vertical rowspans so every row stays complete for RAG
                if rowspan > 1:
                    for row_offset in range(1, rowspan):
                        span_map[(r_idx + row_offset, target_col)] = value

            c_idx += colspan

        # Fill any trailing rowspans at the end of the row
        while (r_idx, c_idx) in span_map:
            current_row.append(span_map.pop((r_idx, c_idx)))
            c_idx += 1

        # Keep row only if it has meaningful non-noise content
        if any(cell.strip() and not is_noise_text(cell) for cell in current_row):
            grid.append(current_row)

    # Normalize row widths
    if not grid:
        return []
    max_cols = max(len(r) for r in grid)
    for row in grid:
        if len(row) < max_cols:
            row.extend([""] * (max_cols - len(row)))

    return grid


def format_grid_to_markdown(grid: List[List[str]]) -> str:
    """
    Convert an expanded 2D table grid into clean Markdown:
    - Single-cell / merged section title rows become Markdown headings (## / ###)
    - Multi-column rows become clean Markdown tables
    """
    if not grid:
        return ""

    # Remove completely empty columns
    num_cols = len(grid[0])
    non_empty_cols = [
        c for c in range(num_cols)
        if any(row[c].strip() for row in grid)
    ]
    if not non_empty_cols:
        return ""
    grid = [[row[c] for c in non_empty_cols] for row in grid]
    num_cols = len(non_empty_cols)

    # If the table has only 1 meaningful column, render as headings/paragraphs instead of a 1-col table
    if num_cols == 1:
        lines = []
        for row in grid:
            text = row[0].strip()
            if text and not is_noise_text(text):
                lines.append(text)
        return "\n\n".join(lines)

    output_blocks: List[str] = []
    pending_table_rows: List[List[str]] = []

    def flush_table():
        if not pending_table_rows:
            return
        # Check if first row looks like a table header; if not, keep standard Markdown table format
        header = pending_table_rows[0]
        body = pending_table_rows[1:]

        md_lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(["---"] * len(header)) + " |",
        ]
        for b_row in body:
            md_lines.append("| " + " | ".join(b_row) + " |")
        output_blocks.append("\n".join(md_lines))
        pending_table_rows.clear()

    for row in grid:
        non_empty_cells = [c.strip() for c in row if c.strip()]

        # Skip pure navigation rows (e.g. a horizontal row of nav links)
        if all(is_noise_text(c) for c in non_empty_cells):
            continue

        # Detect full-width merged section/scheme heading rows (only 1 non-empty cell in a multi-col table)
        if len(non_empty_cells) == 1 and num_cols >= 2:
            heading_text = non_empty_cells[0]
            # Decide heading level based on numbering style (e.g., "1. ..." vs "A. ...")
            flush_table()
            if re.match(r"^(?:[IVX]+\.|\d+\.)\s+", heading_text):
                output_blocks.append(f"## {heading_text}")
            elif re.match(r"^[A-Z]\.\s+", heading_text):
                output_blocks.append(f"### {heading_text}")
            elif len(heading_text) <= 140:
                output_blocks.append(f"### {heading_text}")
            else:
                output_blocks.append(heading_text)
        else:
            pending_table_rows.append(row)

    flush_table()
    return "\n\n".join(output_blocks)


def extract_markdown_blocks(node: Tag) -> List[str]:
    """Recursively traverse DOM nodes and extract structured Markdown blocks."""
    blocks: List[str] = []

    for child in node.children:
        if isinstance(child, NavigableString):
            text = normalize_text(str(child))
            if text and not is_noise_text(text):
                blocks.append(text)
            continue

        if not isinstance(child, Tag):
            continue

        tag_name = child.name.lower()

        if tag_name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            level = int(tag_name[1])
            text = normalize_text(child.get_text(" ", strip=True))
            if text and not is_noise_text(text):
                blocks.append(f"{'#' * level} {text}")

        elif tag_name == "p":
            text = normalize_text(child.get_text(" ", strip=True))
            if text and not is_noise_text(text):
                blocks.append(text)

        elif tag_name in {"ul", "ol"}:
            list_items = []
            for idx, li in enumerate(child.find_all("li", recursive=False), start=1):
                item_text = normalize_text(li.get_text(" ", strip=True))
                if item_text and not is_noise_text(item_text):
                    prefix = f"{idx}." if tag_name == "ol" else "-"
                    list_items.append(f"{prefix} {item_text}")
            if list_items:
                blocks.append("\n".join(list_items))

        elif tag_name == "table":
            if is_layout_table(child):
                # Outer layout container -> recurse into its cells without duplicating
                blocks.extend(extract_markdown_blocks(child))
            else:
                grid = expand_html_table(child)
                table_md = format_grid_to_markdown(grid)
                if table_md.strip():
                    blocks.append(table_md)

        else:
            # Generic containers: div, td, tr, tbody, section, center, font, span, etc.
            blocks.extend(extract_markdown_blocks(child))

    return blocks


def post_process_markdown(raw_blocks: List[str]) -> str:
    """Final cleanup pass: remove residual links, movement text, and consecutive duplicates."""
    combined = "\n\n".join(raw_blocks)

    # Strip any residual Markdown link syntax [label](url) -> label
    combined = MD_LINK_REGEX.sub(r"\1", combined)
    # Strip any residual raw URLs
    combined = RAW_URL_REGEX.sub("", combined)
    combined = MAILTO_REGEX.sub("", combined)

    cleaned_lines: List[str] = []
    prev_line = None

    for line in combined.splitlines():
        stripped = line.strip()

        # Preserve blank lines for Markdown formatting
        if not stripped:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        # Remove top/bottom movement & nav lines
        if is_noise_text(stripped):
            continue

        # Remove inline trailing "Top" markers sometimes concatenated to text
        stripped = re.sub(r"\s+\b(?:Back\s+to\s+Top|Go\s+to\s+Top|Top)\b\s*$", "", stripped, flags=re.IGNORECASE).strip()
        if not stripped or is_noise_text(stripped):
            continue

        # Deduplicate exact consecutive lines
        if stripped == prev_line:
            continue

        cleaned_lines.append(stripped)
        prev_line = stripped

    final_text = "\n".join(cleaned_lines).strip()
    final_text = re.sub(r"\n{3,}", "\n\n", final_text)

    # Add a clean top-level document heading if missing
    if not final_text.startswith("# "):
        final_text = "# Tamil Nadu Agricultural Schemes (Paddy)\n\n" + final_text

    return final_text + "\n"


def verify_output(markdown_text: str) -> None:
    """Print quick quality checks so we can confirm the .md is clean before Step 2."""
    urls_found = RAW_URL_REGEX.findall(markdown_text)
    md_links_found = MD_LINK_REGEX.findall(markdown_text)
    headings = [line for line in markdown_text.splitlines() if line.startswith("#")]
    table_rows = [line for line in markdown_text.splitlines() if line.startswith("|")]

    print("\n--- Step 1 Verification Summary ---")
    print(f"Output File         : {OUTPUT_MD_PATH.resolve()}")
    print(f"Total Characters    : {len(markdown_text):,}")
    print(f"Total Lines         : {len(markdown_text.splitlines()):,}")
    print(f"Markdown Headings   : {len(headings)}")
    print(f"Markdown Table Rows : {len(table_rows)}")
    print(f"Residual Raw URLs   : {len(urls_found)} (expected: 0)")
    print(f"Residual MD Links   : {len(md_links_found)} (expected: 0)")
    print("-----------------------------------\n")


def run_scraper(url: str = TARGET_URL, output_path: Path = OUTPUT_MD_PATH) -> Path:
    print(f"[INFO] Fetching: {url}")
    html = fetch_html(url)

    print("[INFO] Parsing and cleaning HTML (removing hyperlinks & top/bottom nav)...")
    soup = BeautifulSoup(html, "lxml")
    soup = clean_soup(soup)

    body = soup.body if soup.body else soup
    raw_blocks = extract_markdown_blocks(body)
    clean_md = post_process_markdown(raw_blocks)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(clean_md, encoding="utf-8")

    verify_output(clean_md)
    return output_path


if __name__ == "__main__":
    run_scraper()