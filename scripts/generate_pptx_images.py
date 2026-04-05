#!/usr/bin/env python3
"""Generate dark-themed PNG images from SVGs for PPTX embedding.

Reads each SVG used in the presentation scripts, remaps colors to a dark
palette that matches the PPTX slide background (#1A1A2E), and renders to
300-DPI transparent-background PNG files in docs/images/pptx/.

The original SVGs in docs/images/ are NOT modified — they stay light-themed
for use in markdown documentation.

Usage:
    python scripts/generate_pptx_images.py          # generate all
    python scripts/generate_pptx_images.py --list    # show what would be generated
"""

import argparse
import io
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

try:
    from svglib.svglib import svg2rlg
    from reportlab.graphics import renderPM
    from PIL import Image, ImageChops
except ImportError as e:
    print(f"Missing dependency: {e}.  Run: uv sync")
    sys.exit(1)

IMAGES_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"
OUTPUT_DIR = IMAGES_DIR / "pptx"
DPI = 300

# ── Color mapping: light theme → dark theme ───────────────────────────────
# Grouped by role.  Order matters for some near-duplicates.

COLOR_MAP = {
    # ── Text colors (dark → white/near-white for dark bg) ──────────────
    # IMPORTANT: target values must NOT collide with any source key in
    # this map, otherwise the sequential replace will double-remap them.
    "#1F2937": "#FAFEFF",   # near-black text → white (unique target)
    "#1f2937": "#FAFEFF",
    "#374151": "#F0F1F8",   # dark gray text → near-white (unique target)
    "#4B5563": "#E6E8F2",   # medium-dark text → very light
    "#6B7280": "#D8DCE8",   # gray text → light
    "#9CA3AF": "#DEE2EC",   # light gray text → bright

    # ── Light backgrounds → dark card backgrounds ─────────────────────────
    "#F9FAFB": "#252540",   # near-white bg → dark card
    "#FAFAFA": "#252540",
    "#FAFAFE": "#252540",
    "#F3F4F6": "#2A2A45",   # light gray bg → darker card
    "#E5E7EB": "#303050",   # border gray → dark border

    # ── Blue family ───────────────────────────────────────────────────────
    "#EFF6FF": "#1A3055",   # light blue bg → dark blue card
    "#DBEAFE": "#1E3560",   # lighter blue bg
    "#E0E7FF": "#1E2860",   # indigo-tinted light bg
    "#BFDBFE": "#2A4A80",   # medium blue bg
    "#93C5FD": "#7DB8F0",   # medium blue → brighter
    "#3B82F6": "#6AAFFA",   # blue → brighter blue
    "#2563EB": "#4B93F7",   # darker blue → brighter
    "#1E40AF": "#3B82F6",   # deep blue → brighter
    "#3730A3": "#5B54F0",   # indigo deep → brighter

    # ── Green family ──────────────────────────────────────────────────────
    "#ECFDF5": "#1A3520",   # light green bg → dark green card
    "#D1FAE5": "#1A3525",   # lighter green bg
    "#DCFCE7": "#1A3525",
    "#F0FDF4": "#1A3020",
    "#BBF7D0": "#2A5535",
    "#6EE7B7": "#7AEFC4",   # bright green → even brighter
    "#059669": "#20D997",   # green → brighter
    "#16A34A": "#34D069",
    "#065F46": "#10B981",   # dark green → much brighter
    "#166534": "#10B981",

    # ── Purple family ─────────────────────────────────────────────────────
    "#F5F3FF": "#1E1A40",   # light purple bg → dark purple card
    "#EDE9FE": "#252045",
    "#F3E8FF": "#251A45",
    "#FDF4FF": "#2A1A40",
    "#DDD6FE": "#3A3060",
    "#C4B5FD": "#A89BF0",
    "#A78BFA": "#B89EFF",   # brighter
    "#7C3AED": "#9B6AFF",   # purple → much brighter
    "#6D28D9": "#8B5CF6",
    "#5B21B6": "#7C3AED",
    "#D946EF": "#E879F9",   # fuchsia → brighter

    # ── Red / warm family ─────────────────────────────────────────────────
    "#FEF2F2": "#351A1A",   # light red bg → dark red card
    "#FEE2E2": "#3A2020",
    "#FECACA": "#4A2525",
    "#DC2626": "#F45858",   # red → brighter
    "#991B1B": "#EF4444",

    # ── Orange / amber family ─────────────────────────────────────────────
    "#FFF7ED": "#352A1A",   # light orange bg → dark orange card
    "#FEF3C7": "#352A1A",   # amber bg
    "#FCD34D": "#FFD54F",
    "#D97706": "#F9B233",   # amber → brighter
    "#B45309": "#F59E0B",
    "#92400E": "#D97706",

    # ── Stroke adjustments ────────────────────────────────────────────────
    "#D1D5DB": "#505070",   # light stroke → brighter dark stroke
    "#E5E7EB": "#404060",   # lighter stroke → darker
    "#A21CAF": "#D040E0",   # dark fuchsia → brighter

    # ── White-on-dark (keep white text white) ────────────────────────────
    "white": "#F8F8FF",     # ensure white stays near-white
}

# ── SVGs used in PPTX scripts ─────────────────────────────────────────────

ARCHITECTURES_SVGS = [
    "01-pipeline-chain.svg",
    "02-router.svg",
    "03-parallelization.svg",
    "04-evaluator-optimizer.svg",
    "05-tool-use-agent.svg",
    "06-react-agent.svg",
    "07-planning-agent.svg",
    "08-reflection-agent.svg",
    "09-rag-agent.svg",
    "10-orchestrator-worker.svg",
    "11-multi-agent-topologies.svg",
    "12-human-in-the-loop.svg",
    "13-agent-with-memory.svg",
    "14-code-generation-agent.svg",
    "15-autonomous-agent.svg",
]

FRAMEWORKS_SVGS = [
    "intro-framework-comparison.svg",
    "intro-pydantic-ai-architecture.svg",
    "intro-langgraph-architecture.svg",
    "intro-smolagents-architecture.svg",
    "intro-langfuse-eval-architecture.svg",
    "intro-langfuse-score-types.svg",
    "intro-pydantic-ai-class-hierarchy.svg",
    "intro-langgraph-edge-types.svg",
    "intro-smolagents-react-loop.svg",
    "intro-architecture-patterns-matrix.svg",
    "08-rag-lab.svg",
    "09-tool-calling-mcp-lab.svg",
    "10-rag-rerank-lab.svg",
    "11-graphrag-lab.svg",
    "guide-pydantic-ai-quickstart.svg",
    "guide-langgraph-quickstart.svg",
    "guide-smolagents-quickstart.svg",
    "guide-pydantic-ai-trace-tree.svg",
    "guide-langgraph-trace-tree.svg",
    "guide-smolagents-trace-tree.svg",
]

ALL_SVGS = ARCHITECTURES_SVGS + FRAMEWORKS_SVGS


# ── Arrow / marker expansion ──────────────────────────────────────────────
# svglib does NOT render SVG <marker> elements.  This pre-processor finds
# every <line> and <path> that uses marker-end="url(#id)", computes the
# endpoint + direction, and injects an explicit <polygon> arrowhead so
# svglib can render it.

import math
import xml.etree.ElementTree as ET


def _parse_marker_fills(svg_text: str) -> dict[str, str]:
    """Return {marker_id: fill_color} for every <marker> in the SVG."""
    fills: dict[str, str] = {}
    for m in re.finditer(
        r'<marker\s+id="([^"]+)"[^>]*>.*?</marker>', svg_text, re.DOTALL
    ):
        mid = m.group(1)
        body = m.group(0)
        fm = re.search(r'fill="([^"]+)"', body)
        fills[mid] = fm.group(1) if fm else "#6B7280"
    return fills


def _endpoint_and_angle_line(el_text: str):
    """Extract (x2, y2, angle_rad) from a <line> element."""
    x1 = float(re.search(r'x1="([^"]+)"', el_text).group(1))
    y1 = float(re.search(r'y1="([^"]+)"', el_text).group(1))
    x2 = float(re.search(r'x2="([^"]+)"', el_text).group(1))
    y2 = float(re.search(r'y2="([^"]+)"', el_text).group(1))
    angle = math.atan2(y2 - y1, x2 - x1)
    return x2, y2, angle


def _endpoint_and_angle_path(d_attr: str):
    """Extract the last segment endpoint + direction from an SVG path d=."""
    # Collect all coordinate pairs from the path
    # Handles M, L, C commands — just grabs the last two points
    nums = re.findall(r'[-+]?(?:\d+\.?\d*|\.\d+)', d_attr)
    if len(nums) < 4:
        return None
    coords = [(float(nums[i]), float(nums[i + 1]))
              for i in range(0, len(nums) - 1, 2)]
    if len(coords) < 2:
        return None
    (px, py), (ex, ey) = coords[-2], coords[-1]
    angle = math.atan2(ey - py, ex - px)
    return ex, ey, angle


def _arrowhead_polygon(x: float, y: float, angle: float, fill: str,
                       size: float = 8) -> str:
    """Return an SVG <polygon> for a triangular arrowhead at (x,y)."""
    # Triangle: tip at (x,y), base perpendicular to direction
    s = size
    # Tip
    tx, ty = x, y
    # Base corners (rotate ±150° from direction)
    a1 = angle + math.radians(150)
    a2 = angle - math.radians(150)
    bx1 = x + s * math.cos(a1)
    by1 = y + s * math.sin(a1)
    bx2 = x + s * math.cos(a2)
    by2 = y + s * math.sin(a2)
    return (f'<polygon points="{tx:.1f},{ty:.1f} {bx1:.1f},{by1:.1f} '
            f'{bx2:.1f},{by2:.1f}" fill="{fill}"/>')


def expand_markers(svg_text: str) -> str:
    """Replace marker-end references with explicit arrowhead polygons."""
    marker_fills = _parse_marker_fills(svg_text)
    if not marker_fills:
        return svg_text

    arrows_to_add: list[str] = []

    # ── Process <line ... marker-end="url(#id)"/> ─────────────────────
    def _replace_line(m):
        el = m.group(0)
        mid_match = re.search(r'marker-end="url\(#([^)]+)\)"', el)
        if not mid_match:
            return el
        mid = mid_match.group(1)
        fill = marker_fills.get(mid, "#9CA3AF")
        try:
            ex, ey, angle = _endpoint_and_angle_line(el)
            arrows_to_add.append(_arrowhead_polygon(ex, ey, angle, fill))
        except Exception:
            pass
        # Remove the marker-end attribute (svglib ignores it anyway)
        return re.sub(r'\s*marker-end="[^"]*"', '', el)

    svg_text = re.sub(r'<line\b[^>]*marker-end="[^"]*"[^>]*/>', _replace_line, svg_text)

    # ── Process <path ... marker-end="url(#id)" .../> ────────────────
    def _replace_path(m):
        el = m.group(0)
        mid_match = re.search(r'marker-end="url\(#([^)]+)\)"', el)
        if not mid_match:
            return el
        mid = mid_match.group(1)
        fill = marker_fills.get(mid, "#9CA3AF")
        d_match = re.search(r'd="([^"]+)"', el)
        if d_match:
            result = _endpoint_and_angle_path(d_match.group(1))
            if result:
                ex, ey, angle = result
                arrows_to_add.append(_arrowhead_polygon(ex, ey, angle, fill))
        return re.sub(r'\s*marker-end="[^"]*"', '', el)

    svg_text = re.sub(r'<path\b[^>]*marker-end="[^"]*"[^>]*/>', _replace_path, svg_text)

    # Inject arrowhead polygons before the closing </svg>
    if arrows_to_add:
        arrow_block = "\n  <!-- arrowheads (expanded from markers) -->\n  "
        arrow_block += "\n  ".join(arrows_to_add)
        svg_text = svg_text.replace("</svg>", arrow_block + "\n</svg>")

    return svg_text


# ── Conversion logic ──────────────────────────────────────────────────────

def remap_svg_colors(svg_text: str) -> str:
    """Replace light-theme colors with dark-theme equivalents in SVG text."""
    result = svg_text

    # ── Named colors ──────────────────────────────────────────────────
    # fill="white" / stroke="white"  →  dark card background
    result = re.sub(r'(fill=")white(")', r'\g<1>#252540\2', result)
    result = re.sub(r'(stroke=")white(")', r'\g<1>#404060\2', result)

    # ── Semi-transparent whites → semi-transparent light grays ────────
    # These are used for overlays / frosted-glass effects on shapes.
    # On dark bg, make them semi-transparent light instead of white.
    result = re.sub(
        r'rgba\(255\s*,\s*255\s*,\s*255\s*,\s*([\d.]+)\)',
        lambda m: f"rgba(180,185,210,{m.group(1)})",
        result,
    )

    # ── Hex color map ─────────────────────────────────────────────────
    for light, dark in COLOR_MAP.items():
        result = result.replace(light, dark)
        result = result.replace(light.lower(), dark)
        result = result.replace(light.upper(), dark)
    return result


def svg_to_dark_png(svg_name: str) -> bytes:
    """Convert an SVG to a dark-themed transparent PNG at 300 DPI."""
    svg_path = IMAGES_DIR / svg_name
    if not svg_path.exists():
        raise FileNotFoundError(f"SVG not found: {svg_path}")

    # Read, remap colors, and expand markers into explicit arrowhead polygons
    svg_text = svg_path.read_text(encoding="utf-8")
    dark_svg = remap_svg_colors(svg_text)
    dark_svg = expand_markers(dark_svg)

    # Write to temp file for svglib
    tmp = OUTPUT_DIR / f"_tmp_{svg_name}"
    tmp.write_text(dark_svg, encoding="utf-8")
    try:
        drawing = svg2rlg(str(tmp))
        if drawing is None:
            raise RuntimeError(f"svglib could not parse: {svg_name}")

        # Render with magenta chroma key
        raw = renderPM.drawToString(drawing, fmt="PNG", dpi=DPI, bg=0xFF00FF)
        img = Image.open(io.BytesIO(raw)).convert("RGBA")

        # Replace magenta with transparent
        r, g, b, a = img.split()
        mr = r.point(lambda x: 1 if x == 255 else 0, "1")
        mg = g.point(lambda x: 1 if x == 0 else 0, "1")
        mb = b.point(lambda x: 1 if x == 255 else 0, "1")
        mask = ImageChops.logical_and(ImageChops.logical_and(mr, mg), mb)
        mask_l = mask.convert("L").point(lambda x: 255 if x else 0)
        a = Image.composite(Image.new("L", img.size, 0), a, mask_l)
        img = Image.merge("RGBA", (r, g, b, a))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        tmp.unlink(missing_ok=True)


def generate_all(svgs: list[str]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ok, fail = 0, 0
    for svg_name in svgs:
        png_name = Path(svg_name).stem + ".png"
        out_path = OUTPUT_DIR / png_name
        try:
            data = svg_to_dark_png(svg_name)
            out_path.write_bytes(data)
            size_kb = len(data) / 1024
            print(f"  OK  {png_name:50s}  ({size_kb:.0f} KB)")
            ok += 1
        except Exception as e:
            print(f"  FAIL  {svg_name}: {e}")
            fail += 1
    print(f"\nGenerated {ok} PNGs in {OUTPUT_DIR}")
    if fail:
        print(f"  ({fail} failures)")


def main():
    ap = argparse.ArgumentParser(description="Generate dark-themed PNGs for PPTX")
    ap.add_argument("--list", action="store_true", help="List files that would be generated")
    args = ap.parse_args()

    if args.list:
        for svg in ALL_SVGS:
            png = Path(svg).stem + ".png"
            exists = "EXISTS" if (OUTPUT_DIR / png).exists() else "MISSING"
            print(f"  {svg:50s} → pptx/{png:50s} [{exists}]")
        return

    print(f"Generating {len(ALL_SVGS)} dark-themed PNGs at {DPI} DPI...")
    print(f"Output: {OUTPUT_DIR}\n")
    generate_all(ALL_SVGS)


if __name__ == "__main__":
    main()
