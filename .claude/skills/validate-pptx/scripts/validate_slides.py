#!/usr/bin/env python3
"""
Validate PowerPoint slides for layout issues.

Checks every slide for:
  - Text-on-text overlap (bounding-box intersection of any two shapes)
  - Content overflow   (shapes extending past slide right/bottom edge)
  - Image overflow     (pictures that don't fit within slide bounds)
  - Tiny font          (font sizes below a readable threshold)
  - Cramped spacing    (vertical gap between consecutive elements < threshold)

Usage:
    python validate_slides.py <file.pptx> [--min-font 10] [--min-gap 0.1] [--json]

Exit codes:
    0  — no issues found
    1  — issues found (report printed)
    2  — file not found / parse error
"""

import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

try:
    from pptx import Presentation
    from pptx.util import Inches, Emu
except ImportError:
    print("ERROR: python-pptx not installed.  Run: pip install python-pptx")
    sys.exit(2)


# ── geometry helpers ───────────────────────────────────────────────────────

def emu_to_inches(val):
    """Convert EMU to inches (1 inch = 914400 EMU)."""
    return val / 914_400 if val else 0.0


def bbox(shape):
    """Return (left, top, right, bottom) in inches."""
    l = emu_to_inches(shape.left)
    t = emu_to_inches(shape.top)
    r = l + emu_to_inches(shape.width)
    b = t + emu_to_inches(shape.height)
    return l, t, r, b


def overlaps(a, b):
    """True when two (l, t, r, b) rectangles overlap with nonzero area."""
    al, at, ar, ab = a
    bl, bt, br, bb = b
    return al < br and ar > bl and at < bb and ab > bt


def overlap_area(a, b):
    """Intersection area in sq-inches (0 if no overlap)."""
    al, at, ar, ab = a
    bl, bt, br, bb = b
    dx = max(0, min(ar, br) - max(al, bl))
    dy = max(0, min(ab, bb) - max(at, bt))
    return dx * dy


def vertical_gap(upper_bbox, lower_bbox):
    """Vertical gap between bottom of *upper* and top of *lower* (inches)."""
    return lower_bbox[1] - upper_bbox[3]


# ── font-size extraction ──────────────────────────────────────────────────

def min_font_size_pt(shape):
    """Return the smallest font size (in pt) used inside a shape, or None."""
    if not shape.has_text_frame:
        return None
    sizes = []
    for para in shape.text_frame.paragraphs:
        for run in para.runs:
            if run.font.size is not None:
                sizes.append(run.font.size.pt)
    return min(sizes) if sizes else None


# ── main validation ───────────────────────────────────────────────────────

def validate(pptx_path: str, *, min_font: float = 10.0,
             min_gap: float = 0.08) -> dict:
    """Analyse *pptx_path* and return a structured report."""
    path = Path(pptx_path)
    if not path.exists():
        return {"error": f"File not found: {pptx_path}"}

    try:
        prs = Presentation(path)
    except Exception as exc:
        return {"error": f"Cannot open {pptx_path}: {exc}"}

    slide_w = emu_to_inches(prs.slide_width)
    slide_h = emu_to_inches(prs.slide_height)
    all_issues: list[dict] = []

    for slide_idx, slide in enumerate(prs.slides, 1):
        issues: list[dict] = []

        # Collect shapes that have a measurable bounding box
        shapes = []
        for sh in slide.shapes:
            if sh.left is None or sh.top is None:
                continue
            shapes.append(sh)

        bboxes = [(sh, bbox(sh)) for sh in shapes]

        # ── helpers for content classification ────────────────────────
        def _is_content(sh):
            """True if the shape carries its own visible content (text or picture)."""
            if sh.shape_type is not None and sh.shape_type == 13:  # PICTURE
                return True
            return sh.has_text_frame and sh.text.strip()

        def _is_background_card(sh):
            """True if the shape is a filled rectangle with no text (background card)."""
            if sh.has_text_frame and sh.text.strip():
                return False
            # Auto-shapes (rectangles, rounded rects) used as cards
            try:
                return sh.shape_type in (1, 5)  # RECTANGLE, ROUNDED_RECTANGLE
            except Exception:
                return False

        def _contains(outer, inner):
            """True if *outer* bbox fully contains *inner* bbox (card wrapping text)."""
            ol, ot, ore, ob = outer
            il, it, ire, ib = inner
            return ol <= il + 0.1 and ot <= it + 0.1 and ore >= ire - 0.1 and ob >= ib - 0.1

        # ── 1. Overlap detection ───────────────────���──────────────────
        for i in range(len(bboxes)):
            sh_a, bb_a = bboxes[i]
            for j in range(i + 1, len(bboxes)):
                sh_b, bb_b = bboxes[j]
                area = overlap_area(bb_a, bb_b)
                if area < 0.01:                       # ignore < 0.01 sq-in
                    continue

                # Skip background-card + text-on-card combos (intentional layering)
                if _is_background_card(sh_a) and _contains(bb_a, bb_b):
                    continue
                if _is_background_card(sh_b) and _contains(bb_b, bb_a):
                    continue

                # Only flag when both shapes carry visible content
                if not (_is_content(sh_a) and _is_content(sh_b)):
                    continue

                # Skip title+subtitle overlap: first two text boxes on a slide
                # commonly overlap by design (title tall box + subtitle below it)
                if (i == 0 and j == 1 and
                        sh_a.has_text_frame and sh_b.has_text_frame and
                        not (sh_a.shape_type == 13 or sh_b.shape_type == 13)):
                    shorter = min(len(sh_a.text), len(sh_b.text))
                    if shorter < 200 and area < 2.0:
                        continue

                # Skip label+description pairs stacked inside a card:
                # Two text boxes at similar left, one short (heading), one longer
                # (description), with moderate overlap from tight vertical stacking.
                # Also covers centered heading+subtitle inside a card box.
                if (sh_a.has_text_frame and sh_b.has_text_frame and
                        abs(bb_a[0] - bb_b[0]) < 0.5 and area < 1.5):
                    shorter = min(len(sh_a.text.strip()), len(sh_b.text.strip()))
                    if shorter < 100:
                        continue

                issues.append({
                    "type": "OVERLAP",
                    "severity": "high" if area > 0.5 else "medium",
                    "shapes": [sh_a.name, sh_b.name],
                    "overlap_sq_in": round(area, 3),
                    "msg": (f"'{sh_a.name}' and '{sh_b.name}' overlap "
                            f"by {area:.2f} sq in — "
                            f"texts: \"{sh_a.text[:40]}...\" / \"{sh_b.text[:40]}...\""),
                })

        # ── 2. Overflow detection ─────────────────────────────────────
        for sh, (l, t, r, b) in bboxes:
            overflows = []
            if r > slide_w + 0.05:        # 0.05 in tolerance
                overflows.append(f"right by {r - slide_w:.2f}\"")
            if b > slide_h + 0.05:
                overflows.append(f"bottom by {b - slide_h:.2f}\"")
            if l < -0.05:
                overflows.append(f"left by {abs(l):.2f}\"")
            if t < -0.05:
                overflows.append(f"top by {abs(t):.2f}\"")
            if overflows:
                issues.append({
                    "type": "OVERFLOW",
                    "severity": "high",
                    "shape": sh.name,
                    "msg": f"'{sh.name}' overflows slide: {', '.join(overflows)}",
                })

        # ── 3. Tiny font detection ────────────────────────────────────
        for sh, _ in bboxes:
            fs = min_font_size_pt(sh)
            if fs is not None and fs < min_font:
                issues.append({
                    "type": "TINY_FONT",
                    "severity": "low",
                    "shape": sh.name,
                    "font_pt": fs,
                    "msg": f"'{sh.name}' uses {fs}pt font (min recommended: {min_font}pt)",
                })

        # ── 4. Cramped vertical spacing ────���──────────────────────────
        # Sort content-carrying shapes by top, then check gaps
        content_bbs = [(sh, bb) for sh, bb in bboxes
                       if sh.has_text_frame and sh.text.strip()
                       and not _is_background_card(sh)]
        sorted_cbs = sorted(content_bbs, key=lambda x: x[1][1])
        for k in range(len(sorted_cbs) - 1):
            sh_u, bb_u = sorted_cbs[k]
            sh_l, bb_l = sorted_cbs[k + 1]
            gap = vertical_gap(bb_u, bb_l)
            # Skip pairs that share the same card (label + description pattern)
            # Heuristic: both are narrow (<4"), close horizontally, gap ~ 0
            same_column = abs(bb_u[0] - bb_l[0]) < 0.3
            both_short = len(sh_u.text) < 60 and len(sh_l.text) < 60
            if same_column and both_short and abs(gap) < 0.02:
                continue   # intentional label+description pair
            if -0.01 < gap < min_gap:
                issues.append({
                    "type": "CRAMPED",
                    "severity": "low",
                    "shapes": [sh_u.name, sh_l.name],
                    "gap_in": round(gap, 3),
                    "msg": (f"'{sh_u.name}' and '{sh_l.name}' have only "
                            f"{gap:.2f}\" vertical gap — "
                            f"\"{sh_u.text[:30]}\" / \"{sh_l.text[:30]}\""),
                })

        if issues:
            all_issues.append({"slide": slide_idx, "issues": issues})

    return {
        "file": str(path),
        "slide_size": f"{slide_w:.1f}\" x {slide_h:.1f}\"",
        "slides_total": len(prs.slides),
        "slides_with_issues": len(all_issues),
        "total_issues": sum(len(s["issues"]) for s in all_issues),
        "slides": all_issues,
    }


# ── CLI ────────────────────────────────────────────────────────────────────

def print_report(report: dict) -> None:
    if "error" in report:
        print(f"ERROR: {report['error']}")
        return

    w = 64
    print(f"\n{'=' * w}")
    print(f"  PowerPoint Validation Report")
    print(f"{'=' * w}")
    print(f"  File       : {report['file']}")
    print(f"  Slide size : {report['slide_size']}")
    print(f"  Total slides       : {report['slides_total']}")
    print(f"  Slides with issues : {report['slides_with_issues']}")
    print(f"  Total issues       : {report['total_issues']}")

    if not report["slides"]:
        print(f"\n  {'=' * (w - 2)}")
        print(f"  No layout issues detected!")
        print(f"  {'=' * (w - 2)}\n")
        return

    for slide_info in report["slides"]:
        print(f"\n{'─' * w}")
        print(f"  Slide {slide_info['slide']}:")
        for iss in slide_info["issues"]:
            sev = iss.get("severity", "?").upper()
            print(f"    [{sev:6s}] [{iss['type']:10s}] {iss['msg']}")

    print(f"\n{'=' * w}")

    # Summary by type
    from collections import Counter
    type_counts = Counter()
    for s in report["slides"]:
        for iss in s["issues"]:
            type_counts[iss["type"]] += 1
    print("  Summary:")
    for t, c in type_counts.most_common():
        print(f"    {t:12s}  {c}")
    print(f"{'=' * w}\n")


def main():
    ap = argparse.ArgumentParser(description="Validate PPTX slide layouts")
    ap.add_argument("file", help="Path to .pptx file")
    ap.add_argument("--min-font", type=float, default=10.0,
                    help="Minimum readable font size in pt (default: 10)")
    ap.add_argument("--min-gap", type=float, default=0.08,
                    help="Minimum vertical gap in inches (default: 0.08)")
    ap.add_argument("--json", action="store_true",
                    help="Output raw JSON instead of human-readable report")
    args = ap.parse_args()

    report = validate(args.file, min_font=args.min_font, min_gap=args.min_gap)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)

    if "error" in report:
        sys.exit(2)
    sys.exit(1 if report["total_issues"] > 0 else 0)


if __name__ == "__main__":
    main()
