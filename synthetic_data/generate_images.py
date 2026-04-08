#!/usr/bin/env python3
"""
Synthetic document image generator for OCR testing.

Generates realistic document images (invoices, receipts, letters, forms, reports)
with configurable degradation effects (noise, rotation, lighting, blur, dirt,
paper aging) to simulate real-world scanning conditions.

Configuration is read from ``synthetic_data/config.json``.

Usage:
    # Generate all enabled documents with all output variants
    python synthetic_data/generate_images.py

    # Generate only invoices
    python synthetic_data/generate_images.py --type invoice

    # Generate only clean variants
    python synthetic_data/generate_images.py --variant clean

    # Generate a specific type and variant
    python synthetic_data/generate_images.py --type receipt --variant dirty

    # List available document types and variants
    python synthetic_data/generate_images.py --list

    # Override output directory
    python synthetic_data/generate_images.py --output-dir /tmp/ocr_images
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

# ── Paths ────────────────────────────────────────────────────────────────────

SYNTHETIC_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SYNTHETIC_DIR / "config.json"


def load_config() -> dict:
    """Load generation config from config.json."""
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


# ── Font helpers ─────────────────────────────────────────────────────────────

def _load_font(family: str, size: int) -> ImageFont.FreeTypeFont:
    """Load a TrueType font with fallback to Pillow default."""
    try:
        return ImageFont.truetype(family, size)
    except OSError:
        return ImageFont.load_default(size=size)


class FontSet:
    """Pre-loaded font set for document rendering."""

    def __init__(self, cfg: dict):
        family = cfg.get("font_family", "arial.ttf")
        self.title = _load_font(family, cfg.get("font_size_title", 28))
        self.body = _load_font(family, cfg.get("font_size_body", 18))
        self.small = _load_font(family, cfg.get("font_size_small", 14))


# ── Document generators ─────────────────────────────────────────────────────
# Each generator returns a clean PIL Image.

def _gen_invoice(width: int, height: int, fonts: FontSet, variant_idx: int) -> Image.Image:
    """Generate an invoice document image."""
    invoices = [
        {
            "number": "INV-2026-0042",
            "date": "April 1, 2026",
            "customer": "Acme Corp.",
            "items": [
                ("Widget A", 3, 12.99),
                ("Gadget B", 1, 49.50),
                ("Connector C", 5, 3.25),
            ],
        },
        {
            "number": "INV-2026-0089",
            "date": "March 15, 2026",
            "customer": "TechStart Inc.",
            "items": [
                ("Cloud License (Annual)", 1, 2400.00),
                ("Support Package", 1, 599.99),
                ("Setup Fee", 1, 150.00),
            ],
        },
        {
            "number": "INV-2026-0117",
            "date": "February 28, 2026",
            "customer": "GreenLeaf Solutions",
            "items": [
                ("Consulting (hours)", 16, 125.00),
                ("Training Session", 2, 350.00),
                ("Documentation", 1, 200.00),
            ],
        },
    ]
    data = invoices[variant_idx % len(invoices)]

    img = Image.new("RGB", (width, height), color="#FFFFFF")
    draw = ImageDraw.Draw(img)

    y = 30
    draw.text((40, y), f"INVOICE {data['number']}", fill="#1a1a1a", font=fonts.title)
    y += 50
    draw.text((40, y), f"Date: {data['date']}", fill="#333333", font=fonts.body)
    y += 28
    draw.text((40, y), f"Customer: {data['customer']}", fill="#333333", font=fonts.body)
    y += 40

    # Header row
    draw.text((40, y), "Item", fill="#666666", font=fonts.small)
    draw.text((400, y), "Qty", fill="#666666", font=fonts.small)
    draw.text((500, y), "Unit Price", fill="#666666", font=fonts.small)
    draw.text((640, y), "Total", fill="#666666", font=fonts.small)
    y += 22
    draw.line([(40, y), (width - 40, y)], fill="#CCCCCC", width=1)
    y += 8

    total = 0.0
    for name, qty, price in data["items"]:
        line_total = qty * price
        total += line_total
        draw.text((40, y), name, fill="#1a1a1a", font=fonts.body)
        draw.text((400, y), str(qty), fill="#1a1a1a", font=fonts.body)
        draw.text((500, y), f"${price:,.2f}", fill="#1a1a1a", font=fonts.body)
        draw.text((640, y), f"${line_total:,.2f}", fill="#1a1a1a", font=fonts.body)
        y += 26

    y += 4
    draw.line([(40, y), (width - 40, y)], fill="#CCCCCC", width=1)
    y += 12
    draw.text((500, y), "TOTAL:", fill="#1a1a1a", font=fonts.title)
    draw.text((640, y), f"${total:,.2f}", fill="#1a1a1a", font=fonts.title)

    return img


def _gen_receipt(width: int, height: int, fonts: FontSet, variant_idx: int) -> Image.Image:
    """Generate a retail receipt image."""
    receipts = [
        {
            "store": "CORNER MARKET",
            "address": "123 Main St, Springfield",
            "items": [
                ("Organic Milk 1L", 4.99),
                ("Whole Wheat Bread", 3.49),
                ("Free Range Eggs (12)", 6.99),
                ("Bananas (bunch)", 2.29),
                ("Cheddar Cheese 200g", 5.49),
            ],
            "payment": "VISA **** 4821",
            "date": "04/01/2026 14:32",
        },
        {
            "store": "QUICK ELECTRONICS",
            "address": "456 Tech Blvd, Suite 12",
            "items": [
                ("USB-C Cable 2m", 12.99),
                ("Screen Protector", 9.99),
                ("Wireless Mouse", 24.99),
            ],
            "payment": "MASTERCARD **** 7733",
            "date": "03/28/2026 10:15",
        },
    ]
    data = receipts[variant_idx % len(receipts)]

    img = Image.new("RGB", (width, height), color="#FAFAFA")
    draw = ImageDraw.Draw(img)
    cx = width // 2

    y = 25
    draw.text((cx, y), data["store"], fill="#000000", font=fonts.title, anchor="mt")
    y += 35
    draw.text((cx, y), data["address"], fill="#555555", font=fonts.small, anchor="mt")
    y += 25
    draw.text((cx, y), f"Date: {data['date']}", fill="#555555", font=fonts.small, anchor="mt")
    y += 25

    draw.line([(60, y), (width - 60, y)], fill="#AAAAAA", width=1)
    y += 12

    total = 0.0
    for name, price in data["items"]:
        total += price
        draw.text((60, y), name, fill="#1a1a1a", font=fonts.body)
        draw.text((width - 60, y), f"${price:.2f}", fill="#1a1a1a", font=fonts.body, anchor="rt")
        y += 24

    y += 6
    draw.line([(60, y), (width - 60, y)], fill="#AAAAAA", width=1)
    y += 10
    draw.text((60, y), "TOTAL", fill="#000000", font=fonts.title)
    draw.text((width - 60, y), f"${total:.2f}", fill="#000000", font=fonts.title, anchor="rt")
    y += 35
    draw.text((cx, y), f"Paid: {data['payment']}", fill="#555555", font=fonts.small, anchor="mt")
    y += 22
    draw.text((cx, y), "Thank you for your purchase!", fill="#777777", font=fonts.small, anchor="mt")

    return img


def _gen_letter(width: int, height: int, fonts: FontSet, variant_idx: int) -> Image.Image:
    """Generate a formal business letter image."""
    letters = [
        {
            "sender": "DataFlow Analytics Ltd.",
            "sender_addr": "789 Innovation Drive, San Jose, CA 95112",
            "recipient": "Ms. Sarah Chen, CTO",
            "recipient_addr": "TechForward Inc., 321 Enterprise Ave, Austin, TX 78701",
            "date": "April 1, 2026",
            "subject": "Partnership Proposal — Data Integration Platform",
            "body": [
                "Dear Ms. Chen,",
                "",
                "We are writing to propose a strategic partnership between",
                "DataFlow Analytics and TechForward Inc. Our data integration",
                "platform would complement your existing analytics suite,",
                "enabling your clients to consolidate data sources seamlessly.",
                "",
                "We believe this collaboration could increase processing",
                "efficiency by 40% while reducing integration costs.",
                "",
                "We would welcome the opportunity to discuss this further.",
                "",
                "Sincerely,",
                "James Morrison, VP Business Development",
            ],
        },
        {
            "sender": "GreenEnergy Solutions",
            "sender_addr": "55 Solar Way, Portland, OR 97201",
            "recipient": "Mr. David Park, Facilities Manager",
            "recipient_addr": "Westside Commercial Group, 100 Market St, Portland, OR 97204",
            "date": "March 22, 2026",
            "subject": "Annual Maintenance Report — Solar Panel Array",
            "body": [
                "Dear Mr. Park,",
                "",
                "Please find below the summary of our annual inspection of",
                "the rooftop solar installation at your Market Street facility.",
                "",
                "All 48 panels passed efficiency testing (avg 94.2%).",
                "Two inverter units were recalibrated. No replacements needed.",
                "Estimated annual output: 62,400 kWh (up 3% from last year).",
                "",
                "Next scheduled maintenance: March 2027.",
                "",
                "Best regards,",
                "Lisa Nguyen, Senior Technician",
            ],
        },
    ]
    data = letters[variant_idx % len(letters)]

    img = Image.new("RGB", (width, height), color="#FFFFFF")
    draw = ImageDraw.Draw(img)

    y = 30
    draw.text((40, y), data["sender"], fill="#1a1a1a", font=fonts.title)
    y += 30
    draw.text((40, y), data["sender_addr"], fill="#555555", font=fonts.small)
    y += 30
    draw.text((40, y), data["date"], fill="#333333", font=fonts.body)
    y += 30
    draw.text((40, y), data["recipient"], fill="#333333", font=fonts.body)
    y += 22
    draw.text((40, y), data["recipient_addr"], fill="#555555", font=fonts.small)
    y += 30
    draw.text((40, y), f"Re: {data['subject']}", fill="#1a1a1a", font=fonts.body)
    y += 30

    draw.line([(40, y), (width - 40, y)], fill="#DDDDDD", width=1)
    y += 15

    for line in data["body"]:
        if line == "":
            y += 10
        else:
            draw.text((40, y), line, fill="#1a1a1a", font=fonts.body)
            y += 22

    return img


def _gen_form(width: int, height: int, fonts: FontSet, variant_idx: int) -> Image.Image:
    """Generate a filled-in form image."""
    forms = [
        {
            "title": "EMPLOYEE ONBOARDING FORM",
            "fields": [
                ("Full Name", "Alexandra M. Rivera"),
                ("Employee ID", "EMP-2026-0384"),
                ("Department", "Engineering — Backend Team"),
                ("Start Date", "April 15, 2026"),
                ("Manager", "Kevin O'Brien"),
                ("Office Location", "Building C, Floor 3, Desk 42"),
                ("Email", "a.rivera@company.com"),
                ("Emergency Contact", "Miguel Rivera — (555) 012-3456"),
            ],
        },
        {
            "title": "SERVICE REQUEST FORM",
            "fields": [
                ("Request ID", "SR-2026-1102"),
                ("Submitted By", "Operations Team — Floor 5"),
                ("Category", "IT Infrastructure"),
                ("Priority", "High"),
                ("Description", "Network switch replacement needed in"),
                ("", "server room B. Current unit showing errors."),
                ("Requested Date", "April 3, 2026"),
                ("Approved By", "Pending — IT Manager Review"),
            ],
        },
    ]
    data = forms[variant_idx % len(forms)]

    img = Image.new("RGB", (width, height), color="#FFFFFF")
    draw = ImageDraw.Draw(img)

    y = 30
    draw.text((width // 2, y), data["title"], fill="#1a1a1a", font=fonts.title, anchor="mt")
    y += 50

    draw.line([(40, y), (width - 40, y)], fill="#CCCCCC", width=2)
    y += 15

    for label, value in data["fields"]:
        if label:
            draw.text((40, y), f"{label}:", fill="#666666", font=fonts.small)
        draw.text((220, y), value, fill="#1a1a1a", font=fonts.body)
        y += 28
        # Underline for form field look
        draw.line([(220, y - 4), (width - 40, y - 4)], fill="#EEEEEE", width=1)

    y += 20
    draw.line([(40, y), (width - 40, y)], fill="#CCCCCC", width=2)
    y += 15
    draw.text((40, y), "Signature: _______________________", fill="#999999", font=fonts.body)
    y += 28
    draw.text((40, y), "Date: _______________", fill="#999999", font=fonts.body)

    return img


def _gen_report(width: int, height: int, fonts: FontSet, variant_idx: int) -> Image.Image:
    """Generate a summary report image."""
    reports = [
        {
            "title": "Q1 2026 — PERFORMANCE SUMMARY REPORT",
            "org": "DataFlow Analytics — Internal",
            "date": "April 1, 2026",
            "sections": [
                ("Key Metrics", [
                    "Revenue:  $1.24M  (+12% QoQ)",
                    "Active Users:  8,420  (+18% QoQ)",
                    "Uptime:  99.97%",
                    "Avg Response Time:  142ms  (-8% QoQ)",
                ]),
                ("Highlights", [
                    "- Launched v3.2 with real-time dashboards",
                    "- Onboarded 3 enterprise clients",
                    "- Reduced infrastructure costs by 15%",
                ]),
                ("Action Items", [
                    "1. Scale ingestion pipeline to 50K events/sec",
                    "2. Complete SOC 2 Type II audit by June",
                    "3. Hire 2 senior backend engineers",
                ]),
            ],
        },
    ]
    data = reports[variant_idx % len(reports)]

    img = Image.new("RGB", (width, height), color="#FFFFFF")
    draw = ImageDraw.Draw(img)

    y = 25
    draw.text((width // 2, y), data["title"], fill="#1a1a1a", font=fonts.title, anchor="mt")
    y += 32
    draw.text((width // 2, y), data["org"], fill="#666666", font=fonts.small, anchor="mt")
    y += 18
    draw.text((width // 2, y), data["date"], fill="#666666", font=fonts.small, anchor="mt")
    y += 28
    draw.line([(40, y), (width - 40, y)], fill="#1a1a1a", width=2)
    y += 15

    for section_title, lines in data["sections"]:
        draw.text((40, y), section_title, fill="#1a1a1a", font=fonts.body)
        y += 26
        for line in lines:
            draw.text((60, y), line, fill="#333333", font=fonts.small)
            y += 20
        y += 10

    return img


GENERATORS = {
    "invoice": _gen_invoice,
    "receipt": _gen_receipt,
    "letter": _gen_letter,
    "form": _gen_form,
    "report": _gen_report,
}


# ── Degradation effects ─────────────────────────────────────────────────────

def _apply_noise(img: Image.Image, cfg: dict) -> Image.Image:
    """Add Gaussian-like noise to simulate scanner artifacts."""
    lo, hi = cfg.get("intensity_range", [0.02, 0.08])
    intensity = random.uniform(lo, hi)
    pixels = img.load()
    w, h = img.size
    for _ in range(int(w * h * intensity)):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        offset = random.randint(-40, 40)
        r, g, b = pixels[x, y]
        pixels[x, y] = (
            max(0, min(255, r + offset)),
            max(0, min(255, g + offset)),
            max(0, min(255, b + offset)),
        )
    return img


def _apply_rotation(img: Image.Image, cfg: dict) -> Image.Image:
    """Rotate image slightly to simulate misaligned scanning."""
    lo, hi = cfg.get("angle_range", [-5, 5])
    angle = random.uniform(lo, hi)
    return img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))


def _apply_lighting(img: Image.Image, cfg: dict) -> Image.Image:
    """Apply uneven lighting / brightness variation."""
    lo, hi = cfg.get("brightness_range", [0.7, 1.3])
    brightness = random.uniform(lo, hi)
    img = ImageEnhance.Brightness(img).enhance(brightness)

    if cfg.get("gradient_enabled", True):
        # Overlay a subtle gradient to simulate uneven lighting
        w, h = img.size
        gradient = Image.new("L", (w, h))
        gpx = gradient.load()
        # Random gradient direction
        angle_rad = random.uniform(0, 2 * math.pi)
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
        for gy in range(h):
            for gx in range(w):
                # Normalized position along gradient direction
                norm = (gx * cos_a + gy * sin_a) / (w + h)
                # Map to brightness multiplier (0.9 to 1.1 range)
                val = int(255 * (0.92 + 0.16 * norm))
                gpx[gx, gy] = max(0, min(255, val))
        gradient_rgb = Image.merge("RGB", [gradient, gradient, gradient])
        from PIL import ImageChops
        img = ImageChops.multiply(img, gradient_rgb)
    return img


def _apply_blur(img: Image.Image, cfg: dict) -> Image.Image:
    """Apply Gaussian blur to simulate out-of-focus capture."""
    lo, hi = cfg.get("radius_range", [0.5, 1.5])
    radius = random.uniform(lo, hi)
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def _apply_dirt(img: Image.Image, cfg: dict) -> Image.Image:
    """Add random dark spots to simulate dirt or smudges."""
    lo_count, hi_count = cfg.get("spot_count_range", [3, 12])
    lo_size, hi_size = cfg.get("spot_size_range", [2, 8])
    count = random.randint(lo_count, hi_count)
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(count):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        r = random.randint(lo_size, hi_size)
        # Semi-transparent dark spot
        gray = random.randint(60, 140)
        draw.ellipse(
            [(x - r, y - r), (x + r, y + r)],
            fill=(gray, gray, gray),
        )
    return img


def _apply_paper_aging(img: Image.Image, cfg: dict) -> Image.Image:
    """Yellow the paper to simulate document aging."""
    lo, hi = cfg.get("yellowing_intensity_range", [0.05, 0.15])
    intensity = random.uniform(lo, hi)
    w, h = img.size
    # Create a sepia-toned overlay
    overlay = Image.new("RGB", (w, h), (
        int(255 * (1.0)),
        int(255 * (0.95 - intensity * 0.3)),
        int(255 * (0.85 - intensity)),
    ))
    return Image.blend(img, overlay, alpha=intensity)


DEGRADATION_FNS = {
    "noise": _apply_noise,
    "rotation": _apply_rotation,
    "lighting": _apply_lighting,
    "blur": _apply_blur,
    "dirt": _apply_dirt,
    "paper_aging": _apply_paper_aging,
}


# ── Main generation logic ───────────────────────────────────────────────────

def generate_image(
    doc_type: str,
    variant_idx: int,
    output_variant: str,
    config: dict,
    output_dir: Path | None = None,
) -> Path:
    """Generate a single document image with optional degradation.

    Returns the path to the saved image file.
    """
    img_cfg = config["image_generation"]
    w, h = img_cfg.get("default_size", [800, 400])
    fmt = img_cfg.get("default_format", "jpg")
    quality = img_cfg.get("default_quality", 95)
    fonts = FontSet(img_cfg)

    generator = GENERATORS[doc_type]
    img = generator(w, h, fonts, variant_idx)

    # Apply degradations for the chosen output variant
    variant_cfg = img_cfg["output_variants"].get(output_variant, {})
    degradation_names = variant_cfg.get("degradations", [])
    for deg_name in degradation_names:
        deg_cfg = img_cfg["degradations"].get(deg_name, {})
        if deg_cfg.get("enabled", True):
            fn = DEGRADATION_FNS.get(deg_name)
            if fn:
                img = fn(img, deg_cfg)

    # Save
    out_dir = output_dir or (SYNTHETIC_DIR / img_cfg.get("output_dir", "images"))
    out_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{doc_type}_{variant_idx:02d}_{output_variant}.{fmt}"
    out_path = out_dir / filename

    save_kwargs = {}
    if fmt.lower() in ("jpg", "jpeg"):
        save_kwargs["quality"] = quality
    img.save(out_path, **save_kwargs)

    return out_path


def generate_all(
    config: dict,
    doc_filter: str | None = None,
    variant_filter: str | None = None,
    output_dir: Path | None = None,
) -> list[Path]:
    """Generate all configured document images.

    Parameters:
        config: Loaded config dict.
        doc_filter: If set, only generate this document type.
        variant_filter: If set, only generate this output variant.
        output_dir: Override output directory.

    Returns list of generated file paths.
    """
    img_cfg = config["image_generation"]
    documents = img_cfg["documents"]
    output_variants = img_cfg["output_variants"]

    paths = []
    for doc in documents:
        if not doc.get("enabled", True):
            continue
        doc_type = doc["name"]
        if doc_filter and doc_type != doc_filter:
            continue
        if doc_type not in GENERATORS:
            print(f"  WARNING: No generator for '{doc_type}', skipping.")
            continue

        num_variants = doc.get("variants", 1)
        for vi in range(num_variants):
            for ov_name in output_variants:
                if variant_filter and ov_name != variant_filter:
                    continue
                path = generate_image(doc_type, vi, ov_name, config, output_dir)
                paths.append(path)
                print(f"  Created: {path.name}")

    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic document images for OCR testing.",
    )
    parser.add_argument(
        "--type",
        choices=list(GENERATORS.keys()),
        help="Generate only this document type.",
    )
    parser.add_argument(
        "--variant",
        choices=["clean", "scanned", "dirty"],
        help="Generate only this output variant.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override output directory.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available document types and variants, then exit.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible degradation (default: 42).",
    )
    args = parser.parse_args()

    config = load_config()

    if args.list:
        img_cfg = config["image_generation"]
        print("\nDocument types:")
        for doc in img_cfg["documents"]:
            status = "enabled" if doc.get("enabled", True) else "disabled"
            print(f"  {doc['name']:12s}  ({doc.get('variants', 1)} variants, {status}) — {doc['description']}")
        print("\nOutput variants:")
        for name, ov in img_cfg["output_variants"].items():
            degs = ", ".join(ov.get("degradations", [])) or "none"
            print(f"  {name:10s} — {ov['description']}  [{degs}]")
        print("\nDegradation effects:")
        for name, deg in img_cfg["degradations"].items():
            status = "enabled" if deg.get("enabled", True) else "disabled"
            print(f"  {name:14s} ({status}) — {deg['description']}")
        return

    random.seed(args.seed)

    print("Generating synthetic document images...")
    paths = generate_all(
        config,
        doc_filter=args.type,
        variant_filter=args.variant,
        output_dir=args.output_dir,
    )
    print(f"\nDone! Generated {len(paths)} image(s).")


if __name__ == "__main__":
    main()
