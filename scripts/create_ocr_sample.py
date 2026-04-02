#!/usr/bin/env python3
"""Generate a sample JPG image with text for OCR testing."""

from PIL import Image, ImageDraw, ImageFont

img = Image.new("RGB", (600, 300), color="white")
draw = ImageDraw.Draw(img)

# Use a large default font
try:
    font = ImageFont.truetype("arial.ttf", 28)
    font_small = ImageFont.truetype("arial.ttf", 20)
except OSError:
    font = ImageFont.load_default(size=28)
    font_small = ImageFont.load_default(size=20)

draw.text((40, 30), "INVOICE #2024-0042", fill="black", font=font)
draw.text((40, 80), "Date: April 1, 2026", fill="black", font=font_small)
draw.text((40, 115), "Customer: Acme Corp.", fill="black", font=font_small)
draw.text((40, 160), "Item              Qty    Price", fill="gray", font=font_small)
draw.line([(40, 185), (560, 185)], fill="gray", width=1)
draw.text((40, 195), "Widget A           3    $12.99", fill="black", font=font_small)
draw.text((40, 225), "Gadget B           1    $49.50", fill="black", font=font_small)
draw.line([(40, 255), (560, 255)], fill="gray", width=1)
draw.text((40, 265), "Total:                   $88.47", fill="black", font=font)

img.save("ocr_sample.jpg", quality=95)
print("Created ocr_sample.jpg")
