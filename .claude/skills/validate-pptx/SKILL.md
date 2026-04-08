---
name: validate-pptx
description: >-
  Validate PowerPoint presentations for layout issues: text overlap, content overflow,
  images not fitting, tiny fonts, cramped spacing. Run after generating or editing
  create_*.py PPTX scripts. Use when writing python-pptx code or reviewing .pptx files.
allowed-tools: Read Bash Edit Write Grep Glob
argument-hint: "[pptx-file-or-create-script]"
---

# PowerPoint Slide Layout Validation

You are validating a PowerPoint presentation for layout quality. This skill has two modes:

## Mode 1: Validate a .pptx file

Run the validation script on the generated file:

```bash
python "${CLAUDE_SKILL_DIR}/scripts/validate_slides.py" "$ARGUMENTS"
```

Interpret the report and fix the **source `create_*.py` script** (not the .pptx directly).

## Mode 2: Review a create_*.py generation script

If the argument is a `.py` file, read it and audit the layout math manually using the rules below. Then generate the .pptx and run the validation script on the output.

---

## Layout Rules

This project uses widescreen slides: **13.333" x 7.5"** (the python-pptx default for widescreen).

### Rule 1: No Text-on-Text Overlap

Two text boxes overlap when their bounding rectangles intersect. Before placing any element, verify it won't collide with existing elements on the same slide.

**How to check in code:** For every `tb()` / `add_textbox()` / `bullets()` call on a slide, the rectangle `(left, top, left+width, top+height)` must NOT intersect with any other text element's rectangle on that slide. Card/background shapes behind text are fine — only flag overlap between two shapes that both carry visible text or images.

**Common causes:**
- Hardcoded Y positions that don't account for content above
- Loop-generated rows where `y = start + i * row_height` and `row_height` is too small for the font
- Two columns of content where width math causes horizontal overlap

### Rule 2: No Content Overflow

No shape may extend beyond the slide boundaries (right edge at 13.333", bottom edge at 7.5").

**How to check:** For every shape: `left + width <= 13.333` and `top + height <= 7.5`. Allow 0.05" tolerance.

**When content overflows — SPLIT to a new slide:**
- If a table or list has too many rows, split into "Page 1 of N" / "Page 2 of N" slides
- If bullet points exceed the slide, move the overflow bullets to a continuation slide with the same title + "(cont.)"
- If an image is too tall, give it a dedicated slide

### Rule 3: Images Must Fit

Pictures added via `add_picture()` or `add_svg()` must fit within the slide. If a picture's natural aspect ratio would cause overflow at the desired width:
- Reduce the width until both width and height fit
- Or move the image to its own dedicated slide at a comfortable size

### Rule 4: Minimum Font Size

Text smaller than **10pt** is unreadable in presentations. Flag any font below this threshold. Code blocks can go down to **9pt** but no lower.

### Rule 5: Adequate Spacing

Consecutive text elements should have at least **0.08"** vertical gap. Touching or near-touching text boxes look like rendering errors.

---

## Fix Strategy

When issues are found, fix them in the `create_*.py` source script:

### For OVERLAP issues:
1. Identify the two colliding `tb()` / `bullets()` / `card()` calls
2. Adjust `top` position of the lower element to clear the upper element's `top + height`
3. If there's no room, **split content to a new slide**

### For OVERFLOW issues:
1. If content exceeds bottom edge (7.5"): split to continuation slide
2. If content exceeds right edge (13.333"): reduce width or reflow to multiple lines
3. For data tables: reduce column count per slide, or use smaller font

### For TINY_FONT issues:
1. Increase font size to at least 10pt
2. If there's too much text to fit at 10pt, split to multiple slides
3. Prefer splitting content over shrinking fonts

### For CRAMPED issues:
1. Increase `row_height` or spacing multiplier in loops
2. If no room, split content to continuation slide

---

## Slide-Splitting Pattern

When content must be split across slides, use this pattern in the create_*.py script:

```python
# Split a long list into chunks that fit
items_per_slide = 6  # adjust based on font size and available height
for chunk_idx in range(0, len(items), items_per_slide):
    chunk = items[chunk_idx:chunk_idx + items_per_slide]
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s)
    suffix = f" ({chunk_idx // items_per_slide + 1}/{-(-len(items) // items_per_slide)})" if len(items) > items_per_slide else ""
    tb(s, 0.8, 0.3, 11.7, 0.7, f"Title{suffix}", 36, WHITE, True)
    for i, item in enumerate(chunk):
        y = 1.2 + i * row_height
        # ... render item at y
```

---

## Validation Workflow

1. **Read** the create_*.py script to understand the slide structure (scripts are in `pptx_scripts/`)
2. **Run** the script to generate the .pptx: `python pptx_scripts/create_*.py`
3. **Validate** the output: `python "${CLAUDE_SKILL_DIR}/scripts/validate_slides.py" output.pptx`
4. **Fix** any issues in the create_*.py script (not the .pptx)
5. **Regenerate** and **re-validate** until clean
6. Report the final validation result to the user
