"""Send one text or JPEG example to the active provider and trace it."""
import base64
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from labs._lab_common import MODEL, get_provider, langfuse, traced_llm_call


def main(ocr=False):
    message = {"role": "user", "content": "Say hello in one short sentence."}
    if ocr:
        image = Path(os.getenv("OCR_IMAGE_PATH") or ROOT / "synthetic_data/images/invoice_00_clean.jpg")
        if not image.is_file():
            raise SystemExit("Set OCR_IMAGE_PATH to a JPEG or run synthetic_data/generate_images.py.")
        message.update(content="Extract the text as plain text, preserving layout.",
                       images=[base64.b64encode(image.read_bytes()).decode("ascii")])
    print(f"Using {get_provider()} / {MODEL}")
    try:
        with langfuse.start_as_current_observation(name="hello-ocr" if ocr else "hello-world") as root:
            answer = traced_llm_call([message])
            root.update(output=answer)
            print(answer)
            print(langfuse.get_trace_url())
    finally:
        langfuse.flush()


if __name__ == "__main__":
    main("--ocr" in sys.argv)
