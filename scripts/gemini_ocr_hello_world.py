"""Compatibility entry point. The provider is selected exclusively in .env."""
from hello_world import main


if __name__ == "__main__":
    main(ocr=True)
