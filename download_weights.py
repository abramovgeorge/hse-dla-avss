import argparse
from pathlib import Path

import gdown

CHECKPOINT_PATH = Path(__file__).resolve().parent / "saved/avss_final/model_best.pth"


def main(url, output):
    if output.is_file():
        print(f"Checkpoint: {output}")
        return
    if not url:
        raise ValueError("Set CHECKPOINT_URL in demo.ipynb or pass --url.")

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    result = gdown.download(url=url, output=str(partial))
    if result is None or not partial.is_file() or partial.stat().st_size == 0:
        raise RuntimeError("Checkpoint download failed.")
    partial.replace(output)
    print(f"Checkpoint: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default="", help="Public direct or Google Drive file URL"
    )
    parser.add_argument("--output", type=Path, default=CHECKPOINT_PATH)
    args = parser.parse_args()
    main(args.url, args.output)
