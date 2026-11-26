import argparse
import csv
import json
import math
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--gt_dir",
        required=True,
        type=Path,
        help="Directory containing mix/, s1/ and s2/",
    )
    p.add_argument(
        "--pred_dir",
        required=True,
        type=Path,
        help="Directory containing predicted s1/ and s2/",
    )
    p.add_argument("--mix_dir", type=Path, help="Optional separate mixture directory")
    a = p.parse_args()
    a.mix_dir = a.mix_dir or a.gt_dir / "mix"
    a.s1_dir, a.s2_dir = a.gt_dir / "s1", a.gt_dir / "s2"
    a.pred_s1_dir, a.pred_s2_dir = a.pred_dir / "s1", a.pred_dir / "s2"
    a.out_dir = a.pred_dir
    import torch
    import torchaudio
    from tqdm.auto import tqdm

    from src.metrics.source_separation import (
        PESQMetric,
        SDRiMetric,
        SISNRiMetric,
        STOIMetric,
    )

    extensions = {".wav", ".flac", ".mp3"}

    def filenames(folder):
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        return {
            p.name for p in folder.iterdir() if p.is_file() and p.suffix in extensions
        }

    names = filenames(a.mix_dir)
    if not names:
        raise ValueError("The mixture directory is empty.")
    for folder in (a.s1_dir, a.s2_dir, a.pred_s1_dir, a.pred_s2_dir):
        found = filenames(folder)
        if found != names:
            raise ValueError(
                f"Filename mismatch in {folder}: missing={sorted(names - found)[:5]}, extra={sorted(found - names)[:5]}"
            )

    def load(path, prediction=False):
        waveform, sr = torchaudio.load(str(path))
        if prediction and (sr != 16000 or waveform.shape[0] != 1):
            raise ValueError(f"Predictions must be mono at 16 kHz: {path}")
        waveform = waveform[:1]  # Same channel policy as BaseDataset.load_audio.
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
        waveform = waveform.squeeze(0).float()
        if waveform.numel() == 0 or not torch.isfinite(waveform).all():
            raise ValueError(f"Invalid audio samples: {path}")
        return waveform

    metrics = {
        "SI_SNRi": SISNRiMetric(),
        "SDRi": SDRiMetric(),
        "PESQ": PESQMetric(sample_rate=16000),
        "STOI": STOIMetric(sample_rate=16000),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with (a.out_dir / "per_utterance.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", *metrics])
        writer.writeheader()
        for name in tqdm(sorted(names), desc="Offline metrics"):
            mixture = load(a.mix_dir / name)
            signals = [
                load(a.s1_dir / name),
                load(a.s2_dir / name),
                load(a.pred_s1_dir / name, True),
                load(a.pred_s2_dir / name, True),
            ]
            if any(w.shape != mixture.shape for w in signals):
                raise ValueError(
                    f"Audio lengths disagree for {name}"
                    "; no automatic truncation is applied."
                )
            target, prediction = torch.stack(signals[:2]), torch.stack(signals[2:])
            row = {"filename": name}
            for label, metric in metrics.items():
                try:
                    value = float(metric.compute_sample(mixture, target, prediction))
                    if not math.isfinite(value):
                        raise ValueError("Metric returned a non-finite value.")
                except Exception as e:
                    raise RuntimeError(
                        f"{label} failed for {name}"
                        "; this run is not a complete evaluation."
                    ) from e
                row[label] = value
            writer.writerow(row)
            rows.append(row)
    summary = {
        "num_mixtures": len(rows),
        "num_sources": 2 * len(rows),
        "sample_rate": 16000,
        "source_order": "fixed, no permutation search",
        "aggregation": "mean over two sources, then mean over all mixtures",
        "metrics": {
            name: sum(row[name] for row in rows) / len(rows) for name in metrics
        },
    }
    (a.out_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
