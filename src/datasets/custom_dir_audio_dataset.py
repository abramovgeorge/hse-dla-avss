from pathlib import Path

import torchaudio

from src.datasets.base_dataset import BaseDataset


class CustomDirAudioDataset(BaseDataset):
    def __init__(self, dataset_root, split, *args, **kwargs):
        dataset_root = Path(dataset_root)
        if split == "auto":
            split = "" if (dataset_root / "audio" / "mix").is_dir() else "test"
        audio_dir = dataset_root / "audio" / split
        mix_dir = audio_dir / "mix"
        mouths_dir = dataset_root / "mouths"

        data = []
        for mix_path in sorted(mix_dir.iterdir()):
            entry = {}
            if mix_path.suffix in [".mp3", ".wav", ".flac", ".m4a"]:
                entry["mix_path"] = str(mix_path)
                s1_id, s2_id = mix_path.stem.split("_")

                entry["s1_path"] = audio_dir / "s1" / mix_path.name
                entry["s2_path"] = audio_dir / "s2" / mix_path.name
                entry["mouth_s1_path"] = mouths_dir / f"{s1_id}.npz"
                entry["mouth_s2_path"] = mouths_dir / f"{s2_id}.npz"

                for path_key in [
                    "s1_path",
                    "s2_path",
                    "mouth_s1_path",
                    "mouth_s2_path",
                ]:
                    entry[path_key] = (
                        str(entry[path_key]) if entry[path_key].exists() else None
                    )

                t_info = torchaudio.info(str(mix_path))
                entry["audio_len"] = t_info.num_frames / t_info.sample_rate

            if len(entry) > 0:
                data.append(entry)
        super().__init__(data, *args, **kwargs)
