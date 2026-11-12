
import random
from abc import ABC, abstractmethod
from fractions import Fraction

import torch
import torchaudio
from torch import Tensor, nn
import librosa


class BaseSpeedPerturbation(nn.Module, ABC):
    """Base class for synchronized audio-video speed augmentation"""

    def __init__(self, sample_rate=16000, video_fps=25, min_rate=0.9, max_rate=1.1, p=0.2):
        super().__init__()
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if video_fps <= 0:
            raise ValueError("video_fps must be positive")
        if not 0 < min_rate <= max_rate:
            raise ValueError("Invalid speed range")
        if not 0 <= p <= 1:
            raise ValueError("p must be in [0, 1]")

        self.sample_rate = sample_rate
        self.video_fps = video_fps
        self.min_rate = min_rate
        self.max_rate = max_rate
        self.p = p

    @abstractmethod
    def _selected_sources(self) -> tuple[str, ...]:
        pass

    def _resample(self, audio: Tensor, rate: float):
        if rate == 1.0:
            return audio, rate

        waveform = audio.detach().cpu().numpy()

        stretched = librosa.effects.time_stretch(
            waveform,
            rate=rate,
        )

        result = torch.from_numpy(stretched.copy()).to(audio)

        return result, rate

    @staticmethod
    def _resample_video(video: Tensor, rate: float):
        """Change video duration"""
        if rate == 1.0:
            return video

        n_frames = video.shape[0]
        if n_frames == 0:
            raise ValueError("Video must contain at least one frame")

        new_length = max(1, round(n_frames / rate))
        positions = torch.arange(new_length, device=video.device) * rate

        indices = positions.round().long().clamp(max=n_frames - 1)

        return video.index_select(0, indices)

    def forward(self, sample: dict):
        if random.random() >= self.p:
            return sample

        sources = ("s1", "s2")
        if any(sample.get(name) is None for name in sources):
            raise ValueError("Both s1 and s2 are required")

        rate = random.uniform(self.min_rate, self.max_rate)
        selected = set(self._selected_sources())

        audio = {}
        videos = {}

        for name in sources:
            source_rate = rate if name in selected else 1.0
            audio[name], _ = self._resample(sample[name], source_rate)

            key = f"mouth_{name}"
            video = sample.get(key)
            if video is not None:
                videos[key] = self._resample_video(video, source_rate)

        min_length = min(wave.shape[-1] for wave in audio.values())

        if videos:
            min_frames = min(video.shape[0] for video in videos.values())
            covered_samples = round(
                min_frames * self.sample_rate / self.video_fps
            )
            min_length = min(min_length, covered_samples)

        if min_length == 0:
            raise ValueError("Audio and video have no common duration")

        result = dict(sample)
        for name, wave in audio.items():
            result[name] = wave[..., :min_length]
        result["mix"] = result["s1"] + result["s2"]

        for name in ("mix", "s1", "s2"):
            key = f"{name}_length"
            if key in result:
                result[key] = min_length

        target_frames = max(
            1, round(min_length * self.video_fps / self.sample_rate)
        )
        for key, video in videos.items():
            result[key] = video[:target_frames]
            length_key = f"{key}_length"
            if length_key in result:
                result[length_key] = result[key].shape[0]

        return result


class JointSpeedPerturbation(BaseSpeedPerturbation):
    """Apply the same speed factor to both sources"""

    def _selected_sources(self):
        return ("s1", "s2")


class SingleSourceSpeedPerturbation(BaseSpeedPerturbation):
    """Change the speed of one randomly selected source"""

    def _selected_sources(self):
        return (random.choice(("s1", "s2")),)
