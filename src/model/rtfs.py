import torch
import torch.nn as nn

from src.model.audio import AudioDecoder, AudioEncoder
from src.model.balanced_fusion import BalancedCAFFusion
from src.model.fusion import CAFFusion
from src.model.rtfs_block import RTFSBlock
from src.model.s3 import S3
from src.model.video_encoder import VideoEncoder
from src.model.av_projection import AudioVisualProjection


class RTFSNet(nn.Module):
    source_order_is_fixed = True

    def __init__(
        self,
        lip_checkpoint,
        num_channels=256,
        hidden_channels=64,
        num_repeats=4,
        num_levels=2,
        rnn_hidden_size=32,
        rnn_num_layers=4,
        rnn_kernel_size=8,
        num_heads=4,
        qk_dim=512,
        n_fft=400,
        win_length=None,
        hop_length=None,
        use_balanced_caf=False,
        contrastive_embedding_dim=None,
        use_magnitude=False,
    ):
        super().__init__()

        self.num_repeats = num_repeats
        n_freqs = n_fft // 2 + 1

        self.audio_encoder = AudioEncoder(
            num_channels=num_channels,
            use_magnitude=use_magnitude,
        )
        self.audio_decoder = AudioDecoder(
            num_channels=num_channels,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
        )
        self.video_encoder = VideoEncoder(checkpoint_path=lip_checkpoint)
        video_channels = self.video_encoder.out_channels

        self.rtfs_block = RTFSBlock(
            in_channels=num_channels,
            num_channels=hidden_channels,
            n_freqs=n_freqs,
            num_levels=num_levels,
            rnn_hidden_size=rnn_hidden_size,
            rnn_num_layers=rnn_num_layers,
            rnn_kernel_size=rnn_kernel_size,
            num_heads=num_heads,
            qk_dim=qk_dim,
        )
        fusion_cls = BalancedCAFFusion if use_balanced_caf else CAFFusion
        self.fusion = fusion_cls(
            audio_channels=num_channels, video_channels=video_channels, heads=num_heads
        )
        self.s3 = S3(num_channels=num_channels)

        self.av_projection = (
            AudioVisualProjection(video_channels, contrastive_embedding_dim)
            if contrastive_embedding_dim is not None
            else None
        )

    def separate_source(self, a0, proc_audio, mouth, stft_length, output_length, return_video=False):
        video = self.video_encoder(mouth)
        ar = self.fusion(proc_audio, video)
        for _ in range(self.num_repeats - 1):
            ar = self.rtfs_block(ar + a0, stft_length)
        output = self.s3(a0, ar)
        waveform = self.audio_decoder(output, output_length)
        if return_video:
            return waveform, video
        return waveform

    def forward(
        self,
        mix,
        mix_stft,
        mix_stft_length,
        mouth_s1,
        mouth_s2,
        mix_stft_aug=None,
        return_av_embeddings=False,
        **batch,
    ):
        """
        Args:
            mix: mix audio, shape (B, L)
            mix_stft: STFT of mix audio, shape (B, F, T)
            mix_stft_length: length of mix_stft, shape (B)
            mouth_s1: mouth recording of the first speaker, shape (B, T', H, W)
            mouth_s2: mouth recording of the second speaker, shape (B, T', H, W)
            mix_stft_aug: optional augmented STFT, shape (B, F, T)
        Returns:
            preds: separated waveforms, shape (B, 2, T)
        """

        a0 = self.audio_encoder(mix_stft)
        proc_audio = self.rtfs_block(
            a0 if mix_stft_aug is None else self.audio_encoder(mix_stft_aug),
            mix_stft_length,
        )

        if return_av_embeddings and self.av_projection is None:
            raise ValueError("Set model.contrastive_embedding_dim to use AV embeddings.")

        preds = []
        audio_embeddings = []
        video_embeddings = []

        for source, mouth in enumerate((mouth_s1, mouth_s2), start=1):
            separated = self.separate_source(
                a0=a0,
                proc_audio=proc_audio,
                mouth=mouth,
                stft_length=mix_stft_length,
                output_length=mix.shape[-1],
                return_video=return_av_embeddings,
            )
            if return_av_embeddings:
                waveform, video = separated
                audio_embedding, video_embedding = self.av_projection(
                    waveform,
                    video,
                    batch["mix_length"],
                    batch[f"mouth_s{source}_length"],
                )
                audio_embeddings.append(audio_embedding)
                video_embeddings.append(video_embedding)
                preds.append(waveform)
            else:
                preds.append(separated)

        outputs = {"preds": torch.stack(preds, dim=1)}
        if return_av_embeddings:
            outputs["av_embeddings"] = (
                torch.stack(audio_embeddings, dim=1),
                torch.stack(video_embeddings, dim=1),
            )
        return outputs

    def __str__(self):
        """
        Model prints with the number of parameters.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
