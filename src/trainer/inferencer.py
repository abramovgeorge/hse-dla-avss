from pathlib import Path

import soundfile as sf
import torch
from tqdm.auto import tqdm

from src.metrics.source_separation import BaseSeparationMetric
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        device,
        dataloaders,
        save_path,
        metrics=None,
        batch_transforms=None,
        skip_model_load=False,
    ):
        """
        Initialize the Inferencer.

        Args:
            model (nn.Module): PyTorch model.
            config (DictConfig): run config containing inferencer config.
            device (str): device for tensors and model.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data.
            save_path (str): path to save model predictions and other
                information.
            metrics (dict): dict with the definition of metrics for
                inference (metrics[inference]). Each metric is an instance
                of src.metrics.BaseMetric.
            batch_transforms (dict[nn.Module] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
            skip_model_load (bool): if False, require the user to set
                pre-trained checkpoint path. Set this argument to True if
                the model desirable weights are defined outside of the
                Inferencer Class.
        """
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.config = config
        self.cfg_trainer = self.config.inferencer
        self.sample_rate = int(self.cfg_trainer.get("sample_rate", 16000))

        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms or {}

        # define dataloaders
        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        # path definition

        self.save_path = save_path

        # define metrics
        self.metrics = metrics or {}
        metric_funcs = self.metrics.get("inference", [])
        self.evaluation_metrics = (
            MetricTracker(
                *[met.name for met in metric_funcs],
                writer=None,
            )
            if metric_funcs
            else None
        )

        if not skip_model_load:
            checkpoint = self.cfg_trainer.get("from_pretrained")

            if checkpoint is None:
                raise ValueError(
                    "No checkpoint provided. " "Set inferencer.from_pretrained."
                )

            self._from_pretrained(checkpoint)

    def run_inference(self):
        """
        Run inference on each partition.

        Returns:
            part_logs (dict): part_logs[part_name] contains logs
                for the part_name partition.
        """
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    def move_batch_to_device(self, batch):
        """Move available tensors to the inference device"""
        for field in self.cfg_trainer.device_tensors:
            if field in batch:
                batch[field] = batch[field].to(self.device)

        return batch

    def process_batch(self, batch_idx, batch, metrics, part):
        """
        Run inference, calculate metrics and save predictions
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        outputs = self.model(**batch)
        batch.update(outputs)

        if self.cfg_trainer.get("normalize_output", False):
            preds = batch["preds"].clone()
            for i, length in enumerate(batch["mix_length"].tolist()):
                waveform = preds[i, :, : int(length)]
                peak = waveform.abs().amax(dim=-1, keepdim=True)
                waveform.mul_(0.9 / peak.clamp_min(1e-8))
            batch["preds"] = preds

        batch_size = batch["preds"].shape[0]
        metric_funcs = self.metrics.get("inference", []) if metrics is not None else []

        prepared_batch = None

        for met in metric_funcs:
            if isinstance(met, BaseSeparationMetric):
                if prepared_batch is None:
                    required_fields = ("preds", "mix", "s1", "s2", "mix_length")
                    missing = [key for key in required_fields if key not in batch]

                    if missing:
                        raise ValueError(
                            "Separation metrics require reference signals. "
                            f"Missing fields: {missing}"
                        )

                    prepared_batch = self._prepare_separation_batch(batch)

                value = met(prepared_batch=prepared_batch)
            else:
                value = met(**batch)

            metrics.update(met.name, value, n=batch_size)

        # Use the configured source ordering when references are available.
        if prepared_batch is None and self.save_path is not None:
            reference_fields = ("mix", "s1", "s2", "mix_length")

            if all(field in batch for field in reference_fields):
                prepared_batch = self._prepare_separation_batch(batch)

        self._save_predictions(
            batch=batch,
            part=part,
            prepared_batch=prepared_batch,
        )

        return batch

    def _inference_part(self, part, dataloader):
        """
        Run inference on a given dataset partition
        """
        self.is_train = False
        self.model.eval()
        self._sample_index = 0

        if self.evaluation_metrics is not None:
            self.evaluation_metrics.reset()

        with torch.inference_mode():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                )

        if self.evaluation_metrics is None:
            return {}

        return self.evaluation_metrics.result()

    def _save_predictions(self, batch, part, prepared_batch=None):
        """
        Save predicted sources under s1/s2 with the original mixture filenames.
        """
        if self.save_path is None:
            return
        if "mix_length" not in batch:
            raise ValueError("mix_length is required to save predictions.")

        preds = batch["preds"]
        lengths = batch["mix_length"].tolist()
        paths = batch.get("mix_path")

        for i, length in enumerate(lengths):
            if prepared_batch is not None:
                prediction = prepared_batch[i][2]
            else:
                prediction = preds[i, :, : int(length)]

            prediction = prediction.detach().cpu().float()

            if paths is not None and paths[i] is not None:
                filename = Path(paths[i]).name
                if Path(filename).suffix not in {".wav", ".flac", ".mp3"}:
                    filename = Path(filename).with_suffix(".wav").name
            else:
                filename = "sample_{:06d}.wav".format(self._sample_index)

            self._sample_index += 1

            for source_idx in range(2):
                output_dir = self.save_path / part / f"s{source_idx + 1}"
                output_dir.mkdir(exist_ok=True, parents=True)

                output_path = output_dir / filename
                subtype = {".wav": "FLOAT", ".flac": "PCM_24"}.get(output_path.suffix)
                sf.write(
                    output_path,
                    prediction[source_idx].numpy(),
                    self.sample_rate,
                    subtype=subtype,
                )
