from src.logger.utils import plot_spectrogram
from src.metrics.source_separation import BaseSeparationMetric
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad()

        model_kwargs = {}
        if getattr(self.criterion, "requires_av_embeddings", False):
            model_kwargs["return_av_embeddings"] = True
        outputs = self.model(**batch, **model_kwargs)

        batch.update(outputs)

        all_losses = self.criterion(**batch)
        batch.update(all_losses)

        if self.is_train:
            batch["loss"].backward()  # sum of all losses is always called loss
            self._clip_grad_norm()
            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

        # update metrics for each loss (in case of multiple losses)
        batch_size = batch["mix"].shape[0]

        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item(), n=batch_size)

        # Prepare separation data only once for all separation metrics
        prepared_batch = None

        for met in metric_funcs:
            if isinstance(met, BaseSeparationMetric):
                if prepared_batch is None:
                    prepared_batch = self._prepare_separation_batch(batch)

                value = met(prepared_batch=prepared_batch)
            else:
                value = met(**batch)

            metrics.update(met.name, value, n=batch_size)

        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        # method to log data from you batch
        # such as audio, text or images, for example

        # logging scheme might be different for different partitions
        if mode == "train":  # the method is called only every self.log_step steps
            self.log_spectrogram(**batch)
            self.log_audio(**batch)
        else:
            # Log Stuff
            self.log_spectrogram(**batch)
            self.log_audio(**batch)
            self.log_predictions(**batch)

    def log_spectrogram(
        self,
        mix_stft,
        mix_stft_length,
        mix_stft_raw,
        mix_stft_raw_length,
        mix_stft_aug=None,
        **batch,
    ):
        if mix_stft_aug is not None:
            mix_stft = mix_stft_aug

        spectrogram_for_plot = (
            mix_stft[0, :, : int(mix_stft_length[0])].detach().cpu().abs()
        )
        image = plot_spectrogram(spectrogram_for_plot)
        self.writer.add_image("mix_spectrogram", image)
        spectrogram_raw_for_plot = (
            mix_stft_raw[0, :, : int(mix_stft_raw_length[0])].detach().cpu().abs()
        )
        image_raw = plot_spectrogram(spectrogram_raw_for_plot)
        self.writer.add_image("mix_spectrogram_raw", image_raw)

    def log_predictions(self, preds, mix_length, examples_to_log=1, **batch):
        for i in range(min(examples_to_log, preds.shape[0])):
            for source in range(2):
                self.writer.add_audio(
                    f"prediction_{i}_source_{source + 1}",
                    preds[i, source, : int(mix_length[i])],
                    sample_rate=16000,
                )

    def log_audio(self, **batch):
        for field in (
            "mix",
            "s1",
            "s2",
            "mix_raw",
            "s1_raw",
            "s2_raw",
        ):
            if field not in batch:
                continue

            self.writer.add_audio(
                field,
                batch[field][0, : int(batch[f"{field}_length"][0])],
                sample_rate=16000,
            )
