import torch


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    batch = dict()

    for field in (
        "mix",
        "s1",
        "s2",
        "mix_raw",
        "s1_raw",
        "s2_raw",
        "mouth_s1",
        "mouth_s2",
        "mix_stft",
        "mix_stft_raw",
        "mix_stft_aug",
    ):
        if any(item.get(field) is None for item in dataset_items):
            continue

        time_dim = 0 if field in ("mouth_s1", "mouth_s2") else -1

        lens = [item[field].shape[time_dim] for item in dataset_items]
        max_len = max(lens)
        items = list()

        for item, length in zip(dataset_items, lens):
            data = item[field]
            padding_shape = list(data.shape)
            padding_shape[time_dim] = max_len - length
            padding = torch.zeros(padding_shape).to(data)
            items.append(torch.concat([data, padding], dim=time_dim))

        batch[field] = torch.stack(items)
        if field in (
            "mix",
            "s1",
            "s2",
            "mix_raw",
            "s1_raw",
            "s2_raw",
            "mix_stft",
            "mix_stft_raw",
            "mix_stft_aug",
        ):
            batch[field] = batch[field].squeeze(1)
        batch[f"{field}_length"] = torch.tensor(lens)
        field_path = f"{field}_path"
        if field_path in dataset_items[0]:
            batch[field_path] = [item[field_path] for item in dataset_items]

    return batch
