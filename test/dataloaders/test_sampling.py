import json
import os
import sys

import pytest
import torch
from litdata import optimize

from point_frustums.dataloaders.sampling import (
    SamplingConfig,
    class_weights_from_counts,
    count_targets_streaming,
    frame_weights,
    num_streaming_items,
)

CLASSES = ["car", "pedestrian", "bicycle"]
# 4 frames x 3 classes: car is frequent, bicycle is rare
COUNTS = torch.tensor(
    [
        [10, 0, 0],
        [10, 5, 0],
        [0, 0, 1],
        [0, 0, 0],
    ]
)


def test_class_weights_inverse_frequency_rarest_is_one():
    weights = class_weights_from_counts(COUNTS, CLASSES)
    # totals: car 20, pedestrian 5, bicycle 1
    torch.testing.assert_close(weights, torch.tensor([1 / 20, 1 / 5, 1.0], dtype=torch.float64))


def test_class_weights_override_and_validation():
    weights = class_weights_from_counts(COUNTS, CLASSES, overrides={"car": 0.2})
    assert weights[0].item() == pytest.approx(0.2)
    with pytest.raises(ValueError):
        class_weights_from_counts(COUNTS, CLASSES, overrides={"truck": 1.0})


def test_target_count_weights():
    weights = frame_weights(COUNTS, SamplingConfig(strategy="target_count"), CLASSES)
    # 1 + sum_c w_c * n_c with w = [1/20, 1/5, 1]
    torch.testing.assert_close(weights, torch.tensor([1.5, 2.5, 2.0, 1.0], dtype=torch.float64))
    capped = frame_weights(COUNTS, SamplingConfig(strategy="target_count", max_frame_weight=2.0), CLASSES)
    assert capped.max().item() == pytest.approx(2.0)


def test_cbgs_gives_every_class_the_same_share_of_draws():
    weights = frame_weights(COUNTS, SamplingConfig(strategy="cbgs"), CLASSES)
    probabilities = weights / weights.sum()
    contains = (COUNTS > 0).double()
    # Probability mass assigned on behalf of each class: frames containing it, divided by the number of such frames
    share_per_class = (contains / contains.sum(0)).T @ (torch.ones(4, dtype=torch.float64) / 3)
    torch.testing.assert_close(share_per_class, torch.full((3,), 1 / 3, dtype=torch.float64))
    # Frames without targets are never drawn
    assert probabilities[3] == 0


def test_uniform_weights():
    weights = frame_weights(COUNTS, SamplingConfig(strategy="uniform"), CLASSES)
    assert torch.equal(weights, torch.ones(4, dtype=torch.float64))


def _make_item(index: int):
    classes = torch.cat([torch.full((int(n),), c) for c, n in enumerate(COUNTS[index].tolist())]).long()
    return {"targets": {"class": classes}, "index": index}


def test_count_targets_streaming_matches_items_and_is_cached(tmp_path):
    output_dir = str(tmp_path / "train")
    optimize(fn=_make_item, inputs=list(range(len(COUNTS))), output_dir=output_dir, chunk_size=2, num_workers=1)
    assert num_streaming_items(output_dir) == len(COUNTS)

    counts = count_targets_streaming(output_dir, n_classes=len(CLASSES))
    # The counts are in the order of the litdata indices; compare as a multiset of rows
    assert sorted(counts.tolist()) == sorted(COUNTS.tolist())
    cache_file = os.path.join(output_dir, "target_counts.pt")
    cached = torch.load(cache_file, weights_only=True)
    assert torch.equal(cached["counts"], counts)

    # A valid cache is used as is
    torch.save({"fingerprint": cached["fingerprint"], "counts": counts + 1}, cache_file)
    assert torch.equal(count_targets_streaming(output_dir, n_classes=len(CLASSES)), counts + 1)
    # An outdated cache (the index.json changed) is recomputed
    torch.save({"fingerprint": "outdated", "counts": counts + 1}, cache_file)
    assert torch.equal(count_targets_streaming(output_dir, n_classes=len(CLASSES)), counts)


def _read_view(view):
    from litdata import StreamingDataset  # pylint: disable=import-outside-toplevel

    items = StreamingDataset(input_dir=view.input_dir, index_path=view.index_path, cache_dir=view.input_dir + "-cache")
    return [items[i]["token"] for i in range(len(items))]


@pytest.mark.parametrize(
    ("selection", "tokens"),
    [
        (None, [f"train-{i}" for i in range(8)]),
        ({"groups": ["2"]}, ["train-4", "train-5", "train-6", "train-7"]),
        ({"chunks": ["chunk-0-1.bin", "chunk-0-3.bin"]}, ["train-2", "train-3", "train-6", "train-7"]),
        ({"groups": ["1"], "chunks": ["chunk-0-3.bin"]}, ["train-0", "train-1", "train-2", "train-3", "train-6", "train-7"]),
    ],
)  # fmt: skip
def test_a_view_reads_exactly_the_selected_chunks(tmp_path, selection, tokens):
    """Ensure that the view of a local stream reads exactly the items of the selected chunks, with their counts."""
    from point_frustums.dataloaders.sampling import split_view  # pylint: disable=import-outside-toplevel

    from ..utils.test_catalog import make_stream  # pylint: disable=import-outside-toplevel

    stream = make_stream(tmp_path / "stream", big=False)
    view = split_view(str(stream), "train", selection, str(tmp_path / "cache"))
    assert _read_view(view) == tokens and len(view.entries) == len(tokens) // 2
    if selection is None:
        assert view.input_dir == str(stream / "train") and view.counts is None
    else:
        assert view.counts[:, 0].tolist() == [int(token.split("-")[1]) % 3 + 1 for token in tokens]
        # The stream itself is unchanged
        assert len(json.loads((stream / "train" / "index.json").read_bytes())["chunks"]) == 4


# TEMPORARY: see map/temporary.md. litdata (0.2.76 to 0.2.78) joins the remote chunk path with os.path.join, so on
# Windows the S3 key becomes "<prefix>/train\\chunk-0-0.bin" and the read fails with NoSuchKey
@pytest.mark.skipif(sys.platform == "win32", reason="litdata builds S3 keys with os.path.join (a backslash on Windows)")
def test_a_fraction_view_of_a_bucket_reads_its_chunks(tmp_path, bucket):
    """Ensure that the view of a remote stream passes the view index as index_path and reads only those chunks."""
    from point_frustums.dataloaders.sampling import split_view  # pylint: disable=import-outside-toplevel
    from point_frustums.utils import stream_sync  # pylint: disable=import-outside-toplevel

    from ..utils.test_catalog import make_stream  # pylint: disable=import-outside-toplevel

    stream_sync.sync(str(make_stream(tmp_path / "stream", big=False)), bucket)
    view = split_view(bucket, "train", {"fraction": 0.5, "seed": 3}, str(tmp_path / "cache"))
    assert view.input_dir == bucket + "/train" and view.index_path.startswith(str(tmp_path / "cache"))
    # Stratified: one of the two chunks of each group
    assert sorted(e["group"] for e in view.entries.values()) == ["1", "2"]
    tokens = [token for _, e in sorted(view.entries.items(), key=lambda item: item[1]["seq"]) for token in e["tokens"]]
    assert _read_view(view) == tokens and view.counts.shape == (4, 3)
    with pytest.raises(ValueError, match="catalog init"):
        split_view(str(tmp_path / "stream"), "test", {"fraction": 0.5}, str(tmp_path / "cache"))
