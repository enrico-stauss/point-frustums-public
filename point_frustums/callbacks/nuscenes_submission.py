import asyncio
import json
import os
from collections import ChainMap
from copy import deepcopy
from datetime import timedelta
from typing import Any, Optional

import torch.distributed as dist
from pytorch_lightning import Callback, Trainer, LightningModule
from pytorch_lightning.utilities.types import STEP_OUTPUT
from typing_extensions import override

from point_frustums.config_dataclasses.dataset import Annotations
from point_frustums.dataloaders.nuscenes import NuScenes
from point_frustums.geometry.boxes import transform_boxes
from point_frustums.geometry.quaternion import quaternion_from_rotation_matrix
from point_frustums.utils.custom_types import Boxes


def first_logger_dir(trainer: Trainer) -> Optional[str]:
    """The first logger's own directory (`<save_dir>/<name>/version_N`); `Trainer.log_dir` is that only for a
    TensorBoardLogger or CSVLogger first, for any other logger (an ExpmgrLogger) its save_dir"""
    return getattr(trainer.logger, "log_dir", None) or trainer.log_dir


async def retrieve_boxes(
    store: dist.Store, keys: list[str], timeout: timedelta = timedelta(seconds=1)
) -> dict[str, list[dict]]:
    """
    Asynchronously retrieve all specified keys from the store.

    Samples that were not recorded will time out when trying to retrieve. An empty record will be created.
    :param store:
    :param keys:
    :param timeout:
    :return:
    """
    default_timedelta = store.timeout
    store.set_timeout(timeout)

    async def get_boxes_coroutine(key):
        await asyncio.sleep(0)  # Yield control to the event loop
        try:
            raw = store.get(key)
        except (getattr(dist, "DistStoreError", RuntimeError), RuntimeError):
            val = []
        else:
            val = json.loads(raw)
        return {key: val}

    tasks = [get_boxes_coroutine(k) for k in keys]
    results = await asyncio.gather(*tasks)

    store.set_timeout(default_timedelta)
    return dict(ChainMap(*results))


def preprocess_boxes(boxes: Boxes) -> Boxes:
    """
    Clamp the WLH box sizes to be greater zero and convert orientation to quaternion.
    :param boxes:
    :return:
    """
    boxes["wlh"] = boxes["wlh"].clamp_min(1e-8)
    boxes["orientation"] = quaternion_from_rotation_matrix(boxes["orientation"])
    return boxes


def postprocess_boxes(boxes: Boxes, sample_token: str, annotations: Annotations) -> list[dict]:
    """
    Convert the integer {class, attribute} labels to the string representation and re-packs the tensor format into a
    list of boxes.
    :param boxes:
    :param sample_token:
    :param annotations:
    :return:
    """
    n_boxes = boxes["score"].numel()

    score = boxes["score"].cpu().tolist()
    labels = boxes["class"].cpu().tolist()
    attributes = boxes["attribute"].cpu().tolist()
    centers = boxes["center"].cpu().tolist()
    wlhs = boxes["wlh"].cpu().tolist()
    orientations = boxes["orientation"].cpu().tolist()
    velocities = boxes["velocity"].cpu().tolist()

    boxes_list = []
    for i in range(n_boxes):
        label = annotations.classes.from_index(labels[i]).name
        attribute = annotations.attributes.from_index(attributes[i]).name
        boxes_list.append(
            {
                "sample_token": sample_token,
                "detection_score": score[i],
                "detection_name": label,
                "attribute_name": annotations.resolve_attribute(attribute=attribute, class_alias=label),
                "translation": centers[i],
                "size": wlhs[i],
                "rotation": orientations[i],
                "velocity": velocities[i],
            }
        )

    return boxes_list


def parse_sample_detections(
    sample_detections: Boxes,
    sample_metadata: dict,
    annotations: Annotations,
) -> tuple[str, list[dict]]:
    sample_detections = preprocess_boxes(deepcopy(sample_detections))
    if annotations.coos != "EGO":
        # Transform to the EGO coordinate system first if required
        sample_detections = transform_boxes(
            sample_detections,
            rotation=sample_metadata[annotations.coos]["rotation"],
            translation=sample_metadata[annotations.coos]["translation"],
        )
    # Then transform to the global coordinate system
    sample_detections = transform_boxes(
        sample_detections, rotation=sample_metadata["rotation"], translation=sample_metadata["translation"]
    )

    # Finally, create the sample record and return
    sample_token = sample_metadata["sample_token"]
    return sample_token, postprocess_boxes(sample_detections, sample_token=sample_token, annotations=annotations)


class CreateNuScenesSubmission(Callback):
    def __init__(self, use_map=False, use_external=False):
        super().__init__()
        self.use_map = use_map
        self.use_external = use_external
        self.store = None
        self._local_detections: Optional[dict[str, list[dict]]] = None

    def on_epoch_start(self, log_dir: Optional[str] = None):
        if dist.is_initialized():
            self.store = None
            self._local_detections = {}
        elif log_dir is not None:
            self._local_detections = None
            self.store = dist.FileStore(os.path.join(log_dir, "submission"))
        else:
            self._local_detections = None
            self.store = dist.HashStore()

    @override
    def on_test_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.on_epoch_start(log_dir=first_logger_dir(trainer))

    @override
    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.on_epoch_start(log_dir=first_logger_dir(trainer))

    def on_batch_end(self, detections: list[Boxes], metadata: list[dict], annotations: Annotations):
        for sample_detections, sample_metadata in zip(detections, metadata):
            sample_token, sample_detections = parse_sample_detections(
                sample_detections, sample_metadata, annotations=annotations
            )
            if self._local_detections is not None:
                self._local_detections[sample_token] = sample_detections
            else:
                self.store.set(sample_token, json.dumps(sample_detections))

    @override
    def on_test_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self.on_batch_end(outputs["detections"], metadata=batch["metadata"], annotations=pl_module.annotations)

    @override
    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self.on_batch_end(outputs["detections"], metadata=batch["metadata"], annotations=pl_module.annotations)

    def on_epoch_end(self, trainer: Trainer, dataset: NuScenes):
        if trainer.sanity_checking or bool(trainer.fast_dev_run):  # NOQA
            self.store = None
            self._local_detections = None
            return

        try:
            try:
                sample_tokens = dataset.sample_tokens
            except AttributeError as err:
                raise AttributeError("Cannot create a NuScenes submission.") from err

            if dist.is_initialized():
                rank = dist.get_rank()
                world_size = dist.get_world_size()
                gathered: Optional[list[dict[str, list[dict]]]] = [None] * world_size if rank == 0 else None
                dist.gather_object(self._local_detections or {}, gathered, dst=0)
                if rank != 0:
                    return
                merged: dict[str, list[dict]] = {}
                for rank_detections in gathered:
                    merged.update(rank_detections)
                all_detections = {token: merged.get(token, []) for token in sample_tokens}
            else:
                # TODO: This seems to be very slow for a larger number of keys
                all_detections = asyncio.run(retrieve_boxes(store=self.store, keys=sample_tokens))

            modalities = {s.modality for s in dataset.dataset.sensors.values() if s.active}
            submission_metadata = {
                "use_camera": "camera" in modalities,
                "use_lidar": "lidar" in modalities,
                "use_radar": "radar" in modalities,
                "use_map": self.use_map,
                "use_external": self.use_external,
            }
            submission = {"meta": submission_metadata, "results": all_detections}
            save_dir = os.path.join(first_logger_dir(trainer), "submissions")
            submission_filename = f"epoch={trainer.current_epoch}-step={trainer.global_step}.json"
            os.makedirs(save_dir, exist_ok=True)
            with open(os.path.join(save_dir, submission_filename), "w", encoding="utf-8") as f:
                json.dump(submission, f, indent=2)
        finally:
            self.store = None
            self._local_detections = None

    @override
    def on_test_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.on_epoch_end(trainer, trainer.test_dataloaders.dataset)

    @override
    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.on_epoch_end(trainer, trainer.val_dataloaders.dataset)
