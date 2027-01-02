"""A Hugging Face `Trainer` that expmgr runs, stops and resumes: a tiny BERT, not pretrained, learns whether the first
token of a sequence comes back later. Nothing is downloaded."""

import argparse
import os
import time

import expmgr
import torch
import yaml
from expmgr.huggingface import ExpmgrCallback
from torch.utils.data import Dataset
from transformers import BertConfig, BertForSequenceClassification, Trainer, TrainingArguments

VOCABULARY, LENGTH = 32, 12


class Tokens(Dataset):
    def __init__(self, n: int, seed: int, sleep: float = 0.0):
        self.tokens = torch.randint(0, VOCABULARY, (n, LENGTH), generator=torch.Generator().manual_seed(seed))
        self.labels = (self.tokens[:, 1:] == self.tokens[:, :1]).any(dim=1).long()
        self.sleep = sleep

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, i: int) -> dict:
        time.sleep(self.sleep)
        return {"input_ids": self.tokens[i], "labels": self.labels[i]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    with open(parser.parse_args().config, encoding="utf-8") as fp:
        config = yaml.safe_load(fp)
    # The checkpoints go where the adapter looks for them
    args = TrainingArguments(output_dir=os.environ["EXPMGR_RUN_DIR"], **config["trainer"])
    model = BertForSequenceClassification(BertConfig(vocab_size=VOCABULARY, **config["model"]))
    with expmgr.run() as run:
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=Tokens(4096, seed=0, sleep=config["sleep"] / args.per_device_train_batch_size),
            eval_dataset=Tokens(256, seed=1),
            callbacks=[ExpmgrCallback(run)],
        )
        trainer.train(resume_from_checkpoint=run.resume)


if __name__ == "__main__":
    main()
