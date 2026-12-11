"""A trained model on disk: one training run directory at one checkpoint epoch."""
import argparse
import json
import os

import torch
from transformers import GPTNeoXForCausalLM


class Run:
    """One trained model: a training run directory at one checkpoint epoch."""

    def __init__(self, run_dir, epoch=None):
        self.dir = os.path.abspath(run_dir)
        with open(os.path.join(self.dir, "args.json")) as f:
            self.args = json.load(f)
        self.epoch = epoch or self.args["epochs"]
        self.ckpt = os.path.join(self.dir, f"ckpt_epoch{self.epoch:04d}")
        assert os.path.isdir(self.ckpt), f"no checkpoint {self.ckpt}"
        self.name = "_".join(self.dir.split(os.sep)[-2:]) + f"_ep{self.epoch}"
        # Changes whenever the run is retrained, so stale caches are detected.
        self.stamp = os.path.getmtime(os.path.join(self.ckpt, "model.safetensors"))

    def load(self, device):
        # Eager, like training: from_pretrained defaults to SDPA, whose rounding differs enough
        # that a retrained model no longer matches the checkpoint exactly.
        # fp32 explicitly: transformers 5.x otherwise loads in the dtype the checkpoint's config names.
        return GPTNeoXForCausalLM.from_pretrained(self.ckpt, attn_implementation="eager",
                                                  dtype=torch.float32).to(device).eval()

    def train_args(self, exclude_doc_id=None):
        """Training args of this run, minus one document (an int) or a group of documents (a list of ints)."""
        args = argparse.Namespace(**{k: v for k, v in self.args.items() if k != "n_params"})
        if exclude_doc_id is None:
            args.exclude_doc_ids = ""
        elif isinstance(exclude_doc_id, int):
            args.exclude_doc_ids = str(exclude_doc_id)
        else:
            args.exclude_doc_ids = ",".join(str(d) for d in exclude_doc_id)
        return args
