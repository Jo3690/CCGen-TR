import os
import sys
import math
import random
import argparse

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

import rdkit
from rdkit import Chem

import multigraph
from multigraph import *


lg = rdkit.RDLogger.logger()
lg.setLevel(rdkit.RDLogger.CRITICAL)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_vocab(path):
    pairs = []
    with open(path, "r") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip("\r\n ")
            if not line:
                continue
            fields = line.split()
            if len(fields) < 2:
                raise ValueError("Invalid vocab line {} in {}: {!r}".format(line_no, path, line))
            pairs.append((fields[0], fields[1]))
    if len(pairs) == 0:
        raise ValueError("No vocabulary entries found in {}".format(path))
    if len(set(pairs)) != len(pairs):
        seen = set()
        duplicated = []
        for pair in pairs:
            if pair in seen:
                duplicated.append(pair)
            else:
                seen.add(pair)
        raise ValueError("Duplicated vocab pairs detected. Examples: {}".format(duplicated[:10]))
    return pairs

def load_train_smiles(path):
    smiles = []
    with open(path, "r") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            raw = line.split("\t")[0].strip()
            mol = Chem.MolFromSmiles(raw)
            if mol is None:
                raise ValueError("Invalid SMILES on line {} of {}: {!r}".format(line_no, path, raw))
            smiles.append(Chem.MolToSmiles(mol))
    if len(smiles) == 0:
        raise ValueError("No valid training molecules found in {}".format(path))
    return smiles

def get_checkpoint_state_dict(checkpoint):
    """
    Support:
        torch.save(model.state_dict(), path)
        {"model": state_dict}
        {"state_dict": state_dict}
        {"model_state_dict": state_dict}

    Also removes a DataParallel 'module.' prefix.
    """
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be dict-like, got {}".format(type(checkpoint).__name__))
    if "model" in checkpoint and isinstance(checkpoint["model"], dict):
        state = checkpoint["model"]
    elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        state = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
    cleaned = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value
    if len(cleaned) == 0:
        raise RuntimeError("No tensor parameters were found in checkpoint.")
    return cleaned

def load_checkpoint(model, checkpoint_path, allow_partial_load=False,):
    print("\nLoading pretrained checkpoint:", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = get_checkpoint_state_dict(checkpoint)
    if not allow_partial_load:
        model.load_state_dict(state, strict=True)
        print("[checkpoint] Exact state_dict loaded successfully.")
        return checkpoint

    current = model.state_dict()
    compatible = {}
    skipped_shape = []
    skipped_missing = []
    for key, value in state.items():
        if key not in current:
            skipped_missing.append(key)
            continue
        if tuple(value.shape) != tuple(current[key].shape):
            skipped_shape.append((key, tuple(value.shape), tuple(current[key].shape)))
            continue
        compatible[key] = value
    result = model.load_state_dict(compatible, strict=False)
    print("[checkpoint] Partial load enabled.")
    print("[checkpoint] Loaded compatible tensors:", len(compatible))
    if skipped_shape:
        print("[checkpoint] Shape-mismatched tensors skipped:")
        for item in skipped_shape:
            print("  {}: checkpoint {} -> current {}".format(item[0], item[1], item[2]))
    if skipped_missing:
        print("[checkpoint] Keys absent from current model:", len(skipped_missing), )

    if result.missing_keys:
        print("[checkpoint] Current parameters not restored:", len(result.missing_keys),)

    if result.unexpected_keys:
        print("[checkpoint] Unexpected keys:", result.unexpected_keys,)

    print( "WARNING: partial loading changes the pretrained model semantics. "
        "Use it only when the architecture change is intentional.")

    return checkpoint


def param_norm(model):
    return math.sqrt(sum(p.norm().item() ** 2 for p in model.parameters()))


def grad_norm(model):
    return math.sqrt(sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None))


def save_training_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    args,
    outer_epoch,
    inner_epoch,
    total_step,
    best_score,
    metrics,):

    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "outer_epoch": outer_epoch,
        "inner_epoch": inner_epoch,
        "step": total_step,
        "best_score": best_score,
        "beta": args.beta,
        "metrics": metrics,
        "model_args": {
            "rnn_type": args.rnn_type,
            "hidden_size": args.hidden_size,
            "embed_size": args.embed_size,
            "latent_size": args.latent_size,
            "depthT": args.depthT,
            "depthG": args.depthG,
            "diterT": args.diterT,
            "diterG": args.diterG,
            "dropout": args.dropout,
        },}

    torch.save(payload, path,)

parser = argparse.ArgumentParser(description="fine-tuning")
parser.add_argument("--train", required=True,)
parser.add_argument("--vocab", required=True,)
parser.add_argument("--atom_vocab", default=common_atom_vocab,)
parser.add_argument("--save_dir", required=True,)
parser.add_argument("--generative_model", required=True, help="Pretrained checkpoint.",)
parser.add_argument("--hidden_size", type=int, default=250,)
parser.add_argument("--embed_size", type=int, default=250,)
parser.add_argument("--batch_size", type=int, default=20,)
parser.add_argument("--latent_size", type=int, default=50,)
parser.add_argument("--depthT", type=int, default=15,)
parser.add_argument("--depthG", type=int, default=15,)
parser.add_argument("--diterT", type=int, default=1,)
parser.add_argument("--diterG", type=int, default=3,)
parser.add_argument("--dropout", type=float, default=0.0,)

parser.add_argument("--lr", type=float, default=1e-4,)
parser.add_argument("--weight_decay", type=float, default=1e-4,)
parser.add_argument("--clip_norm", type=float, default=10.0,)
parser.add_argument("--beta", type=float, default=0.1,)
parser.add_argument("--inner_epoch", type=int, default=100,)
parser.add_argument("--epoch", type=int, default=1,)
parser.add_argument("--anneal_rate", type=float, default=0.9,)
parser.add_argument("--scheduler_patience", type=int, default=3,)
parser.add_argument("--scheduler_threshold", type=float, default=1e-4,)
parser.add_argument("--min_lr", type=float, default=1e-7,)
parser.add_argument("--seed", type=int, default=7,)
parser.add_argument("--num_workers", type=int, default=0,)
parser.add_argument("--shuffle_batches", action="store_true", help=(
        "Shuffle MoleculeDataset batches in DataLoader. "
        "Default preserves the original script behavior."
    ),
)

parser.add_argument("--save_iter", type=int, default=-1,)
args = parser.parse_args()



os.makedirs(args.save_dir, exist_ok=True,)
set_seed(args.seed)
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required by this M8 training script.")
device = torch.device("cuda")


vocab_pairs = read_vocab(args.vocab)
args.vocab = PairVocab(vocab_pairs)


model = MultiVAE(args).to(device)


checkpoint = load_checkpoint(model=model,
    checkpoint_path=args.generative_model,
    allow_partial_load=args.allow_partial_load,)

optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,)

scheduler = ReduceLROnPlateau(optimizer,
                                mode="max",
                                factor=args.anneal_rate,
                                patience=args.scheduler_patience,
                                threshold=args.scheduler_threshold,
                                min_lr=args.min_lr,)

train_smiles = load_train_smiles(args.train)

print("Fine-tuning molecules:",len(train_smiles),)

dataset = multigraph.MoleculeDataset(train_smiles,
                                    args.vocab,
                                    args.atom_vocab,
                                    args.batch_size,)

if len(dataset) == 0:
    raise RuntimeError("MoleculeDataset is empty.")

total_step = 0
best_score = -float("inf")
best_loss = float("inf")

beta = args.beta


for outer_epoch in range(args.epoch):

    print("\nOuter epoch {} / {}".format(outer_epoch + 1,args.epoch,))

    for inner_epoch in range(args.inner_epoch):

        model.train()

        # KL, loss, Word, Conn, Topo, Assm
        meters = np.zeros(6,dtype=float,)

        dataloader = DataLoader(dataset,
                            batch_size=1,
                            collate_fn=lambda x: x[0],
                            shuffle=args.shuffle_batches,
                            num_workers=args.num_workers,
                            drop_last=False,)

        num_batches = 0

        for batch in tqdm(dataloader, desc="outer={} inner={}".format(outer_epoch, inner_epoch,),):

            total_step += 1
            num_batches += 1

            optimizer.zero_grad(set_to_none=True)

            (loss, kl_div,  wacc,  iacc,  tacc, sacc,) = model(*batch[0], beta=beta,)

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss at step {}: {}".format(total_step,loss.item(),))

            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm,)

            optimizer.step()

            meters += np.array([
                    float(kl_div),
                    float(loss.detach().item()),
                    float(wacc) * 100.0,
                    float(iacc) * 100.0,
                    float(tacc) * 100.0,
                    float(sacc) * 100.0,
                ], dtype=float,)

            if (args.save_iter > 0 and total_step % args.save_iter == 0):
                step_path = os.path.join(args.save_dir, "step_{}_finetune.ckpt".format(total_step),)

                torch.save(model.state_dict(), step_path,)

        if num_batches == 0:
            raise RuntimeError("No batches were produced by DataLoader.")

        meters /= float(num_batches)

        mean_accuracy = float(meters[2:6].mean())

        current_loss = float(meters[1])


        scheduler.step(mean_accuracy)

        current_lr = optimizer.param_groups[0]["lr"]

        metric_record = {"KL": float(meters[0]),
                        "loss": current_loss,
                        "word_acc": float(meters[2]),
                        "connectivity_acc": float(meters[3]),
                        "topology_acc": float(meters[4]),
                        "assembly_acc": float(meters[5]),
                        "mean_acc": mean_accuracy,
                        "lr": float(current_lr),}

        improved = (mean_accuracy > best_score + 1e-8 or (abs(mean_accuracy - best_score) <= 1e-8 and current_loss < best_loss))

        if improved:

            best_score = mean_accuracy
            best_loss = current_loss


            best_raw_path = os.path.join(args.save_dir, "best_finetune.ckpt",)

            torch.save(model.state_dict(), best_raw_path,)

            best_full_path = os.path.join(args.save_dir, "best_finetune_full.pt",)

            save_training_checkpoint(path=best_full_path,
                                        model=model,
                                        optimizer=optimizer,
                                        scheduler=scheduler,
                                        args=args,
                                        outer_epoch=outer_epoch,
                                        inner_epoch=inner_epoch,
                                        total_step=total_step,
                                        best_score=best_score,
                                        metrics=metric_record,)

            print("[checkpoint] New best fine-tuned model saved.")

        print((
                "Outer:{:d} Inner:{:d} Step:{:d} "
                "Beta:{:.3f} LR:{:.6g} "
                "KL:{:.3f} Loss:{:.4f} "
                "Word:{:.2f} Conn:{:.2f} "
                "Topo:{:.2f} Assm:{:.2f} "
                "MeanAcc:{:.2f} "
                "PNorm:{:.2f} GNorm:{:.2f}"
            ).format(
                outer_epoch,
                inner_epoch,
                total_step,
                beta,
                current_lr,
                meters[0],
                meters[1],
                meters[2],
                meters[3],
                meters[4],
                meters[5],
                mean_accuracy,
                param_norm(model),
                grad_norm(model),
            )
        )

        sys.stdout.flush()

last_raw_path = os.path.join(args.save_dir, "last_finetune.ckpt",)

torch.save(model.state_dict(), last_raw_path,)

last_full_path = os.path.join(args.save_dir,"lfinetune_full.pt",)
