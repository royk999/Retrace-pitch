"""Train one toy model from scratch on the synthetic corpus.

Input format (written by the Section 5.2 data generator):
    docs.jsonl     one {"doc_id": int, "text": str, ...} per line
    queries.jsonl  one {"query_id": int, "prompt": str, "answer": str, ...} per line
The optional query fields "form" (e.g. cloze / question) and "subset" (v4: real / fictional) split recall.
Other extra fields (author, structure type, ...) are ignored here.
--val-queries (v4: <ver>/queries/val.jsonl) adds the same metrics on held-out queries, prefixed val_,
for choosing training settings without looking at the test queries. It does not change training.

Design choices that matter for attribution later:
- One training example = one document: [BOS] doc [EOS], right-padded, never
  packed together with other documents. A per-example gradient is then a
  per-document gradient, which is the unit TRAK attributes to.
- Loss is plain next-token cross-entropy over every non-pad token.
- fp32, no dropout, deterministic kernels, so gradients are reproducible.
- Fixed batches: each epoch shuffles *all* documents and cuts the order into batches
  before excluded documents are dropped. A leave-one-out run therefore sees exactly the
  same batches as the full run, minus one document in one batch, so the difference
  between the two models is the effect of that document, not of a different shuffle.
- Fixed schedule (no early stopping), with checkpoints saved along the way, so
  TRAK can average over checkpoints as well as over seeds, and runs stay comparable.
"""

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required for deterministic cuBLAS

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from common.io import load_jsonl  # noqa: E402
from common.seed import set_seed  # noqa: E402
from models.toy_neox.model import build_config, build_model, param_breakdown  # noqa: E402
from transformers import GPTNeoXForCausalLM  # noqa: E402
from models.toy_neox.text import answer_logprobs, collate, encode_docs, encode_queries, load_inputs  # noqa: E402,F401


def answer_recall(model, query_batch, device, subsets=None):
    """Recall and mean P(answer) over all queries, plus recall per query form and per subset
    (`subsets`: one label per query, e.g. real / fictional; ignored when all labels are equal)."""
    logp, hit = answer_logprobs(model, query_batch, device)
    hit = hit.float()
    metrics = {"recall": hit.mean().item(), "p_answer": logp.exp().mean().item()}
    for labels in (query_batch[3], subsets or []):
        if len(set(labels)) > 1:
            for label in sorted(set(labels)):
                sel = torch.tensor([x == label for x in labels], device=hit.device)
                metrics[f"recall_{label}"] = hit[sel].mean().item()
    forms, subs = query_batch[3], subsets or []
    if len(set(forms)) > 1 and len(set(subs)) > 1:  # crossed, e.g. recall_question_fictional (B.0 selects on it)
        for form in sorted(set(forms)):
            for sub in sorted(set(subs)):
                sel = torch.tensor([f == form and s == sub for f, s in zip(forms, subs)], device=hit.device)
                if sel.any():
                    metrics[f"recall_{form}_{sub}"] = hit[sel].mean().item()
                    metrics[f"p_answer_{form}_{sub}"] = logp[sel].exp().mean().item()
    return metrics


def fixed_batches(n_docs, batch_size, gen, excluded):
    """One epoch of batches: shuffle all docs, cut into batches, then drop excluded docs."""
    order = torch.randperm(n_docs, generator=gen).tolist()
    for start in range(0, n_docs, batch_size):
        batch = [j for j in order[start:start + batch_size] if j not in excluded]
        if batch:
            yield batch


def make_config(args, tok):
    return build_config(len(tok), tok.bos_token_id, tok.eos_token_id,
                        args.n_layers, args.hidden_size, args.n_heads, args.context_length)


def init_model(args, tok, device):
    """The starting model: random init from the seed (A), or a pretrained checkpoint (B, --init-from a local
    directory). Pretrained weights load in fp32 with eager attention, like Run.load, whatever their stored dtype."""
    if getattr(args, "init_from", ""):  # runs trained before --init-from existed have no such arg
        model = GPTNeoXForCausalLM.from_pretrained(args.init_from, dtype=torch.float32, attn_implementation="eager")
        assert args.context_length <= model.config.max_position_embeddings, "--context-length beyond the checkpoint's"
        assert len(tok) <= model.config.vocab_size, "tokenizer has ids the checkpoint has no embedding for"
        c = model.config  # the size args are recorded in args.json, so they must describe the checkpoint
        assert (args.n_layers, args.hidden_size, args.n_heads) == (c.num_hidden_layers, c.hidden_size,
                                                                   c.num_attention_heads), "size args != checkpoint"
        return model.to(device)
    return build_model(make_config(args, tok), args.seed).to(device)


def train(args, tok, docs, device, on_epoch_end=None, stop_after=None):
    """Train one model from scratch and return it. The result depends only on args and docs.

    on_epoch_end(epoch, model, train_loss) runs after every epoch; stop_after ends training
    early at that epoch (the LR schedule still assumes args.epochs, so checkpoints match).
    """
    excluded_ids = {int(x) for x in args.exclude_doc_ids.split(",") if x}
    assert excluded_ids <= {d["doc_id"] for d in docs}, "unknown doc_id in --exclude-doc-ids"
    excluded = {j for j, d in enumerate(docs) if d["doc_id"] in excluded_ids}
    examples = encode_docs(tok, docs, args.context_length)
    model = init_model(args, tok, device)

    total_steps = args.epochs * math.ceil(len(examples) / args.batch_size)
    warmup = max(1, int(args.warmup_frac * total_steps))

    def lr_lambda(step):  # linear warmup, then cosine decay to 10% of peak
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    gen = torch.Generator().manual_seed(args.seed)  # batch order depends only on the seed

    if on_epoch_end and getattr(args, "init_from", ""):  # epoch 0: the pretrained model before any step (B.0 probe)
        model.eval()
        on_epoch_end(0, model, None)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, n_batches = 0.0, 0
        for idx in fixed_batches(len(examples), args.batch_size, gen, excluded):
            batch = {k: v.to(device) for k, v in collate([examples[j] for j in idx], tok.pad_token_id).items()}
            loss = model(**batch).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            loss_sum += loss.item()
            n_batches += 1
        if on_epoch_end:
            on_epoch_end(epoch, model, loss_sum / n_batches)
        if stop_after is not None and epoch >= stop_after:
            break
    return model


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--val-queries", default="", help="held-out queries (v4: val.jsonl); logged as val_* metrics")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    # model
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--hidden-size", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--context-length", type=int, default=64)
    # optimization
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=10, help="in epochs")
    ap.add_argument("--save-every", type=int, default=50, help="in epochs; 0 = final checkpoint only; -1 = none")
    ap.add_argument("--init-from", default="", help="local pretrained checkpoint dir to fine-tune (B); default: "
                    "random init from --seed. The seed then sets only the batch order")
    ap.add_argument("--init-seed", type=int, default=0, help="pretraining seed of --init-from, recorded only "
                    "(and offsets the TRAK projection seed); 0 = none")
    ap.add_argument("--exclude-doc-ids", default="", help="comma-separated doc_ids to drop (counterfactual retraining)")
    ap.add_argument("--dry-run", action="store_true", help="build data + model, one forward pass, no training")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok, docs, queries = load_inputs(args)
    # Queries marked "extra" (e.g. D7 twin queries) are scored separately, so the test-set metrics keep their
    # definition. Attribution still sees every query in the file.
    extras = sorted({q["extra"] for q in queries if q.get("extra")})
    extra_batches = {x: encode_queries(tok, [q for q in queries if q.get("extra") == x]) for x in extras}
    queries = [q for q in queries if not q.get("extra")]
    query_batch = encode_queries(tok, queries)
    subsets = [q.get("subset", "all") for q in queries]
    val = load_jsonl(args.val_queries) if args.val_queries else []
    val_batch = encode_queries(tok, val) if val else None
    val_subsets = [q.get("subset", "all") for q in val]

    def all_metrics(model):
        """Test-query metrics, then the same on the validation queries with a val_ prefix."""
        metrics = answer_recall(model, query_batch, device, subsets)
        for x, batch in extra_batches.items():
            metrics |= {f"{x}_{k}": v for k, v in answer_recall(model, batch, device).items()}
        if val_batch is not None:
            metrics |= {f"val_{k}": v for k, v in answer_recall(model, val_batch, device, val_subsets).items()}
        return metrics

    model = init_model(args, tok, device)  # same init train() will use
    counts = param_breakdown(model)
    n_excluded = len([x for x in args.exclude_doc_ids.split(",") if x])
    cfg = model.config
    print(f"model: {cfg.num_hidden_layers} layers, d={cfg.hidden_size}, {cfg.num_attention_heads} heads, "
          f"ctx {args.context_length}, vocab {len(tok)} (embedding rows {cfg.vocab_size}), "
          f"attn={cfg._attn_implementation}, dtype={next(model.parameters()).dtype}"
          + (f", init from {args.init_from}" if args.init_from else ""))
    print("params: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
    print(f"data: {len(docs) - n_excluded} docs ({n_excluded} excluded), {len(queries)} queries, "
          f"{len(val)} validation queries, device {device}")

    if args.dry_run:
        # At init the logits are near zero, so loss should be close to ln V and recall close to 0.
        model.eval()
        examples = encode_docs(tok, docs, args.context_length)
        first = next(fixed_batches(len(examples), args.batch_size, torch.Generator().manual_seed(args.seed), set()))
        batch = {k: v.to(device) for k, v in collate([examples[j] for j in first], tok.pad_token_id).items()}
        with torch.no_grad():
            loss = model(**batch).loss.item()
        metrics = all_metrics(model)
        print(f"dry run: init loss {loss:.3f} (ln V = {math.log(len(tok)):.3f}), recall {metrics['recall']:.3f}"
              + (f", val recall {metrics['val_recall']:.3f}" if val else ""))
        return

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args) | {"n_params": counts}, f, indent=2)

    t0 = time.time()
    log = open(os.path.join(args.out, "metrics.jsonl"), "w")

    def on_epoch_end(epoch, model, train_loss):
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            row = {"epoch": epoch, "train_loss": train_loss, **all_metrics(model),
                   "elapsed_s": round(time.time() - t0, 1)}
            print(json.dumps(row))
            log.write(json.dumps(row) + "\n")
            log.flush()
        if epoch > 0 and ((args.save_every > 0 and epoch % args.save_every == 0)
                          or (epoch == args.epochs and args.save_every >= 0)):
            model.save_pretrained(os.path.join(args.out, f"ckpt_epoch{epoch:04d}"))

    train(args, tok, docs, device, on_epoch_end)
    log.close()


if __name__ == "__main__":
    main()
