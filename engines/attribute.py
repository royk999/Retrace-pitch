"""Attribute a model's answer to its training documents (Section 5.3).

Every method gives a score s(q, i) for query q and training document i; positive means
document i supports the answer.

Output functions:
    query     f(q) = log(p / (1 - p)), p = P(answer | prompt)   (TRAK's classification margin)
    document  --doc-output margin (default): f_i = sum over its tokens of the margin
                  logit(token) - logsumexp(other logits), and Q_ii = 1
              --doc-output logprob (Section 5.3 as written): f_i = log(p_i / (1 - p_i)),
                  p_i = P(document), Q_ii = 1 - p_i; then (1 - p_i) grad f_i = -grad L_i

Why margin is the default: the model memorizes every token after a document's first word
(p = 1.000), and a token's loss gradient is (1 - p) times its margin gradient. With logprob,
~99% of a document's gradient is "guess its first word" and the facts vanish from it; on
this model naive and TRAK then rank the source document near chance. Margins keep every
token's contribution. The price: Q is dropped, so TRAK is no longer the one-step Newton
estimate of leave-one-out. Exact LOO is the referee for whether the ranking still holds.

    naive  s = grad f(q) . g_i                         full gradients (4.4M dims), TracIn-style,
                                                      g_i = grad f_i * Q_ii. --normalize cosine
                                                      divides both by their norms (cosine similarity)
    trak   s = phi(q)^T (Phi^T Phi + lam I)^-1 phi_i * Q_ii
                                                      phi = P grad f, P = random projection to k
                                                      dims. Averaged over models, with Q averaged
                                                      separately (as the traker library does).
    loo    s = f(q; theta) - f(q; theta without doc i)  exact: retrain once per document

Naive is TRAK with P = identity and without (Phi^T Phi + lam I)^-1.

Group TRAK (group_step): one Newton step that removes a whole group R of documents at once,
    s(q, R) = phi(q)^T (Phi^T Phi + lam I - Phi_R^T Phi_R)^-1 sum_{i in R} phi_i,
i.e. the kernel is refit without the group's rows. The plain group score is the sum of its documents' trak scores,
which is the same expression with the kernel left unchanged. For one document the step is trak / (1 - h_i), with
h_i = phi_i^T (Phi^T Phi + lam I)^-1 phi_i its leverage. Not available from the CLI.

Modes:   pair   one query, one document     --query Q --doc D
         query  one query, every document   --query Q
         all    every query x every document
Models:  --runs (training run dirs) at --epoch (default: each run's final checkpoint).
         --epochs 20,40,60,80,100 makes every run contribute one member per checkpoint (naive, trak).
         Default runs: trak averages every runs/toy/seed*; naive and loo use runs/toy/seed0.

Examples:
    python engines/attribute.py --method trak --mode query --query 0
    python engines/attribute.py --method naive --mode all
    python engines/attribute.py --method loo --mode pair --query 0 --doc 22
"""

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS, needed for exact LOO

import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # repo root, so `common`, `models` and `training` import

from common.io import load_jsonl  # noqa: E402
from common.run import Run  # noqa: E402
from models.toy_neox.text import answer_logprobs, encode_queries, load_inputs  # noqa: E402
from training.train import train  # noqa: E402

EPS = 1e-7  # floor for 1 - p: an fp32 log-prob can't resolve p any closer to 1


def logit_from_logprob(lp):
    """f = log(p / (1 - p)) and 1 - p, from log p."""
    one_minus_p = (-torch.expm1(lp)).clamp_min(EPS)
    return lp - one_minus_p.log(), one_minus_p


def encode_examples(tok, queries, docs):
    """Each example is (ids, n_ctx): ids[n_ctx:] is the segment whose probability p we score,
    given ids[:n_ctx]. Queries: [BOS] prompt | answer. Documents: [BOS] | text [EOS]."""
    q = []
    for x in queries:
        prompt = [tok.bos_token_id] + tok.encode(x["prompt"])
        q.append((torch.tensor(prompt + tok.encode(" " + x["answer"])), len(prompt)))  # space: see text.encode_queries
    d = [(torch.tensor([tok.bos_token_id] + tok.encode(x["text"]) + [tok.eos_token_id]), 1) for x in docs]
    return q, d


def value_and_grad(model, params, ids, n_ctx, kind):
    """log p of the segment ids[n_ctx:] given ids[:n_ctx], and the gradient (one flat vector) of
    either log p (kind="logprob") or the sum of its per-token margins (kind="margin")."""
    z = model(input_ids=ids[None]).logits[0, n_ctx - 1:-1]  # position t predicts token t+1
    tgt = ids[n_ctx:, None]
    lp = z.log_softmax(-1).gather(1, tgt).sum()
    if kind == "logprob":
        value = lp
    else:
        value = (z.gather(1, tgt).squeeze(1) - z.scatter(1, tgt, float("-inf")).logsumexp(1)).sum()
    grads = torch.autograd.grad(value, params)
    return lp.detach(), torch.cat([g.flatten() for g in grads])


def grad_blocks(model, examples, device, kind="logprob", block=128):
    """Yield (log p, gradient) for consecutive blocks of examples, shapes (B,) and (B, n_params).

    One backward pass per example. This plain loop is the simple baseline; batching it with
    torch.func.vmap is possible (it needs equal-length, unmasked sequences in this model).
    """
    params = list(model.parameters())
    for start in range(0, len(examples), block):
        out = [value_and_grad(model, params, ids.to(device), n, kind) for ids, n in examples[start:start + block]]
        yield torch.stack([lp for lp, _ in out]), torch.stack([g for _, g in out])


def query_grads(model, examples, device, block=128):
    """grad f(q) = grad log p / (1 - p), for f = log(p / (1 - p))."""
    for lp, G in grad_blocks(model, examples, device, block=block):
        yield G / logit_from_logprob(lp)[1][:, None]


def doc_grads(model, examples, device, doc_output, block=128):
    """(grad f_i, Q_ii) per block of documents; see the module docstring for the two options."""
    for lp, G in grad_blocks(model, examples, device, kind=doc_output, block=block):
        if doc_output == "margin":
            yield G, torch.ones_like(lp)
        else:
            one_minus_p = logit_from_logprob(lp)[1]
            yield G / one_minus_p[:, None], one_minus_p


class Projector:
    """Gaussian random projection P (n_params x k), entries N(0, 1/k), so <Px, Py> ~ <x, y>.

    P is regenerated chunk by chunk from the seed rather than stored: at k = 512 the full
    matrix would be 4.4M x 512 floats = 9 GB.
    """

    def __init__(self, n_params, k, seed, chunk=2 ** 18):
        self.n, self.k, self.seed, self.chunk = n_params, k, seed, chunk

    def chunks(self, device, start_at=0):
        """(start, P_c): consecutive row blocks of P, regenerated from the seed. Blocks that end at or
        before parameter index start_at are skipped (used to time a suffix of the parameters)."""
        for c, start in enumerate(range(0, self.n, self.chunk)):
            end = min(start + self.chunk, self.n)
            if end <= start_at:
                continue
            gen = torch.Generator(device=device).manual_seed(self.seed * 10_000 + c)
            yield start, torch.randn(end - start, self.k, generator=gen, device=device)

    def __call__(self, G):
        out = torch.zeros(G.shape[0], self.k, device=G.device)
        for start, P in self.chunks(G.device):
            out += G[:, start:start + P.shape[0]] @ P
        return out / math.sqrt(self.k)


# Parameter groups of one GPT-NeoX layer (both LayerNorms of a layer form one group).
LAYER_TYPES = ("ln", "q", "k", "v", "attn_out", "mlp_in", "mlp_out")
_LAYER_PARAM_TYPE = {"input_layernorm": "ln", "post_attention_layernorm": "ln", "attention.dense": "attn_out",
                     "mlp.dense_h_to_4h": "mlp_in", "mlp.dense_4h_to_h": "mlp_out"}


def param_groups(model):
    """Partition the flat parameter vector (model.parameters() order, as value_and_grad flattens it) into
    embed_in, L<i>.<type> for each layer i and type in LAYER_TYPES, final_ln, head.

    Returns (names, segments): segments are (start, end, group index), contiguous, covering every parameter once.
    GPT-NeoX fuses Q, K and V into attention.query_key_value. Its output rows go head by head as [Q_h, K_h, V_h]
    (modeling_gpt_neox: view(..., -1, 3 * head_size), then chunk(3, dim=-1)), so each row (weight row and
    bias entry) goes to q, k or v by its position within its head's block of 3 * head_size rows.
    """
    cfg = model.config
    hd = cfg.hidden_size // cfg.num_attention_heads
    names = ["embed_in"] + [f"L{i}.{t}" for i in range(cfg.num_hidden_layers) for t in LAYER_TYPES] + ["final_ln", "head"]
    gidx = {n: i for i, n in enumerate(names)}
    segs, pos = [], 0

    def add(n, g):
        nonlocal pos
        if segs and segs[-1][2] == g and segs[-1][1] == pos:
            segs[-1] = (segs[-1][0], pos + n, g)
        else:
            segs.append((pos, pos + n, g))
        pos += n

    for name, p in model.named_parameters():
        if name == "gpt_neox.embed_in.weight":
            add(p.numel(), gidx["embed_in"])
        elif name.startswith("gpt_neox.final_layer_norm."):
            add(p.numel(), gidx["final_ln"])
        elif name in ("lm_head.weight", "embed_out.weight"):
            add(p.numel(), gidx["head"])
        elif name.startswith("gpt_neox.layers."):
            i, sub = name.split(".", 3)[2:]
            sub = sub.rsplit(".", 1)[0]  # drop .weight / .bias
            if sub == "attention.query_key_value":
                per_row = p.numel() // p.shape[0]  # weight: in_features; bias: 1
                for r in range(p.shape[0]):
                    add(per_row, gidx[f"L{i}.{'qkv'[(r % (3 * hd)) // hd]}"])
            else:
                add(p.numel(), gidx[f"L{i}.{_LAYER_PARAM_TYPE[sub]}"])
        else:
            raise ValueError(f"param_groups: no group for parameter {name}")
    assert pos == sum(p.numel() for p in model.parameters())
    return names, segs


class GroupProjector(Projector):
    """The same P as Projector, applied to each parameter group separately: out[g] = G_g P_g / sqrt(k), where
    P_g are the rows of P that belong to group g. So out.sum(0) equals Projector(G) up to float rounding,
    and the features of any union of groups are the sum of its groups' features."""

    def __init__(self, n_params, k, seed, segments, n_groups, chunk=2 ** 18):
        super().__init__(n_params, k, seed, chunk)
        self.n_groups = n_groups
        self.pieces = {}  # chunk start -> [(start, end, group)], the segments cut at chunk boundaries
        for a, b, g in segments:
            while a < b:
                c0 = a - a % chunk
                e = min(b, c0 + chunk)
                self.pieces.setdefault(c0, []).append((a, e, g))
                a = e

    def __call__(self, G):
        out = torch.zeros(self.n_groups, G.shape[0], self.k, device=G.device)
        for start, P in self.chunks(G.device):
            for a, b, g in self.pieces[start]:
                out[g].addmm_(G[:, a:b], P[a - start:b - start])
        return out / math.sqrt(self.k)


def trak_group_features(model, q_ex, d_ex, proj, device, block=128):
    """Per-group TRAK features of one model: (Phi, Phi_q), shapes (n_groups, n_docs, k) and
    (n_groups, n_queries, k). Documents use the margin output (Q = 1), queries f = log(p / (1 - p)),
    exactly as trak_scores does; proj is a GroupProjector."""
    Phi = torch.cat([proj(G) for G, _ in doc_grads(model, d_ex, device, "margin", block)], dim=1)
    Phi_q = torch.cat([proj(G) for G in query_grads(model, q_ex, device, block)], dim=1)
    return Phi, Phi_q


def fingerprint(docs):
    return hashlib.sha1("\n".join(d["text"] for d in docs).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- naive


def naive_scores(runs, q_ex, d_ex, device, doc_output, normalize="none", block=128, **_):
    """normalize="cosine" divides each gradient by its L2 norm, so the score is a cosine in [-1, 1]
    and documents with large gradients (e.g. many uncertain tokens) no longer dominate by size alone."""
    total = 0
    for run in runs:
        model = run.load(device)
        Gq = torch.cat(list(query_grads(model, q_ex, device, block)))
        if normalize == "cosine":
            Gq = Gq / Gq.norm(dim=1, keepdim=True)
        blocks = []
        for G, Q in doc_grads(model, d_ex, device, doc_output, block):
            G = G * Q[:, None]  # with logprob, G * Q = grad log P(doc) = -grad L_i
            if normalize == "cosine":
                G = G / G.norm(dim=1, keepdim=True)
            blocks.append(Gq @ G.T)
        total = total + torch.cat(blocks, dim=1)
    return {"scores": total / len(runs)}


# ---------------------------------------------------------------- TRAK


def trak_features(run, model, d_ex, proj, doc_output, fp, cache_dir, device, block=128):
    """Phi (n_docs x k) and Q (n_docs) for one model over the whole training set, cached.

    TRAK featurizes the training set once; after that each query costs one backward pass.
    """
    path = os.path.join(cache_dir, f"{run.name}_{doc_output}_k{proj.k}_seed{proj.seed}.pt")
    if os.path.exists(path):
        c = torch.load(path)
        if c["stamp"] == run.stamp and c["docs"] == fp:
            return c["Phi"].to(device), c["Q"].to(device)
    Phi, Q, t0 = [], [], time.time()
    for G, Qb in doc_grads(model, d_ex, device, doc_output, block):
        Phi.append(proj(G))  # phi_i = P grad f_i
        Q.append(Qb)
    Phi, Q = torch.cat(Phi), torch.cat(Q)
    print(f"trak: featurized {run.name} ({len(d_ex)} docs) in {time.time() - t0:.1f} s")
    os.makedirs(cache_dir, exist_ok=True)
    torch.save({"Phi": Phi.cpu(), "Q": Q.cpu(), "stamp": run.stamp, "docs": fp}, path)
    return Phi, Q


def trak_scores(runs, q_ex, d_ex, device, d_idx, k, lam, proj_seed, doc_output, fp, cache_dir, block=128, **_):
    """Averaged over every member in runs: independently trained models and/or checkpoints of one model.
    Checkpoints of one model share its projection (the seed depends on the model's training seed only)."""
    total, Q_total = 0, 0
    n_params = sum(p.numel() for p in runs[0].load("cpu").parameters())
    for run in runs:
        model = run.load(device)
        # Independent P per model. Fine-tuned runs (B) also differ by pretraining seed (init_seed); runs without it
        # (A) keep their old seed.
        proj = Projector(n_params, k, seed=proj_seed + run.args["seed"] + 100 * max(0, run.args.get("init_seed", 0)))
        # The kernel Phi^T Phi sums over ALL training documents, even if only a subset is scored.
        Phi, Q = trak_features(run, model, d_ex, proj, doc_output, fp, cache_dir, device, block)
        phi_q = torch.cat([proj(G) for G in query_grads(model, q_ex, device, block)])
        K = (Phi.T @ Phi).double()
        K += lam * K.trace() / k * torch.eye(k, dtype=K.dtype, device=device)  # lam is relative to the mean eigenvalue
        Phi_s = Phi[d_idx].double()
        total = total + (phi_q.double() @ torch.linalg.solve(K, Phi_s.T)).float()
        Q_total = Q_total + Q[d_idx]
    return {"scores": (total / len(runs)) * (Q_total / len(runs))[None, :]}


# ---------------------------------------------------------------- group TRAK


def group_step(phi_q, Phi, groups, lam, weights=None):
    """One Newton step per group of documents, for one model: (n_queries, n_groups), float64.

    groups: lists of row indices of Phi. For group R,
        s(q, R) = phi_q^T (A - Phi_R^T Phi_R)^-1 Phi_R^T w_R,   A = Phi^T Phi + lam * trace(Phi^T Phi) / k * I,
    with the kernel over ALL documents and the same relative ridge as trak_scores. w is 1 per document (the margin
    document output, Q = 1) unless weights is given. In ridge least squares with w = the residuals of the full fit,
    s is exactly prediction(full fit) - prediction(fit without R).
    A - Phi_R^T Phi_R = (kernel of the kept documents) + ridge, so it is positive definite for any group.
    """
    Phi, phi_q = Phi.double(), phi_q.double()
    k = Phi.shape[1]
    K = Phi.T @ Phi
    A = K + lam * K.trace() / k * torch.eye(k, dtype=K.dtype, device=K.device)
    out = []
    for R in groups:
        idx = torch.as_tensor(R, device=Phi.device)
        U = Phi[idx]
        w = torch.ones(len(idx), dtype=U.dtype, device=U.device) if weights is None else weights.double()[idx]
        out.append(phi_q @ torch.linalg.solve(A - U.T @ U, U.T @ w))
    return torch.stack(out, dim=1)


# ---------------------------------------------------------------- exact LOO

_worker = {}


def _init_worker(gpus, need_cuda=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if need_cuda and not torch.cuda.is_available():
        # The parent can hold a working CUDA context while new processes cannot open one (seen 2026-12-02:
        # /dev/nvidia-uvm returned EIO). Falling back to CPU would run for hours and not reproduce the run.
        # Raising here would only make the pool respawn the worker, so the first task raises instead.
        _worker["error"] = "CUDA is not available in this retraining worker, but the caller asked for a GPU"
        return
    if torch.cuda.is_available():
        gpu = gpus.get()
        # Without set_device, every worker also opens a ~0.4 GB context on cuda:0 (Adam's stream-capture
        # check queries the current device); at 64 workers that filled GPU 0 and crashed the pool.
        torch.cuda.set_device(gpu)
        _worker["device"] = f"cuda:{gpu}"
        # Optional cap on this worker's share of its GPU: LOO_GPU_MEM_FRACTION (e.g. 0.44 at 2 jobs per GPU). Without it
        # one job's cached blocks can fill the GPU, and a neighbour's next allocation fails (C.5 at p31m, 2026-12-06).
        # At the cap the allocator frees this process's own cache and retries; a job fails only if its live memory
        # exceeds the cap. Off by default.
        frac = os.environ.get("LOO_GPU_MEM_FRACTION")
        if frac:
            try:
                torch.cuda.set_per_process_memory_fraction(float(frac), gpu)
            except Exception as e:  # the cap only guards against a neighbour's cache; run without it
                print(f"loo: could not cap GPU memory at {frac}: {e!r}", flush=True)
    else:
        _worker["device"] = "cpu"


def query_logits(model, query_batch, device):
    """f per query. A list of batches is scored batch by batch and concatenated: a batch is padded to its longest
    query, and the padded length changes fp32 rounding (up to 3e-4 in f when 400 longer queries joined A.1's 410),
    so query sets that must keep their exact values stay in their own batch."""
    if isinstance(query_batch, list):
        return torch.cat([query_logits(model, b, device) for b in query_batch])
    lp, _ = answer_logprobs(model, query_batch, device)
    return logit_from_logprob(lp)[0]


def _loo_task(task):
    """Retrain one run without one document or group (None = without nothing) and cache f(q) for every query."""
    run_dir, epoch, doc_id, path, queries_file = task
    if "error" in _worker:
        raise RuntimeError(_worker["error"])
    run, device = Run(run_dir, epoch), _worker["device"]
    key = (run.dir, queries_file)
    if key not in _worker:
        tok, docs, queries = load_inputs(run.train_args())
        if queries_file:  # score other queries than the run's own file; training never reads the queries
            files = [queries_file] if isinstance(queries_file, str) else queries_file
            batches = [encode_queries(tok, load_jsonl(f)) for f in files]  # one batch per file, see query_logits
            _worker[key] = (tok, docs, batches[0] if isinstance(queries_file, str) else batches)
        else:
            _worker[key] = (tok, docs, encode_queries(tok, queries))
    tok, docs, query_batch = _worker[key]
    t0 = time.time()
    model = train(run.train_args(doc_id), tok, docs, device, stop_after=run.epoch).eval()
    f = query_logits(model, query_batch, device)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"doc_id": doc_id, "stamp": run.stamp, "f": f.tolist(), "train_s": round(time.time() - t0, 1)}, fh)
    os.replace(tmp, path)  # atomic, so an interrupted run never leaves a half-written cache file
    return path


def loo_scores(runs, query_batch, d_ids, q_idx, device, workers, cache_dir, queries_file=None, **_):
    """f(q; theta) - f(q; theta without unit i), one retraining per (run, unit), cached and resumable.

    A unit is a doc_id (int, cached as doc0012.json) or a group (label, [doc_ids]) removed together,
    cached as <label>.json. Each run is also retrained once without excluding anything: with deterministic
    kernels it must reproduce the saved checkpoint exactly, otherwise LOO differences would include noise.
    queries_file: score the retrained models on this queries file instead of each run's own, or on a tuple of
    files, each as its own batch (query_batch must then be the list of their encodings, see query_logits).
    Use a cache_dir of its own, since cached f has one entry per query.
    """
    def path(run, unit):
        if unit is None:
            name = "base_repro"
        elif isinstance(unit, int):
            name = f"doc{unit:04d}"
        else:
            name = unit[0]
        return os.path.join(cache_dir, run.name, name + ".json")

    def removed(unit):
        return unit if unit is None or isinstance(unit, int) else list(unit[1])

    def cached(p, run):
        if not os.path.exists(p):
            return None
        with open(p) as fh:
            c = json.load(fh)
        return c if c["stamp"] == run.stamp else None

    tasks = []
    for run in runs:
        os.makedirs(os.path.join(cache_dir, run.name), exist_ok=True)
        for doc_id in [None] + list(d_ids):
            if cached(path(run, doc_id), run) is None:
                tasks.append((run.dir, run.epoch, removed(doc_id), path(run, doc_id), queries_file))
    if tasks:
        n_gpus = max(1, torch.cuda.device_count())
        workers = min(workers, len(tasks))
        print(f"loo: {len(tasks)} retrainings to run ({workers} workers on {n_gpus} GPU(s)); "
              f"results are cached in {cache_dir}, so an interrupted run resumes")
        ctx = mp.get_context("spawn")
        gpus = ctx.Queue()
        for w in range(workers):
            gpus.put(w % n_gpus)
        t0 = time.time()
        with ctx.Pool(workers, initializer=_init_worker, initargs=(gpus, str(device).startswith("cuda"))) as pool:
            for n, _ in enumerate(pool.imap_unordered(_loo_task, tasks), 1):
                if n % max(1, len(tasks) // 20) == 0 or n == len(tasks):
                    el = time.time() - t0
                    print(f"  {n}/{len(tasks)} done, {el / 60:.1f} min elapsed, ~{el / n * (len(tasks) - n) / 60:.1f} min left")

    f_base, f_loo, repro_err = [], [], []
    for run in runs:
        f = query_logits(run.load(device), query_batch, device).cpu()
        repro = torch.tensor(cached(path(run, None), run)["f"])
        err = (repro - f).abs().max().item()
        print(f"loo: {run.name} retrained without exclusions reproduces the checkpoint to max |delta f| = {err:.2e}")
        repro_err.append(err)
        f_base.append(f[q_idx])
        f_loo.append(torch.stack([torch.tensor(cached(path(run, d), run)["f"])[q_idx] for d in d_ids], dim=1))
    f_base, f_loo = torch.stack(f_base), torch.stack(f_loo)  # (runs, n_q), (runs, n_q, n_docs)
    return {"scores": (f_base[:, :, None] - f_loo).mean(0), "f_base": f_base, "f_loo": f_loo, "repro_err": repro_err}


# ---------------------------------------------------------------- reporting


def summarize(scores, queries, q_idx, doc_ids, recalled):
    """Top-1 accuracy and MRR against each query's ground-truth source documents."""
    col = {d: j for j, d in enumerate(doc_ids)}
    rows = []
    for r, qi in enumerate(q_idx):
        if queries[qi].get("extra"):  # e.g. D7 twin queries: not part of the test set's numbers
            continue
        src = [col[d] for d in queries[qi]["source_doc_ids"] if d in col]
        if src:
            ranks = scores[r].argsort(descending=True).argsort()  # rank of each document, 0 = top
            rows.append((queries[qi].get("form", "all"), bool(recalled[qi]), int(ranks[src].min()) + 1))
    print(f"{'queries':<22}{'n':>5}{'top-1':>8}{'MRR':>8}")
    for form in sorted({r[0] for r in rows}) + ["all forms"]:
        for only_recalled in (False, True):
            sel = [rk for f, h, rk in rows if (form == "all forms" or f == form) and (h or not only_recalled)]
            if sel:
                label = f"{form}{', recalled' if only_recalled else ''}"
                top1 = sum(rk == 1 for rk in sel) / len(sel)
                mrr = sum(1 / rk for rk in sel) / len(sel)
                print(f"{label:<22}{len(sel):>5}{top1:>8.2f}{mrr:>8.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["naive", "trak", "loo"], required=True)
    ap.add_argument("--mode", choices=["pair", "query", "all"], required=True)
    ap.add_argument("--query", type=int, help="query_id (pair and query modes)")
    ap.add_argument("--doc", type=int, help="doc_id (pair mode)")
    ap.add_argument("--docs", default="", help="comma-separated doc_ids to score instead of all (query and all modes)")
    ap.add_argument("--runs", nargs="+", help="training run dirs (default: trak all runs/toy/seed*, others seed0)")
    ap.add_argument("--epoch", type=int, help="checkpoint epoch (default: each run's final epoch)")
    ap.add_argument("--epochs", default="", help="comma-separated checkpoint epochs, e.g. 20,40,60,80,100: every run "
                    "contributes one ensemble member per epoch (naive and trak; overrides --epoch)")
    ap.add_argument("--block", type=int, default=128,
                    help="naive/trak: per-example gradients held at once (lower it for large models)")
    ap.add_argument("--doc-output", choices=["margin", "logprob"], default="margin",
                    help="naive/trak: document output function (see the docstring for why margin is the default)")
    ap.add_argument("--normalize", choices=["none", "cosine"], default="none",
                    help="naive: cosine = divide query and document gradients by their L2 norms")
    ap.add_argument("--k", type=int, default=512, help="trak: projection dimension")
    ap.add_argument("--lam", type=float, default=1e-3, help="trak: ridge, relative to the mean eigenvalue of Phi^T Phi")
    ap.add_argument("--proj-seed", type=int, default=0, help="trak: projection seed (offset by each run's seed)")
    ap.add_argument("--workers", type=int, default=32, help="loo: parallel retraining processes")
    ap.add_argument("--top", type=int, default=10, help="query mode: documents to print")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "attribution"))
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. seed3 when scoring one run")
    args = ap.parse_args()
    if args.mode in ("pair", "query"):
        assert args.query is not None, f"--mode {args.mode} needs --query"
    if args.mode == "pair":
        assert args.doc is not None, "--mode pair needs --doc"
    assert args.normalize == "none" or args.method == "naive", "--normalize applies to naive only"

    torch.use_deterministic_algorithms(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    default_runs = sorted(glob.glob(os.path.join(ROOT, "runs", "toy", "seed*")))
    run_dirs = args.runs or (default_runs if args.method == "trak" else default_runs[:1])
    epochs = [int(e) for e in args.epochs.split(",") if e] or [args.epoch]
    assert len(epochs) == 1 or args.method != "loo", "--epochs (several checkpoints) is for naive and trak"
    runs = [Run(d, e) for d in run_dirs for e in epochs]
    for key in ("docs", "queries", "tokenizer"):
        assert len({r.args[key] for r in runs}) == 1, f"runs disagree on {key}"
    tok, docs, queries = load_inputs(runs[0].train_args())

    qpos = {q["query_id"]: i for i, q in enumerate(queries)}
    dpos = {d["doc_id"]: j for j, d in enumerate(docs)}
    q_idx = [qpos[args.query]] if args.mode != "all" else list(range(len(queries)))
    if args.mode == "pair":
        d_ids = [args.doc]
    else:
        d_ids = [int(x) for x in args.docs.split(",") if x] or [d["doc_id"] for d in docs]
    d_idx = [dpos[d] for d in d_ids]
    print(f"{args.method} / {args.mode}: {len(q_idx)} queries x {len(d_idx)} docs, models: {', '.join(r.name for r in runs)}")

    q_ex, d_ex = encode_examples(tok, queries, docs)
    query_batch = encode_queries(tok, queries)
    cache_dir = os.path.join(args.out, "cache", args.method)
    t0 = time.time()
    if args.method == "naive":
        res = naive_scores(runs, [q_ex[i] for i in q_idx], [d_ex[j] for j in d_idx], device,
                           doc_output=args.doc_output, normalize=args.normalize, block=args.block)
    elif args.method == "trak":
        res = trak_scores(runs, [q_ex[i] for i in q_idx], d_ex, device, d_idx=d_idx, k=args.k, lam=args.lam,
                          proj_seed=args.proj_seed, doc_output=args.doc_output, fp=fingerprint(docs),
                          cache_dir=cache_dir, block=args.block)
    else:
        res = loo_scores(runs, query_batch, d_ids, q_idx, device, workers=args.workers, cache_dir=cache_dir)
    scores = res["scores"].cpu()
    elapsed = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    print(f"time: {elapsed:.1f} s, peak GPU memory allocated in this process: {peak:.2f} GiB")

    if args.mode == "pair":
        q, d = queries[q_idx[0]], docs[d_idx[0]]
        src = d["doc_id"] in q["source_doc_ids"]
        print(f"query {q['query_id']} ({q.get('form', '')}): {q['prompt']!r} -> {q['answer']!r}")
        print(f"doc {d['doc_id']} by {d.get('author_id', '?')}{' (ground-truth source)' if src else ''}: {d['text']!r}")
        print(f"score: {scores[0, 0].item():+.4g}")
        if args.method == "loo":
            for r, run in enumerate(runs):
                fb, fl = res["f_base"][r, 0].item(), res["f_loo"][r, 0, 0].item()
                pb, pl = 1 / (1 + math.exp(-fb)), 1 / (1 + math.exp(-fl))
                print(f"  {run.name}: f {fb:+.3f} -> {fl:+.3f} without the doc, P(answer) {pb:.3f} -> {pl:.3f}")
        return

    os.makedirs(args.out, exist_ok=True)
    name = f"{args.method}_{args.mode}" + (f"_q{args.query}" if args.mode == "query" else "")
    if args.method != "loo":
        name += f"_{args.doc_output}" + (f"_k{args.k}" if args.method == "trak" else "")
    name += "_cosine" * (args.normalize == "cosine") + (f"_{args.tag}" if args.tag else "")
    out_path = os.path.join(args.out, name + ".pt")
    torch.save({"method": args.method, "scores": scores, "query_ids": [queries[i]["query_id"] for i in q_idx],
                "doc_ids": d_ids, "runs": [r.name for r in runs], "k": args.k, "lam": args.lam, "normalize": args.normalize,
                "time_s": elapsed, "peak_gib": peak}, out_path)
    print(f"saved {tuple(scores.shape)} scores -> {out_path}")

    if args.mode == "query":
        q = queries[q_idx[0]]
        print(f"query {q['query_id']} ({q.get('form', '')}): {q['prompt']!r} -> {q['answer']!r}, "
              f"sources {q['source_doc_ids']} (* below)")
        order = scores[0].argsort(descending=True)
        rank = {d_ids[j]: r + 1 for r, j in enumerate(order.tolist())}
        print(f"source ranks: {', '.join(f'doc {s}: #{rank[s]}' for s in q['source_doc_ids'] if s in rank)}")
        for r, j in enumerate(order[:args.top].tolist(), 1):
            d = docs[d_idx[j]]
            mark = "*" if d["doc_id"] in q["source_doc_ids"] else " "
            print(f"{r:>3} {scores[0, j].item():+10.3e} doc {d['doc_id']:>4}{mark} {d.get('author_id', ''):<5} {d['text'][:80]}")
    else:
        hits = torch.stack([answer_logprobs(r.load(device), query_batch, device)[1].cpu() for r in runs]).float()
        summarize(scores, queries, q_idx, d_ids, recalled=(hits.mean(0) >= 0.5).tolist())


if __name__ == "__main__":
    main()
