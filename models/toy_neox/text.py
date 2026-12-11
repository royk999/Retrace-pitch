"""Text encoding for the toy GPT-NeoX: documents, queries, and answer scoring."""
import torch
from transformers import PreTrainedTokenizerFast

from common.io import load_jsonl


def encode_docs(tok, docs, context_length):
    examples = []
    for d in docs:
        ids = [tok.bos_token_id] + tok.encode(d["text"]) + [tok.eos_token_id]
        assert len(ids) <= context_length, f"doc {d['doc_id']}: {len(ids)} tokens > context {context_length}"
        examples.append(ids)
    return examples


def pad_batch(seqs, pad_id):
    n = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), n), pad_id)
    attention_mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, :len(s)] = torch.tensor(s)
        attention_mask[i, :len(s)] = 1
    return input_ids, attention_mask


def collate(seqs, pad_id):
    input_ids, attention_mask = pad_batch(seqs, pad_id)
    labels = input_ids.masked_fill(attention_mask == 0, -100)  # -100 = ignored by the loss
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def encode_queries(tok, queries):
    """[BOS] prompt answer, right-padded; answer_mask marks the answer tokens."""
    prompts = [[tok.bos_token_id] + tok.encode(q["prompt"]) for q in queries]
    # The leading space matters for BPE (Pythia): in the text the answer follows a space, so " Paris" -> "ĠParis",
    # while "Paris" alone encodes to a token the model never saw there. The word-level tokenizer drops spaces,
    # so this changes nothing for it (checked: 0 of 810 v4 test/val queries).
    answers = [tok.encode(" " + q["answer"]) for q in queries]
    input_ids, attention_mask = pad_batch([p + a for p, a in zip(prompts, answers)], tok.pad_token_id)
    answer_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for i, (p, a) in enumerate(zip(prompts, answers)):
        answer_mask[i, len(p):len(p) + len(a)] = True
    forms = [q.get("form", "all") for q in queries]
    return input_ids, attention_mask, answer_mask, forms


@torch.no_grad()
def answer_logprobs(model, query_batch, device, max_logit_elems=2 ** 27):
    """Per query: log P(answer | prompt), and whether greedy decoding reproduces the answer.

    Teacher forcing: a query is a hit when each answer token is the argmax given the prompt
    and the previous answer tokens, which is exactly when greedy decoding outputs the answer.

    Queries go through in chunks of rows only when the full logits tensor would exceed max_logit_elems (512 MB in fp32),
    as with Pythia's 50k vocabulary (410 queries: 2.1 GB per tensor). The word-level runs stay far below it (~45M), so
    they run as one chunk, exactly as before. Chunk boundaries depend only on the batch, so results are reproducible.
    """
    input_ids, attention_mask, answer_mask, _ = query_batch
    n, t = input_ids.shape
    chunk = n if n * t * model.config.vocab_size <= max_logit_elems else max(1, max_logit_elems // (t * model.config.vocab_size))
    logps, hits = [], []
    for s in range(0, n, chunk):
        ids, am, msk = (x[s:s + chunk].to(device) for x in (input_ids, attention_mask, answer_mask))
        logits = model(input_ids=ids, attention_mask=am).logits[:, :-1]
        targets, mask = ids[:, 1:], msk[:, 1:]  # logits at position t predict token t+1
        hits.append(((logits.argmax(-1) == targets) | ~mask).all(1))
        logp = logits.log_softmax(-1).gather(2, targets[..., None]).squeeze(2)
        logps.append((logp * mask).sum(1))
        del logits
    return torch.cat(logps), torch.cat(hits)


def load_inputs(args):
    tok = PreTrainedTokenizerFast.from_pretrained(args.tokenizer)
    return tok, load_jsonl(args.docs), load_jsonl(args.queries)
