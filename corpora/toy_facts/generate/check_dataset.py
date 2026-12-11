"""Verify a generated dataset (v2 real facts, v3 with paraphrased copies, v4 with fictional twins and a
validation split) and report a BM25 baseline.

Checks re-derive their answers from document text where possible instead of trusting
the metadata the generator wrote (e.g. "single source" is checked by searching every
document for the fact's statement sentence).

v4 adds checks for the two subsets (every record tagged, real part first and 1:1 with its fictional twins,
3 authors per area in each subset) and for the validation queries (test entities the test set does not use,
no QA documents, the same count per area and subset as the test set, copies k compared with the test set).

Usage: python corpora/toy_facts/generate/check_dataset.py corpora/toy_facts/data/v4
"""
import argparse
import bisect
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root, so `common` and `corpora` import

from common.bm25 import BM25  # noqa: E402
from common.text import tokenize  # noqa: E402
from corpora.toy_facts.generate.spec import (load_areas, load_paraphrases, queries_path,  # noqa: E402
                                             validate_areas, validate_paraphrases)

GEN = Path(__file__).resolve().parent


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


class Report:
    def __init__(self, verbose=False):
        self.n_failed = 0
        self.verbose = verbose

    def check(self, name, problems, warn_only=False):
        if problems and not warn_only:
            self.n_failed += 1
        status = "ok  " if not problems else ("warn" if warn_only else "FAIL")
        print(f"{status}  {name}" + (f" ({len(problems)})" if problems else ""))
        for p in problems if self.verbose else problems[:5]:
            print(f"        {p}")


def readable(path):
    try:
        return path.exists()
    except OSError:  # e.g. another machine's /root/... path: permission denied, not just missing
        return False


def sha_of(path):
    """sha256 of a file, or of a directory's *.json files concatenated in name order (as make_dataset.py records)."""
    path = Path(path)
    data = path.read_bytes() if path.is_file() else b"".join(p.read_bytes() for p in sorted(path.glob("*.json")))
    return hashlib.sha256(data).hexdigest()


def resolve(config, key, fallback):
    """The input the data was generated from. config.json records the generating machine's absolute
    path under `key`; if that isn't readable here, use `fallback`, but only if its hash matches the
    recorded `<key>_sha256`."""
    recorded = Path(config[key])
    if readable(recorded):
        return recorded
    if sha_of(fallback) != config.get(f"{key}_sha256"):
        raise SystemExit(f"{recorded} is not readable and {fallback} does not match {key}_sha256")
    return Path(fallback)


class TextIndex:
    """Which of `texts` contain a string, without scanning every text: all texts are joined with newlines
    (which no sentence contains), so one str.find pass over the join finds every holder."""

    def __init__(self, texts):
        self.n = len(texts)
        self.starts, pos = [], 0
        for t in texts:
            self.starts.append(pos)
            pos += len(t) + 1
        self.big = "\n".join(texts)

    def containing(self, s):
        assert "\n" not in s
        out, i = [], self.big.find(s)
        while i != -1:
            j = bisect.bisect_right(self.starts, i) - 1
            if not out or out[-1] != j:
                out.append(j)
            i = self.big.find(s, i + 1)
        return out

    def any(self, s):
        assert "\n" not in s
        return s in self.big


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data_dir", help="corpora/<name>/data/<ver>")
    p.add_argument("--queries", help="queries file (default: corpora/<name>/<ver>/queries/queries.jsonl)")
    p.add_argument("--val-queries", help="validation queries file (default: val.jsonl next to the queries file; "
                   "only read when config.json says the data has a validation split)")
    p.add_argument("--areas", default=str(GEN / "areas.json"))
    p.add_argument("--paraphrases", default=str(GEN / "paraphrases"),
                   help="used when the path in config.json is not readable on this machine")
    p.add_argument("--fictional-areas", default=str(GEN / "fictional" / "areas.json"),
                   help="v4: used when the path in config.json is not readable on this machine")
    p.add_argument("--fictional-paraphrases", default=str(GEN / "fictional" / "paraphrases"),
                   help="v4: used when the path in config.json is not readable on this machine")
    p.add_argument("--verbose", action="store_true", help="list every problem, not just the first 5")
    args = p.parse_args()
    data = Path(args.data_dir)

    areas = load_areas(args.areas)
    docs = read_jsonl(data / "docs.jsonl")
    queries_file = Path(args.queries or queries_path(data))
    queries = read_jsonl(queries_file)
    facts = read_jsonl(data / "facts.jsonl")
    entities = read_jsonl(data / "entities.jsonl")
    authors = json.loads((data / "authors.json").read_text())
    config = json.loads((data / "config.json").read_text())
    doc_by_id = {d["doc_id"]: d for d in docs}
    fact_by_id = {f["fact_id"]: f for f in facts}
    rep = Report(args.verbose)

    fictional = bool(config.get("fictional_areas"))  # v4
    subsets = ["real", "fictional"] if fictional else [None]
    val = read_jsonl(Path(args.val_queries or queries_file.with_name("val.jsonl"))) if config.get("val") else None

    errors, _ = validate_areas(areas)
    rep.check("areas.json passes mechanical validation", errors)
    if fictional:
        fic_areas = load_areas(resolve(config, "fictional_areas", args.fictional_areas))
        errors, _ = validate_areas(fic_areas)
        rep.check("fictional areas.json passes mechanical validation", errors)

    # v2 data has no paraphrase fields: every fact is told once, in its original wording.
    max_copies = config.get("max_copies", 1)
    for f in facts:
        f.setdefault("n_copies", 1)
        f.setdefault("statements", [f["statement"]])
        f.setdefault("questions", [f["question"]])
    pool = {}
    if max_copies > 1:
        pool = load_paraphrases(resolve(config, "paraphrases", args.paraphrases))
        errors, _ = validate_paraphrases(areas, pool, n_paraphrases=max_copies - 1)
        rep.check("paraphrases pass mechanical validation", errors)
        if fictional:
            fic_pool = load_paraphrases(resolve(config, "fictional_paraphrases", args.fictional_paraphrases))
            errors, _ = validate_paraphrases(fic_areas, fic_pool, n_paraphrases=max_copies - 1)
            rep.check("fictional paraphrases pass mechanical validation", errors)
            # Twin names never equal real names (make_fictional.py checks), so one pool per area holds both.
            pool = {aid: {**pool.get(aid, {}), **fic_pool.get(aid, {})} for aid in set(pool) | set(fic_pool)}

    if fictional:
        problems = []
        for what, rows in (("doc", docs), ("fact", facts), ("entity", entities), ("author", authors),
                           ("query", queries), ("validation query", val or [])):
            problems += [f"{what} {r.get('doc_id', r.get('fact_id', r.get('entity_id', r.get('author_id', r.get('query_id')))))}: "
                         f"subset {r.get('subset')!r}" for r in rows if r.get("subset") not in subsets]
        for what, rows in (("entities", entities), ("facts", facts), ("authors", authors)):
            n = Counter(r.get("subset") for r in rows)
            if n["real"] != n["fictional"]:
                problems.append(f"{what}: {n['real']} real vs {n['fictional']} fictional")
        real_ids = [d["doc_id"] for d in docs if d.get("subset") == "real"]
        fic_ids = [d["doc_id"] for d in docs if d.get("subset") == "fictional"]
        if real_ids and fic_ids and max(real_ids) > min(fic_ids):
            problems.append("real documents do not all come before fictional ones")
        real_names = {e["name"] for e in entities if e.get("subset") == "real"}
        problems += [f"fictional entity {e['name']!r} has a real entity's name" for e in entities
                     if e.get("subset") == "fictional" and e["name"] in real_names]
        # Twins are 1:1: each fictional fact names the real fact it was made from, and each real fact has one
        # twin, with the same QA split and copies k.
        real_by_key = {(f["area_id"], f["entity"], f["relation_id"]): f for f in facts if f.get("subset") == "real"}
        twin_of = Counter()
        for f in facts:
            if f.get("subset") != "fictional":
                continue
            src = f["source"].removeprefix("fictional twin of ")
            aid, _, rest = src.partition("/")
            name, _, rid = rest.rpartition("/")
            real = real_by_key.get((aid, name, rid))
            if real is None or aid != f["area_id"] or rid != f["relation_id"]:
                problems.append(f"{f['fact_id']}: source {f['source']!r} names no real fact of its area and relation")
            elif (real["qa_split"], real["n_copies"]) != (f["qa_split"], f["n_copies"]):
                problems.append(f"{f['fact_id']}: split/k {f['qa_split']}/{f['n_copies']}, its real twin "
                                f"{real['fact_id']} has {real['qa_split']}/{real['n_copies']}")
            twin_of[(aid, name, rid)] += 1
        problems += [f"real fact {k} has {n} twins" for k, n in twin_of.items() if n != 1]
        problems += [f"real fact {k} has no twin" for k in set(real_by_key) - set(twin_of)]
        rep.check("subsets: every record tagged, real documents first, fictional twins 1:1 with real facts "
                  "(same QA split and k)", problems)

    limit = config["context_length"] - 2
    rep.check(f"every document fits the context ({limit} tokens + BOS/EOS)", [
        f"doc {d['doc_id']}: {len(tokenize(d['text']))} tokens" for d in docs if len(tokenize(d["text"])) > limit])

    problems = []
    for e in entities:
        ks = {f["n_copies"] for f in facts if f["entity_id"] == e["entity_id"]}
        if len(ks) != 1 or not 1 <= min(ks) <= max(ks) <= max_copies:
            problems.append(f"{e['entity_id']}: copies {sorted(ks)}, expected one k in 1..{max_copies}")
    for f in facts:
        p = pool.get(f["area_id"], {}).get(f["entity"], {}).get(f["relation_id"], {})
        for kind, used, original in (("statements", f["statements"], f["statement"]),
                                     ("questions", f["questions"], f["question"])):
            if len(used) != f["n_copies"] or used[0] != original or not set(used[1:]) <= set(p.get(kind, [])):
                problems.append(f"{f['fact_id']}: {kind} are not the original plus {f['n_copies'] - 1} from the pool")
    rep.check("every entity is told k times (same k for its facts), original wording first", problems)

    statement_docs = [d for d in docs if d["doc_type"] == "statement"]
    statement_index = TextIndex([d["text"] for d in statement_docs])
    all_index = TextIndex([d["text"] for d in docs])
    qa_texts = Counter(d["text"] for d in docs if d["doc_type"] == "qa")
    problems = []
    for f in facts:
        holders = [[statement_docs[i]["doc_id"] for i in statement_index.containing(s)] for s in f["statements"]]
        if any(len(h) != 1 for h in holders) or [h[0] for h in holders] != f["statement_doc_ids"]:
            problems.append(f"{f['fact_id']}: wordings found in docs {holders}, recorded {f['statement_doc_ids']}")
        elif len({doc_by_id[i].get("copy", 0) for i in f["statement_doc_ids"]}) != f["n_copies"]:
            problems.append(f"{f['fact_id']}: two wordings share a copy")
    rep.check("each wording of a fact appears in exactly one document, one per copy", problems)

    problems = []
    for f in facts:
        p = pool.get(f["area_id"], {}).get(f["entity"], {}).get(f["relation_id"], {})
        for s in set(p.get("statements", [])) - set(f["statements"]):
            problems += [f"{f['fact_id']}: unused paraphrase in doc {docs[i]['doc_id']}: {s!r}"
                         for i in all_index.containing(s)]
    rep.check("paraphrases not drawn for a fact appear nowhere", problems)

    problems = []
    for f in facts:
        p = pool.get(f["area_id"], {}).get(f["entity"], {}).get(f["relation_id"], {})
        if f["qa_split"] == "train":
            counts = [qa_texts[f"Question: {q} Answer: {f['answer']}."] for q in f["questions"]]
            if counts != [1] * f["n_copies"] or len(f["qa_doc_ids"]) != f["n_copies"]:
                problems.append(f"{f['fact_id']} (train): QA docs per wording {counts}, expected 1 each")
        elif f["qa_doc_ids"] or any(all_index.any(q) for q in [f["question"]] + p.get("questions", [])):
            problems.append(f"{f['fact_id']} (test): one of its question wordings appears in training data")
    rep.check("train entities have one QA doc per question wording, test entities have none", problems)

    def check_query_rows(rows, name):
        """Problems shared by test and validation queries; returns (problems, {fact_id: [forms]})."""
        problems, forms = [], defaultdict(list)
        for q in rows:
            forms[q["fact_id"]].append(q["form"])
            f = fact_by_id[q["fact_id"]]
            if f["qa_split"] != "test":
                problems.append(f"{name} {q['query_id']}: fact is from a train entity")
            if q.get("subset") != f.get("subset"):
                problems.append(f"{name} {q['query_id']}: subset {q.get('subset')!r}, fact has {f.get('subset')!r}")
            if q["form"] == "cloze":
                if f"{q['prompt']} {q['answer']}." not in doc_by_id[q["source_doc_ids"][0]]["text"]:
                    problems.append(f"{name} {q['query_id']}: prompt + answer not found in its source document")
            elif all_index.any(q["prompt"]):
                problems.append(f"{name} {q['query_id']}: question prompt appears verbatim in training data")
        problems += [f"{fid}: forms {v}" for fid, v in forms.items() if sorted(v) != ["cloze", "question"]]
        return problems, forms

    problems, forms = check_query_rows(queries, "query")
    expected = config["n_query_facts"] * len(subsets)
    if len(forms) != expected:
        problems.append(f"{len(forms)} query facts, expected {expected}")
    n_by_subset = Counter(fact_by_id[fid].get("subset") for fid in forms)
    problems += [f"subset {s}: {n_by_subset[s]} query facts, expected {config['n_query_facts']}"
                 for s in subsets if n_by_subset[s] != config["n_query_facts"]]
    rep.check("queries: test entities only, cloze + question per fact, cloze matches its source", problems)

    def per_area(fact_ids):
        return Counter((fact_by_id[fid].get("subset"), fact_by_id[fid]["area_id"]) for fid in fact_ids)

    def k_hist(fact_ids, subset):
        return dict(sorted(Counter(fact_by_id[fid]["n_copies"] for fid in fact_ids
                                   if fact_by_id[fid].get("subset") == subset).items()))

    if val is not None:
        problems, val_forms = check_query_rows(val, "validation query")
        test_entities = {fact_by_id[fid]["entity_id"] for fid in forms}
        problems += [f"{fid}: also a test query fact" for fid in val_forms if fid in forms]
        problems += [f"{fid}: shares entity {fact_by_id[fid]['entity_id']} with the test set" for fid in val_forms
                     if fact_by_id[fid]["entity_id"] in test_entities]
        per_entity = Counter(fact_by_id[fid]["entity_id"] for fid in val_forms)
        problems += [f"entity {e}: {n} validation facts" for e, n in per_entity.items() if n > 1]
        test_n, val_n = per_area(forms), per_area(val_forms)
        problems += [f"{s or 'all'}/{a}: {val_n[(s, a)]} validation facts, {test_n[(s, a)]} test facts"
                     for s, a in sorted(set(test_n) | set(val_n), key=str) if val_n[(s, a)] != test_n[(s, a)]]
        flagged = {f["fact_id"] for f in facts if f.get("is_val")}
        if flagged != set(val_forms):
            problems.append(f"facts.jsonl flags {len(flagged)} facts is_val, val.jsonl has {len(val_forms)}")
        rep.check("validation: unused test entities, no QA docs, cloze + question per fact, "
                  "same count per area and subset as the test set", problems)

    problems = []
    entity_author = {e["entity_id"]: e["author_id"] for e in entities}
    per_area_authors = Counter((a.get("subset"), a["area_id"]) for a in authors)
    problems += [f"{s or 'all'}/{aid}: {n} authors" for (s, aid), n in per_area_authors.items() if n != 3]
    problems += [f"doc {d['doc_id']}: author is not the entity's expert" for d in docs
                 if d["author_id"] != entity_author[d["entity_id"]]]
    rep.check("authors: 3 per area" + (" and subset" if fictional else "") +
              ", every document written by its entity's expert", problems)

    # Real facts can overlap across documents (e.g. a city named inside another entity's sentence).
    # An inverted index narrows each fact to the documents holding every token of its entity and answer.
    doc_tokens = [tokenize(d["text"]) for d in docs]
    holders = defaultdict(set)
    for i, toks in enumerate(doc_tokens):
        for t in toks:
            holders[t].add(i)

    def has(tokens, needle_tokens):
        n = needle_tokens
        return any(tokens[i:i + len(n)] == n for i in range(len(tokens) - len(n) + 1))

    leaks = []
    for f in facts:
        own = set(f["statement_doc_ids"] + f["qa_doc_ids"])
        ent, ans = tokenize(f["entity"]), tokenize(f["answer"])
        cands = set.intersection(*(holders.get(t, set()) for t in ent + ans))
        for i in sorted(cands):
            d = docs[i]
            if d["doc_id"] not in own and has(doc_tokens[i], ent) and has(doc_tokens[i], ans):
                leaks.append(f"{f['fact_id']} ({f['entity']} -> {f['answer']}) also in doc {d['doc_id']}: {d['text'][:90]}")
    rep.check("no other document mentions both a fact's entity and its answer", leaks, warn_only=True)

    n_url = sum(f["source"].startswith("http") for f in facts)
    print(f"info  sources: {n_url} of {len(facts)} facts cite a URL, the rest 'knowledge' or a fictional twin")
    for s in subsets:
        tag = f" [{s}]" if s else ""
        print(f"info  entities by copies k{tag}: "
              f"{dict(sorted(Counter(e.get('n_copies', 1) for e in entities if e.get('subset') == s).items()))}, "
              f"query facts by k: {k_hist(forms, s)}" + (f", validation facts by k: {k_hist(val_forms, s)}"
                                                         if val is not None else ""))

    print("\nBM25 baseline (top-1 = best-ranked document is the source; ties count in BM25's favour)")
    bm25 = BM25([d["text"] for d in docs])
    idx = {d["doc_id"]: i for i, d in enumerate(docs)}
    rows = defaultdict(lambda: defaultdict(list))
    splits = [("test", queries)] + ([("val", val)] if val is not None else [])
    for split, qs in splits:
        for q in qs:
            key = q["form"] if not fictional and split == "test" else f"{split} {q.get('subset', '')} {q['form']}"
            for mode, text in (("prompt", q["prompt"]), ("prompt+answer", f"{q['prompt']} {q['answer']}")):
                s = bm25.scores(text)
                best_src = max(s[idx[i]] for i in q["source_doc_ids"])
                rank = 1 + sum(x > best_src for x in s)
                rows[key][f"{mode}:top1"].append(rank == 1)
                rows[key][f"{mode}:mrr"].append(1 / rank)
                top = max(range(len(docs)), key=lambda i: s[i])
                rows[key][f"{mode}:top_is_qa"].append(docs[top]["doc_type"] == "qa" and rank > 1)
    mean = lambda xs: sum(xs) / len(xs)
    width = max(len(k) for k in rows)
    for key, row in rows.items():
        cells = [f"top1 {mean(row[f'{m}:top1']):.2f} mrr {mean(row[f'{m}:mrr']):.2f} top-is-other-QA {mean(row[f'{m}:top_is_qa']):.2f}"
                 for m in ("prompt", "prompt+answer")]
        print(f"  {key:{max(width, 8)}s} n={len(row['prompt:top1']):3d} | {cells[0]} | {cells[1]}")

    print("\nExamples")
    for s in subsets:
        for t in ("statement", "qa"):
            d = next(d for d in docs if d["doc_type"] == t and d.get("subset") == s)
            print(f"  [{t}{' ' + s if s else ''}] {d['doc_id']}: {d['text']}")
        for split, qs in splits:
            for form in ("cloze", "question"):
                q = next(q for q in qs if q["form"] == form and q.get("subset") == s)
                label = f"{form} {split if fictional else ''}".strip() + (f" {s}" if s else "")
                print(f"  [{label} query] {q['prompt']!r} -> {q['answer']!r}")

    print(f"\n{rep.n_failed} check(s) failed" if rep.n_failed else "\nall checks passed")
    sys.exit(1 if rep.n_failed else 0)


if __name__ == "__main__":
    main()
