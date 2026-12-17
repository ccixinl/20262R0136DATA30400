"""Shared helpers: seeds, data loading, text building, metrics and file I/O."""
import csv
import json
import random
import re
from pathlib import Path

import numpy as np

SEED = 42
# Encoder start: bert-base-uncased (BookCorpus + Wikipedia) trained on ~500K MS MARCO (query, passage) pairs,
# both documented, no Amazon data. e5-*-v2 may not be used (training data undocumented, course ruling).
DEFAULT_ENCODER = "sentence-transformers/msmarco-bert-base-dot-v5"


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- text

_VIDEO = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_TAGS = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def clean_text(t):
    if not t:
        return ""
    if isinstance(t, (list, tuple)):
        t = " ".join(str(x) for x in t)
    t = _VIDEO.sub(" ", str(t))
    t = _TAGS.sub(" ", t)
    return _SPACE.sub(" ", t).strip()


def truncate_words(t, n=None):
    return " ".join(t.split()[:n]) if n else t


def doc_text(item, title_repeat=1, max_words=None):
    """Product metadata -> one string (title, store, features, description)."""
    parts = [clean_text(item.get("title"))] * title_repeat
    store = clean_text(item.get("store"))
    if store:
        parts.append(f"Store: {store}")
    for key in ("features", "description"):
        v = clean_text(item.get(key))
        if v:
            parts.append(v)
    return truncate_words(" . ".join(p for p in parts if p), max_words)


_BOILERPLATE = re.compile(
    r"(satisf|guarantee|money.?back|risk.?free|refund|customer service|after.?sales|contact us|feel free|"
    r"any (questions|problems)|perfect gift|great gift|ideal gift|100%)", re.I)
_SEGMENT = re.compile(r"(?<=[.!?;])\s+")


def _drop_boilerplate(text, max_segment_words=40):
    """Drop short segments (split at . ! ? ;) that are sales boilerplate."""
    keep = [s for s in _SEGMENT.split(text)
            if not (_BOILERPLATE.search(s) and len(s.split()) <= max_segment_words)]
    return " ".join(keep)


def doc_text_clean(item, max_words=128, title_words=40, feat_words=70, desc_words=40, ngram=4):
    """Product text for a fixed word budget, with less waste than doc_text():

    1. sales boilerplate segments are removed from features / description;
    2. phrases of >= `ngram` words that already appeared earlier (title -> features
       -> description) are removed, e.g. a description that repeats the features;
    3. each field gets its own budget (title, features, description), and the
       words left over go to the rest of the features, then the description, so
       the description is not cut off just because the features are long.
    """
    fields = [clean_text(item.get("title")).split(),
              _drop_boilerplate(clean_text(item.get("features"))).split(),
              _drop_boilerplate(clean_text(item.get("description"))).split()]
    seen, kept = set(), []
    for words in fields:
        low = [w.lower().strip(".,;:!?()[]\"'") for w in words]
        drop = np.zeros(len(words), dtype=bool)
        for i in range(len(words) - ngram + 1):
            g = tuple(low[i:i + ngram])
            if g in seen:  # repeated phrase (earlier in this field or in an earlier field)
                drop[i:i + ngram] = True
            else:
                seen.add(g)
        kept.append([w for w, d in zip(words, drop) if not d])
    title, feats, desc = kept
    store = clean_text(item.get("store"))
    head = title[:title_words] + (["Store:", *store.split()] if store else [])
    budget = max(max_words - len(head), 0)
    f, dsc = feats[:feat_words], desc[:desc_words]
    left = budget - len(f) - len(dsc)
    if left > 0:  # unused budget: more features, then more description
        extra_f = feats[len(f):len(f) + left]
        f += extra_f
        dsc += desc[len(dsc):len(dsc) + left - len(extra_f)]
    else:  # over budget (e.g. very long title): shorten features first
        f = f[:max(budget - len(dsc), 0)]
        dsc = dsc[:max(budget - len(f), 0)]
    parts = [" ".join(title[:title_words])] + ([f"Store: {store}"] if store else []) + [" ".join(f), " ".join(dsc)]
    return " . ".join(p for p in parts if p)


def shared_budget(lengths, budget):
    """Words per review when the reviews share one budget: short reviews keep all words,
    the rest is split evenly among the longer ones (water filling)."""
    lengths = list(lengths)
    if sum(lengths) <= budget:
        return lengths
    lo, hi = 0, max(lengths)
    while lo < hi:  # largest cap c with sum(min(l, c)) <= budget
        c = (lo + hi + 1) // 2
        if sum(min(l, c) for l in lengths) <= budget:
            lo = c
        else:
            hi = c - 1
    out = [min(l, lo) for l in lengths]
    spare = budget - sum(out)
    for i in sorted(range(len(out)), key=lambda i: -lengths[i]):  # leftover words to the longest reviews
        if spare <= 0:
            break
        if lengths[i] > out[i]:
            out[i] += 1
            spare -= 1
    return out


def review_texts(query, max_words=None):
    """All reviews of one instance (verified or not, every review is kept)."""
    return [truncate_words(clean_text(r.get("text")), max_words) for r in query["reviews"]]


def query_text(query, max_words_per_review=None, sep=" | "):
    return sep.join(review_texts(query, max_words_per_review))


# ---------------------------------------------------------------- data

def _split_path(p):
    return [x.strip() for x in p.split(">") if x.strip()]


def _prefix(p, k, depth):
    """Category name at level k; shorter paths repeat their leaf."""
    parts = _split_path(p)
    parts = parts + [parts[-1]] * (depth - len(parts))
    return " > ".join(parts[:k + 1])


class Data:
    """Catalog + labeled (train_gold) + test queries.

    The 20,000 labeled instances are split once into train / val with seed 42.
    Stages compute candidates for all labeled instances in their original order
    ("labeled") and for "test"; train/val are views by position.
    """

    def __init__(self, data_dir="project_release", val_ratio=0.1, full_train=False, seed=SEED):
        d = Path(data_dir)
        self.catalog = load_json(d / "catalog.json")
        self.item_ids = [c["item_id"] for c in self.catalog]
        self.item2idx = {iid: i for i, iid in enumerate(self.item_ids)}
        self.labeled = load_json(d / "train_gold.json")
        self.test = load_json(d / "test_queries.json")

        perm = np.random.RandomState(seed).permutation(len(self.labeled))
        n_val = int(round(len(self.labeled) * val_ratio))
        self.val_pos = np.sort(perm[:n_val])
        self.train_pos = np.arange(len(self.labeled)) if full_train else np.sort(perm[n_val:])
        self.labeled_gold = np.array([self.item2idx[q["item_id"]] for q in self.labeled], dtype=np.int64)

        # Category taxonomy (auxiliary training signal): one label per level, last level = leaf.
        tax_path = d / "category_taxonomy.txt"
        paths = [l.strip() for l in open(tax_path, encoding="utf-8") if l.strip()] if tax_path.exists() else []
        paths += [q["category_path"] for q in self.labeled]
        self.depth = max(len(_split_path(p)) for p in paths)
        names = [sorted({_prefix(p, k, self.depth) for p in paths}) for k in range(self.depth)]
        index = [{n: i for i, n in enumerate(level)} for level in names]
        self.level_sizes = [len(level) for level in names]
        self.labeled_cat = np.array([[index[k][_prefix(q["category_path"], k, self.depth)]
                                      for k in range(self.depth)] for q in self.labeled], dtype=np.int64)

    def pos(self, split):
        return {"train": self.train_pos, "val": self.val_pos}[split]

    def queries(self, split):
        if split == "test":
            return self.test
        if split == "labeled":
            return self.labeled
        return [self.labeled[i] for i in self.pos(split)]

    def query_ids(self, split):
        return [q["query_id"] for q in self.queries(split)]

    def gold(self, split):
        return self.labeled_gold if split == "labeled" else self.labeled_gold[self.pos(split)]

    def cat(self, split):
        return self.labeled_cat if split == "labeled" else self.labeled_cat[self.pos(split)]


# ---------------------------------------------------------------- metrics

def gold_rank(ranked, gold):
    """0-based rank of the gold item in each row, -1 if absent."""
    hit = ranked == gold[:, None]
    return np.where(hit.any(1), hit.argmax(1), -1)


def recall_at(ranked, gold, ks=(1, 10, 50, 100, 200)):
    out = {}
    for k in ks:
        if k <= ranked.shape[1]:
            out[f"R@{k}"] = round(float((ranked[:, :k] == gold[:, None]).any(1).mean()), 4)
    return out


# ---------------------------------------------------------------- I/O

def save_cands(path, idx, scores):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, idx=idx.astype(np.int32), scores=scores.astype(np.float32))


def load_cands(path):
    z = np.load(path)
    return z["idx"].astype(np.int64), z["scores"]


def split_cands(data, labeled_arr, split):
    return labeled_arr[data.pos(split)]


def update_results(out_dir, name, metrics):
    p = Path(out_dir) / "results.json"
    res = load_json(p) if p.exists() else {}
    res[name] = metrics
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[val] {name}: {metrics}")


def write_submission(path, query_ids, ranked, item_ids, k=10, backup=None):
    """CSV: query_id,item_id_1..item_id_10 (10 distinct ids, best first)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, k + 1)])
        for row_i, (qid, row) in enumerate(zip(query_ids, ranked)):
            chosen = []
            pools = [row] + ([backup[row_i]] if backup is not None else []) + [range(len(item_ids))]
            for pool in pools:
                for j in pool:
                    j = int(j)
                    if j >= 0 and j not in chosen:
                        chosen.append(j)
                    if len(chosen) == k:
                        break
                if len(chosen) == k:
                    break
            w.writerow([qid] + [item_ids[j] for j in chosen])
    print(f"Saved submission -> {path}")
