"""
Download Amazon ESCI dataset, filter to fashion products, and prepare for training/evaluation.

Amazon ESCI (amazon-science/esci-data) contains ~1.8M English query-product pairs with
graded relevance labels: E (Exact), S (Substitute), C (Complement), I (Irrelevant).

Fashion filter: product_type values mapping to clothing, shoes, accessories.

Label mapping to CoSENT scores:
  E (Exact)      → 1.00   (directly answers the query)
  S (Substitute) → 0.67   (similar but not ideal)
  C (Complement) → 0.33   (related but not what was searched)
  I (Irrelevant) → 0.00   (wrong)

Output: train_fashion_esci.jsonl, val_fashion_esci.jsonl (90/10 split by query_id)
Format: {"query": "...", "product": "...", "score": 0.0-1.0}

Usage:
    python fine-tuning/data_prep/esci_data_prep.py
    python fine-tuning/data_prep/esci_data_prep.py --max-rows 100000 --output-dir /path/to/dir
    python fine-tuning/data_prep/esci_data_prep.py --source hf   # HuggingFace (default)
    python fine-tuning/data_prep/esci_data_prep.py --source local --data-dir /path/to/esci
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR

LABEL_SCORES = {
    # Single-letter format (original ESCI)
    "E": 1.00,
    "S": 0.67,
    "C": 0.33,
    "I": 0.00,
    # Full-word format (tasksource/esci)
    "EXACT": 1.00,
    "SUBSTITUTE": 0.67,
    "COMPLEMENT": 0.33,
    "IRRELEVANT": 0.00,
}

# Fashion keywords to match in query text (lowercase, word-boundary matched)
# tasksource/esci has no product_type, so we filter by query keywords
FASHION_KEYWORDS = {
    # Tops
    "shirt",
    "t-shirt",
    "tshirt",
    "blouse",
    "top",
    "tank top",
    "polo",
    "sweatshirt",
    "hoodie",
    "sweater",
    "cardigan",
    "pullover",
    "tunic",
    # Bottoms
    "pants",
    "jeans",
    "trousers",
    "shorts",
    "skirt",
    "leggings",
    "joggers",
    # Dresses & Jumpsuits
    "dress",
    "gown",
    "jumpsuit",
    "romper",
    # Outerwear
    "jacket",
    "coat",
    "blazer",
    "vest",
    "parka",
    "windbreaker",
    "raincoat",
    # Shoes
    "shoes",
    "sneakers",
    "boots",
    "sandals",
    "heels",
    "flats",
    "loafers",
    "oxfords",
    "slippers",
    "mules",
    "pumps",
    "wedges",
    "clogs",
    # Accessories
    "handbag",
    "purse",
    "wallet",
    "belt",
    "scarf",
    "hat",
    "cap",
    "gloves",
    "sunglasses",
    "jewelry",
    "necklace",
    "earrings",
    "bracelet",
    "ring",
    # Underwear & Swimwear
    "bra",
    "underwear",
    "socks",
    "tights",
    "swimwear",
    "bikini",
    # Generic fashion
    "clothing",
    "apparel",
    "outfit",
}

# Electronics keywords to match in query text (lowercase, word-boundary matched)
# Deliberately excludes: "tv" (too short), "cable" (cable knit overlap),
# "smart" (too broad), "screen" (sunscreen overlap), "pc" (too short)
ELECTRONICS_KEYWORDS = {
    # Computers & Peripherals
    "laptop",
    "computer",
    "desktop",
    "chromebook",
    "keyboard",
    "mouse",
    "monitor",
    "webcam",
    "microphone",
    # Mobile & Wearables
    "phone",
    "smartphone",
    "tablet",
    "ipad",
    "kindle",
    "smartwatch",
    # Audio / Video
    "headphones",
    "earbuds",
    "earbud",
    "earphone",
    "headset",
    "speaker",
    "soundbar",
    "television",
    "projector",
    "camera",
    # Networking / Storage / Accessories
    "router",
    "charger",
    "printer",
    "scanner",
    # Gaming
    "gaming",
    "controller",
    "playstation",
    "xbox",
    "nintendo",
}

# Home & Kitchen keywords to match in query text (lowercase, word-boundary matched)
# Deliberately excludes: "fan" (too broad, overlaps ceiling/desk/hand fan senses
# ambiguously), "bag" (too broad; "trash bag"/"storage bag" would over-match),
# "clock" (too broad, overlaps "alarm clock" fine but bare "clock" is thin signal)
HOME_KEYWORDS = {
    # Kitchen appliances & cookware
    "blender",
    "toaster",
    "microwave",
    "cookware",
    "skillet",
    "saucepan",
    "cutlery",
    "dinnerware",
    "glassware",
    "kettle",
    "mixer",
    "grill",
    "griddle",
    "crockpot",
    "cookbook",
    # Bed & Bath
    "bedding",
    "mattress",
    "pillow",
    "blanket",
    "comforter",
    "duvet",
    "sheets",
    "towel",
    "bath mat",
    "shower curtain",
    # Furniture & Storage
    "furniture",
    "sofa",
    "couch",
    "recliner",
    "bookshelf",
    "nightstand",
    "wardrobe",
    "storage bin",
    "ottoman",
    # Decor & Cleaning
    "curtains",
    "rug",
    "candle",
    "vacuum",
    "mop",
    "broom",
    "lamp",
    "trash can",
    # Generic home
    "kitchenware",
    "tableware",
    "cookware set",
}

# Sports & Outdoors keywords to match in query text (lowercase, word-boundary matched)
# Deliberately excludes: "helmet" (too broad across bike/ski/football senses,
# still unambiguous vs. other verticals so kept), "watch" (overlaps smartwatch)
SPORTS_KEYWORDS = {
    # Fitness equipment
    "dumbbell",
    "dumbbells",
    "treadmill",
    "elliptical",
    "kettlebell",
    "barbell",
    "resistance band",
    "jump rope",
    "yoga mat",
    "exercise bike",
    "weights",
    "gym bag",
    # Outdoor / camping
    "tent",
    "sleeping bag",
    "backpack",
    "hiking",
    "camping",
    "hammock",
    "cooler",
    # Water sports
    "kayak",
    "paddleboard",
    "surfboard",
    "wetsuit",
    "snorkel",
    "swim goggles",
    # Cycling
    "bicycle",
    "bike",
    "helmet",
    # Team / racquet / outdoor sports
    "basketball",
    "football",
    "soccer",
    "baseball",
    "tennis racket",
    "golf clubs",
    "skateboard",
    "cleats",
    "shin guards",
    "snowboard",
    "jersey",
}

# Registry mapping vertical name → keyword set
VERTICAL_KEYWORDS: dict[str, set] = {
    "fashion": FASHION_KEYWORDS,
    "electronics": ELECTRONICS_KEYWORDS,
    "home": HOME_KEYWORDS,
    "sports": SPORTS_KEYWORDS,
}

# Standard ESCI gain values for nDCG evaluation (used by eval_esci.py)
ESCI_EVAL_GAINS = {
    "E": 3,
    "S": 2,
    "C": 1,
    "I": 0,
    "EXACT": 3,
    "SUBSTITUTE": 2,
    "COMPLEMENT": 1,
    "IRRELEVANT": 0,
}

MAX_PRODUCT_CHARS = 800
TRAIN_RATIO = 0.9
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


def build_product_text(row: dict) -> str:
    """Construct product text from title + bullets + description, truncated."""
    parts = []
    title = (row.get("product_title") or "").strip()
    if title:
        parts.append(title)

    bullets = row.get("product_bullet_point") or ""
    if bullets:
        # bullets are newline-separated; take first 3
        bullet_list = [b.strip() for b in bullets.split("\n") if b.strip()][:3]
        parts.extend(bullet_list)

    desc = (row.get("product_description") or "").strip()
    if desc:
        parts.append(desc)

    text = ". ".join(parts)
    return text[:MAX_PRODUCT_CHARS]


def is_vertical(row: dict, keywords: set) -> bool:
    """Return True if the QUERY contains a vertical keyword as a whole word.

    Filtering on the query ensures we only train on genuine search scenarios
    for that vertical. Word-level matching avoids false positives like 'top'
    matching 'laptop', 'belt' matching 'seat belt', 'mouse' matching 'mouse pad'
    belonging to a different vertical.
    """
    query = (row.get("query") or "").lower()
    qwords = query.split()
    word_set = set(qwords)
    # Single-word match
    if word_set & keywords:
        return True
    # Bigram match for two-word keywords (e.g. "tank top", "flash drive")
    for i in range(len(qwords) - 1):
        if f"{qwords[i]} {qwords[i+1]}" in keywords:
            return True
    return False


def is_fashion(row: dict) -> bool:
    """Backward-compatible wrapper for is_vertical with FASHION_KEYWORDS."""
    return is_vertical(row, FASHION_KEYWORDS)


def load_from_huggingface(max_rows: int | None, *, revision: str | None = None) -> list[dict]:
    """Load ESCI from HuggingFace datasets."""
    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "ERROR: 'datasets' package not installed. Run: pip install datasets",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Loading ESCI from HuggingFace (tasksource/esci-data)...")
    print("  (First run downloads ~2GB — will be cached locally after)")

    # Try the tasksource mirror first (has product metadata joined)
    # tasksource/esci: has query, product_title, description, bullet_point, esci_label (full words)
    try:
        ds = load_dataset("tasksource/esci", split="train", revision=revision)
        print(f"  Loaded {len(ds)} rows from tasksource/esci")
        rows = list(ds)
    except Exception as e:
        if revision is not None:
            raise
        print(f"  tasksource/esci failed ({e}), trying smangrul/amazon_esci...")
        ds = load_dataset("smangrul/amazon_esci", split="train")
        print(f"  Loaded {len(ds)} rows from smangrul/amazon_esci")
        rows = list(ds)

    if max_rows:
        random.shuffle(rows)
        rows = rows[:max_rows]

    return rows


def load_from_local(data_dir: str, max_rows: int | None) -> list[dict]:
    """Load ESCI from local parquet/csv files (amazon-science/esci-data layout)."""
    import pandas as pd

    data_path = Path(data_dir)
    examples_path = data_path / "shopping_queries_dataset_examples.parquet"
    products_path = data_path / "shopping_queries_dataset_products.parquet"

    if not examples_path.exists():
        examples_path = data_path / "shopping_queries_dataset_examples.csv"
    if not products_path.exists():
        products_path = data_path / "shopping_queries_dataset_products.csv"

    print(f"Loading examples from {examples_path}...")
    examples = (
        pd.read_parquet(examples_path)
        if str(examples_path).endswith(".parquet")
        else pd.read_csv(examples_path)
    )
    print(f"  {len(examples)} examples")

    print(f"Loading products from {products_path}...")
    products = (
        pd.read_parquet(products_path)
        if str(products_path).endswith(".parquet")
        else pd.read_csv(products_path)
    )
    print(f"  {len(products)} products")

    print("Joining...")
    merged = examples.merge(products, on="product_id", how="left")
    rows = merged.to_dict("records")
    print(f"  {len(rows)} joined rows")

    if max_rows:
        random.shuffle(rows)
        rows = rows[:max_rows]

    return rows


def process_rows(rows: list[dict], vertical: str = "fashion") -> tuple[dict, dict, dict]:
    """Filter rows to the given vertical and build a loss-agnostic intermediate representation.

    Returns (pairs_by_query, product_corpus, stats).
    pairs_by_query: {query_id: [{query, product, product_id, score, label}]}
        Contains all fields needed by both CoSENT (score) and triplet (label) writers.
    product_corpus: {product_id: product_text}  (all unique products seen)
    """
    keywords = VERTICAL_KEYWORDS.get(vertical)
    if keywords is None:
        raise ValueError(
            f"Unknown vertical '{vertical}'. Available: {sorted(VERTICAL_KEYWORDS)}"
        )

    stats = defaultdict(int)
    pairs_by_query: dict[str, list[dict]] = defaultdict(list)
    product_corpus: dict[str, str] = {}

    for row in rows:
        stats["total"] += 1

        # Filter to English/US locale
        locale = (
            (row.get("product_locale") or row.get("query_locale") or "us")
            .lower()
            .strip()
        )
        if locale not in ("us", "en", "en_us", "english"):
            stats["skip_locale"] += 1
            continue

        # Filter to the target vertical by query keyword matching
        if not is_vertical(row, keywords):
            stats[f"skip_not_{vertical}"] += 1
            continue

        # Get label
        label = (row.get("esci_label") or row.get("relevance") or "").upper().strip()
        if label not in LABEL_SCORES:
            stats["skip_bad_label"] += 1
            continue

        # Build query and product text
        query = (row.get("query") or "").strip()
        product_text = build_product_text(row)

        if not query or not product_text or len(product_text) < 10:
            stats["skip_empty"] += 1
            continue

        score = LABEL_SCORES[label]
        query_id = str(row.get("query_id") or row.get("query") or query)
        product_id = str(
            row.get("product_id")
            or row.get("asin")
            or f"pid_{hash(product_text) % 10**12}"
        )

        # Track product corpus
        product_corpus[product_id] = product_text

        pairs_by_query[query_id].append(
            {
                "query": query,
                "product": product_text,
                "product_id": product_id,
                "score": score,
                "label": label,
            }
        )
        stats[f"label_{label}"] += 1
        stats["kept"] += 1

    return pairs_by_query, product_corpus, stats


def _split_query_ids(
    pairs_by_query: dict, train_ratio: float = TRAIN_RATIO
) -> tuple[set, set]:
    """Split query IDs into train/val sets, deterministically."""
    query_ids = list(pairs_by_query.keys())
    random.shuffle(query_ids)
    n_train = int(len(query_ids) * train_ratio)
    return set(query_ids[:n_train]), set(query_ids[n_train:])


def write_cosent(
    pairs_by_query: dict, train_ids: set, output_dir: Path, vertical: str = "fashion"
) -> tuple[int, int]:
    """Write graded-pair train/val JSONL: {query, product, score}.

    Used by CoSENT and AnglE losses.
    """
    train_path = output_dir / f"train_{vertical}_esci_cosent.jsonl"
    val_path = output_dir / f"val_{vertical}_esci_cosent.jsonl"

    n_train = n_val = 0
    with open(train_path, "w") as ft, open(val_path, "w") as fv:
        for qid, pairs in pairs_by_query.items():
            f = ft if qid in train_ids else fv
            for p in pairs:
                row = {
                    "query": p["query"],
                    "product": p["product"],
                    "score": p["score"],
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if qid in train_ids:
                    n_train += 1
                else:
                    n_val += 1

    # Write legacy filenames for fashion backward compat
    if vertical == "fashion":
        _copy_if_different(train_path, output_dir / "train_fashion_esci.jsonl")
        _copy_if_different(val_path, output_dir / "val_fashion_esci.jsonl")

    print(f"  CoSENT: {train_path.name} ({n_train}), {val_path.name} ({n_val})")
    return n_train, n_val


def write_triplet(
    pairs_by_query: dict, train_ids: set, output_dir: Path, vertical: str = "fashion"
) -> tuple[int, int]:
    """Write triplet-format train/val JSONL: {query, positive, negative}.

    Used by MNRL and CachedMNRL losses.
    For each query, pairs an E/S product (positive) with an I/C product (negative).
    If no negative label exists for a query, samples a random product from another query.
    """
    # Collect all products for random negative fallback
    all_products = [p["product"] for pairs in pairs_by_query.values() for p in pairs]

    train_path = output_dir / f"train_{vertical}_esci_mnrl.jsonl"
    val_path = output_dir / f"val_{vertical}_esci_mnrl.jsonl"

    n_train = n_val = 0
    with open(train_path, "w") as ft, open(val_path, "w") as fv:
        for qid, pairs in pairs_by_query.items():
            f = ft if qid in train_ids else fv
            is_train = qid in train_ids

            # Partition by relevance: positives (E, S) and negatives (I, then C)
            positives = [p for p in pairs if p["score"] >= 0.67]  # E or S
            negatives_hard = [p for p in pairs if p["score"] == 0.0]  # I
            negatives_soft = [p for p in pairs if p["score"] == 0.33]  # C
            neg_pool = negatives_hard or negatives_soft

            if not positives:
                continue

            for pos in positives:
                if neg_pool:
                    neg = random.choice(neg_pool)
                    neg_text = neg["product"]
                else:
                    # Random product from another query
                    neg_text = random.choice(all_products)

                row = {
                    "query": pos["query"],
                    "positive": pos["product"],
                    "negative": neg_text,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if is_train:
                    n_train += 1
                else:
                    n_val += 1

    print(f"  Triplet: {train_path.name} ({n_train}), {val_path.name} ({n_val})")
    return n_train, n_val


def write_corpus(product_corpus: dict, output_dir: Path, vertical: str = "fashion") -> None:
    """Write the full ESCI vertical product corpus as a retrieval pool JSON."""
    corpus_path = output_dir / f"esci_{vertical}_corpus.json"
    with open(corpus_path, "w", encoding="utf-8") as f:
        json.dump(product_corpus, f, ensure_ascii=False, indent=2)
    print(f"  Corpus: {corpus_path.name} ({len(product_corpus):,} products)")


def write_eval_queries(
    pairs_by_query: dict, val_ids: set, output_dir: Path, vertical: str = "fashion"
) -> None:
    """Write evaluation queries with graded product relevance for eval_esci.py.

    Output: [{query, query_id, graded_products: [{product_id, product_text, label, gain}]}]
    gain uses standard ESCI eval gains: E=3, S=2, C=1, I=0.
    """
    eval_queries = []
    for qid in sorted(val_ids):
        pairs = pairs_by_query.get(qid, [])
        if not pairs:
            continue
        query_text = pairs[0]["query"]
        graded_products = []
        for p in pairs:
            label = p["label"]
            gain = ESCI_EVAL_GAINS.get(label, 0)
            graded_products.append(
                {
                    "product_id": p["product_id"],
                    "product_text": (
                        p["product_text"] if "product_text" in p else p["product"]
                    ),
                    "label": label,
                    "gain": gain,
                }
            )
        eval_queries.append(
            {
                "query": query_text,
                "query_id": qid,
                "graded_products": graded_products,
            }
        )

    eval_path = output_dir / f"esci_{vertical}_queries_eval.json"
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_queries, f, ensure_ascii=False, indent=2)
    print(f"  Eval queries: {eval_path.name} ({len(eval_queries)} queries)")


def _copy_if_different(src: Path, dst: Path) -> None:
    """Copy src to dst if they are different paths."""
    import shutil

    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Amazon ESCI data for embedding training/evaluation"
    )
    parser.add_argument(
        "--vertical",
        choices=sorted(VERTICAL_KEYWORDS),
        default="fashion",
        help="Product vertical to filter to (default: fashion)",
    )
    parser.add_argument(
        "--source",
        choices=["hf", "local"],
        default="hf",
        help="Data source: 'hf' (HuggingFace, default) or 'local' (local files)",
    )
    parser.add_argument(
        "--data-dir",
        default="",
        help="Local data directory (required when --source=local)",
    )
    parser.add_argument(
        "--output-dir", default=str(OUTPUT_DIR), help="Output directory for JSONL files"
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Max rows to load (for testing; default: load all)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=TRAIN_RATIO,
        help="Fraction of queries for train split (default: 0.9)",
    )
    parser.add_argument(
        "--output-format",
        choices=["cosent", "triplet", "all"],
        default="all",
        help="Output format: 'cosent' (graded), 'triplet' (for MNRL), 'all' (both). Default: all",
    )
    parser.add_argument(
        "--export-corpus",
        action="store_true",
        help="Export full product corpus + eval queries for eval_esci.py benchmark",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vertical = args.vertical

    print(f"=== ESCI Data Prep — vertical: {vertical} ===")
    print(f"Source        : {args.source}")
    print(f"Output dir    : {output_dir}")
    print(f"Output format : {args.output_format}")
    print(f"Export corpus : {args.export_corpus}")
    if args.max_rows:
        print(f"Max rows      : {args.max_rows}")

    # Load
    if args.source == "hf":
        rows = load_from_huggingface(args.max_rows)
    else:
        if not args.data_dir:
            print("ERROR: --data-dir required when --source=local", file=sys.stderr)
            sys.exit(1)
        rows = load_from_local(args.data_dir, args.max_rows)

    print(f"\nLoaded {len(rows)} total rows")

    # Filter + convert
    print(f"\n--- Filtering to {vertical} + converting labels ---")
    pairs_by_query, product_corpus, stats = process_rows(rows, vertical=vertical)

    print(f"  Total rows       : {stats['total']}")
    print(f"  Skip (locale)    : {stats['skip_locale']}")
    print(f"  Skip (not {vertical}): {stats.get(f'skip_not_{vertical}', 0)}")
    print(f"  Skip (bad label) : {stats['skip_bad_label']}")
    print(f"  Skip (empty)     : {stats['skip_empty']}")
    print(f"  Kept             : {stats['kept']}")
    e = stats.get("label_E", 0) + stats.get("label_EXACT", 0)
    s = stats.get("label_S", 0) + stats.get("label_SUBSTITUTE", 0)
    c = stats.get("label_C", 0) + stats.get("label_COMPLEMENT", 0)
    i = stats.get("label_I", 0) + stats.get("label_IRRELEVANT", 0)
    print(f"  Label breakdown  : E={e}, S={s}, C={c}, I={i}")
    print(f"  Unique queries   : {len(pairs_by_query)}")
    print(f"  Unique products  : {len(product_corpus)}")

    # Split
    train_ids, val_ids = _split_query_ids(pairs_by_query, train_ratio=args.train_ratio)

    # Write training data
    print("\n--- Writing training data ---")
    if args.output_format in ("cosent", "all"):
        write_cosent(pairs_by_query, train_ids, output_dir, vertical=vertical)
    if args.output_format in ("triplet", "all"):
        write_triplet(pairs_by_query, train_ids, output_dir, vertical=vertical)

    # Export corpus and eval queries for the ESCI benchmark
    if args.export_corpus:
        print("\n--- Exporting corpus + eval queries ---")
        write_corpus(product_corpus, output_dir, vertical=vertical)
        write_eval_queries(pairs_by_query, val_ids, output_dir, vertical=vertical)

    print(f"\n=== Done ===")
    print(f"  Queries: {len(train_ids)} train, {len(val_ids)} val")
    print(f"  Products in corpus: {len(product_corpus)}")
    print(f"  Output dir: {output_dir}")


if __name__ == "__main__":
    main()
