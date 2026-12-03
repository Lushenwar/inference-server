#!/usr/bin/env python3
"""Select reproducible real-text prompts from the pinned WikiText-2 test split."""
import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
DATASET_URL = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
               f"{DATASET_REVISION}/wikitext-2-raw-v1/test-00000-of-00001.parquet")
EXPECTED_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
TOKENIZER_HASHES = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
}
ARTICLE_HEADING = re.compile(r"^\s*=\s+([^=]+?)\s+=\s*$")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_prompts(source, tokenizer, count=64, length=128):
    rows = pq.read_table(source, columns=["text"]).column("text").to_pylist()
    eligible = []
    seen = set()
    article = None
    for row_index, text in enumerate(rows):
        heading = ARTICLE_HEADING.match(text)
        if heading:
            article = heading.group(1)
            continue
        if not article or not text.strip() or text.lstrip().startswith("="):
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < length:
            continue
        prefix = ids[:length]
        prompt = tokenizer.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if (not text.startswith(prompt)
                or tokenizer.encode(prompt, add_special_tokens=False) != prefix
                or tokenizer.encode(prompt, add_special_tokens=True) != prefix):
            continue
        if prompt in seen:
            continue
        seen.add(prompt)
        eligible.append({"text": prompt, "token_ids": prefix, "source_row": row_index,
                         "article_title": article})
    if len(eligible) < count:
        raise ValueError(f"Only {len(eligible)} eligible unique prompts, need {count}")
    # Evenly cover the corpus order, without using a random number generator.
    selected = [eligible[i * len(eligible) // count] for i in range(count)]
    return [{"id": f"wikitext2-test-{i:03d}", **row} for i, row in enumerate(selected)], len(rows), len(eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/wikitext-2-raw-test.parquet")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/Qwen2.5-0.5B")
    parser.add_argument("--output", type=Path, default=ROOT / "data/wikitext2-qwen-128.jsonl")
    parser.add_argument("--record-evidence", action="store_true", help="Optional: also save results to a Qualia results store (requires the qualia package)")
    args = parser.parse_args()
    if not args.source.exists():
        args.source.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATASET_URL, args.source)
    if sha256(args.source) != EXPECTED_SHA256:
        raise ValueError("Dataset SHA-256 differs from pinned source")
    for filename, expected in TOKENIZER_HASHES.items():
        if sha256(args.model_dir / filename) != expected:
            raise ValueError(f"Tokenizer hash mismatch: {filename}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    prompts, n_rows, n_eligible = select_prompts(args.source, tokenizer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in prompts), encoding="utf-8")
    print(f"source_rows={n_rows} eligible_unique={n_eligible} selected={len(prompts)}")
    print(f"output={args.output} sha256={sha256(args.output)}")
    if args.record_evidence:
        import asyncio
        import qualia

        async def record():
            workload_counts = [n_rows, n_eligible, len(prompts), len({p['text'] for p in prompts})]
            server_token_lengths = [len(tokenizer.encode(p['text'], add_special_tokens=True)) for p in prompts]
            selection_reproducible = select_prompts(args.source, tokenizer)[0] == prompts
            for name, description in [
                ("workload_counts", "WikiText test source rows, eligible unique rows, selected prompts and unique selected prompts, in that order"),
                ("server_token_lengths", "Qwen server-tokenizer lengths for all selected WikiText prompts"),
                ("selection_reproducible", "Two independent selections of the same pinned dataset yielded identical records"),
            ]:
                receipt = await qualia.add_evidence(name, description=description)
                print(name, receipt)

        asyncio.run(record())


if __name__ == "__main__":
    main()
