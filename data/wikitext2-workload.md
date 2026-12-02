# WikiText-2 real-text serving workload

The workload is drawn from `Salesforce/wikitext`, configuration `wikitext-2-raw-v1`, test split, repository revision `b08601e04326c79dfdd32d625aee71d232d685c3`. The raw source is [the pinned test parquet](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet), SHA-256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`. A local copy and the [pinned dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) are included here. The corpus consists of Wikipedia Good and Featured articles; cite Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher, [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843), 2016.

**License caveat:** the pinned card metadata lists CC BY-SA 3.0 and GFDL, but its licensing section links to CC BY-SA 4.0. These labels are inconsistent; do not interpret them as a resolved licensing grant. Verify the applicable license, author attribution and share-alike obligations before redistributing this data or derived excerpts. Each JSONL row includes the WikiText article heading and zero-based dataset row index to support source attribution; the heading alone is not a complete author attribution. The text is a shortened prefix of the source paragraph, not an unmodified whole article.

## Reproduce

From the workspace root, install the project's requirements and `pyarrow` (tested with `pyarrow==26.0.1`, `transformers==4.51.3`, and `huggingface-hub==0.36.2`). Run the model downloader from the project directory if the pinned tokenizer files are missing: `(cd inference-server && python download_model.py)`. Then run:

```sh
python inference-server/benchmarks/prepare_workload.py
python -m pytest -q inference-server/tests/test_workload.py
```

If the parquet is missing, the preparation script downloads the exact URL above and rejects an unexpected source checksum. It checks the tokenizer JSON and configuration hashes against the Qwen/Qwen2.5-0.5B snapshot revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. Using `--output <path>` writes elsewhere. The `--record-evidence` option is only needed within Qualia.

The algorithm scans rows in source order, associates paragraphs with their preceding level-one article heading, and considers a row only if it contains at least 128 tokenizer tokens. It takes exactly the first 128 tokens, decodes without cleanup, requires an exact source-text prefix and exact re-encoding with both the server's `add_special_tokens=True` and `False`, and discards duplicate texts. From the eligible rows it chooses index `floor(i * eligible_count / 64)` for `i = 0..63`, spreading selection across corpus order without randomness. There are 4,358 source rows, 1,036 eligible unique paragraphs and 64 selected distinct prompts. Output JSONL uses `id`, `text`, `token_ids`, `source_row` and `article_title`. Its SHA-256 is `74c270dcbbbf54a7b7d8d273a7bd63b7f30a6c18333467a038e5e914a30a0ad5`. The test recomputes the selection twice, compares the saved artifact, and checks source prefixes, unique texts, token counts and text/token round trips.

The fixed prompt length describes input tokens only. The separate serving benchmark specifies at most 32 generated tokens, greedy decoding with EOS respected, 64 requests per concurrency, and three repeats; do not treat this workload preparation as a timing result.
