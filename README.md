# LS-Meta

This is the PyTorch implementation for **LS-Meta** proposed in the paper **LS-Meta: Grounding Lightweight Meta-Embeddings with LLM-Guided Structural-Role Prototypes**.

> The paper is currently under review.

## Architecture

![framework](framework.png)

## Setup

The reference GPU environment used PyTorch 2.4.0 and DGL 2.4.0 with CUDA 12.1. Run the following commands from the repository root with the local Ollama service running (`ollama serve`).

~~~bash
python -m pip install -r requirements-server.txt
python -m pip install -e . --no-deps
ollama pull llama3.2:1b-instruct-q4_K_M
~~~

The default Ollama endpoint is `http://127.0.0.1:11434`. Both models are used during training.

| Component | Reference artifact |
|---|---|
| Supervisor | [Llama 3.2 1B Instruct, Q4_K_M](https://ollama.com/library/llama3.2:1b-instruct-q4_K_M), tag `llama3.2:1b-instruct-q4_K_M`. Ollama manifest digest `sha256:22bc6b92eb0160c4629782fca05a9032c59d306ab2058b7dacc8a4644fbafa02`. |
| Text encoder | [Nomic Embed Text v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/tree/e9b6763023c676ca8431644204f50c2b100d9aab), pinned revision `e9b6763023c676ca8431644204f50c2b100d9aab`. |

## Datasets

Download the preprocessed interaction lists from the [LEGCF benchmark distribution](https://github.com/xurong-liang/LEGCF/tree/master/data). The original [Gowalla and Yelp2020 split archive](https://pan.baidu.com/s/1TUeNaT6_wioDBWwhIswgfg?pwd=f3vp) is an additional source for those two datasets. Place each pair of files under the indicated directory in your data root.

| Dataset | Directory | Users | Items | Interactions | Input files |
|---|---|---:|---:|---:|---|
| Gowalla | `gowalla/` | 29,858 | 40,981 | 1,027,370 | [train.txt and test.txt](https://github.com/xurong-liang/LEGCF/tree/master/data/gowalla) |
| Yelp2020 | `yelp2020/` | 71,135 | 45,063 | 1,782,999 | [train.txt and test.txt](https://github.com/xurong-liang/LEGCF/tree/master/data/yelp2020) |
| Amazon-Book | `amazon-book/` | 52,643 | 91,599 | 2,984,108 | [train.txt and test.txt](https://github.com/xurong-liang/LEGCF/tree/master/data/amazon-book) |

<details>
<summary>SHA-256 of the six input files used by LS-Meta</summary>

| Dataset | train.txt | test.txt |
|---|---|---|
| Gowalla | `7244696fdeb23911319cf7b689f2e15a3c4c92549c873a5677b44e3f13cc3e62` | `099a2a73924e4b754dc6efd730d764f492321b53c38eb93298850c83acf57be3` |
| Yelp2020 | `5ee641db30962ef83fa1002a2c3a69b8db2a8fbeca5f5751ba75dbf88732dcfb` | `a6bed672223be8d3040f2ac1a574c0dc496383f9314f6b810f8ded598b7cf308` |
| Amazon-Book | `529066026085919381acd4ce19f69e9eafa4af3fef1a10119ea5551cc2ef8530` | `6250754994dd953b91b48dccdd77a73f318e0634b4757c2abfcc9d33a54ab0f5` |

Hashes are computed on the original file bytes before validation splitting or newline conversion.

</details>

## Training

~~~bash
python -m lsmeta.cli train --dataset gowalla --data-root /path/to/data --seed 2024
~~~

The default run writes `coarse_best.ckpt`, `best.ckpt`, and `test_metrics.json` under `runs/`.

## Code

| Directory | Contents |
|---|---|
| `src/lsmeta/model/` | Sparse assignments, coarse and fine codebooks, expanded LightGCN propagation |
| `src/lsmeta/supervisor/` | Structural profiles, prompts, Ollama inference, text encoding and centroid updates |
| `src/lsmeta/training/` | BPR training, checkpoint selection and ranking evaluation |
| `src/lsmeta/data/` | Interaction parsing, fixed splits and negative sampling |
| `configs/` | Model settings and dataset-specific overrides |


## Acknowledgments

This implementation is based on / inspired by:
* [https://github.com/xurong-liang/LEGCF](https://github.com/xurong-liang/LEGCF) (LEGCF)
* [https://github.com/htyjers/C2F-MetaEmbed](https://github.com/htyjers/C2F-MetaEmbed) (C2F-MetaEmbed)
