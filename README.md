# Prompt2Box

Code for [Prompt2Box:Improving LLM Weakness Discovery and Specificity Estimation by Uncovering Entailment Structure among Prompts](https://arxiv.org/abs/2603.21438).

Prompt2Box learns box embeddings for prompts and responses so overlap, containment, and volume can be used to model semantic similarity and entailment among LLM prompts. The repository includes training, evaluation, visualization, and hierarchical clustering utilities used for the paper.

## Repository Layout

- `box/`: box tensor wrappers and geometry utilities.
- `box_similarity.py`: box similarity, entailment, intersection, and join-volume scoring functions.
- `box_sentence_trainer.py`: SentenceTransformers training entry point for box and vector baselines.
- `evaluation/get_complete_eval.py`: UltraFeedback-based evaluation script.
- `visualization/`: t-SNE and HTML visualization utilities for box embeddings.
- `hierarchical_clustering/`: clustering and interactive tree visualization scripts for box and vector embeddings.

## Installation

This project uses [uv](https://github.com/astral-sh/uv) and Python 3.12.

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies from pyproject.toml and uv.lock, if present
uv sync

# Activate the virtual environment
source .venv/bin/activate
```

## Data And Checkpoints

The scripts load public datasets from Hugging Face, including `BAAI/Infinity-Instruct`, `openbmb/UltraFeedback`, `allenai/WildChat`, `allenai/WildBench`, and `sentence-transformers/stsb`.

The local training datasets are distributed as a versioned archive at
[Zawedcvg/Prompt2Box-datasets](https://huggingface.co/datasets/Zawedcvg/Prompt2Box-datasets).
Prompt2Box's original dataset contributions are licensed under Apache-2.0;
third-party source material retains its original licenses and terms.
See [the dataset card](https://huggingface.co/datasets/Zawedcvg/Prompt2Box-datasets) for row counts, schemas, provenance, and
licensing details.

From the repository root, with the Hugging Face CLI installed:

```bash
hf download Zawedcvg/Prompt2Box-datasets \
  dataset_files.zip dataset_files.zip.sha256 \
  --repo-type dataset --revision v1.0.1 --local-dir .
sha256sum --check dataset_files.zip.sha256
unzip dataset_files.zip
```

Extract into a clean checkout, or back up existing datasets before replacing
them. The archive includes the top-level `dataset_files/` directory and all local
datasets used by the trainer, including both SURI-derived entailment variants.
These are Hugging Face saved datasets; use `datasets.load_from_disk()` to load
them. Infinity-Instruct and STS-B are downloaded separately by the trainer;
accept Infinity-Instruct's access conditions on Hugging Face before training.
The pretrained Prompt2Box checkpoint is available at [Zawedcvg/box_embeddings_base](https://huggingface.co/Zawedcvg/box_embeddings_base).

## Training

Train a box embedding model with `box_sentence_trainer.py`:

```bash
python box_sentence_trainer.py \
  --model pretrained \
  --mode box \
  --dataset_size 50000 \
  --run_name prompt2box \
  --batch_size 2048 \
  --mini_batch_size 8 \
  --entailment_type ./dataset_files/new_entailment_dataset_with_sister/ \
  --use_links
```

Use `--mode vector` to train a vector baseline instead of box embeddings. Training
reports to Weights & Biases, so run `wandb login` or configure W&B before launching
training. Model outputs are saved under `./outputs/`. Batch sizes should be
adjusted for the available GPU memory.

## Evaluation

Evaluate a trained model on UltraFeedback:

```bash
python evaluation/get_complete_eval.py \
  --model_type pretrained \
  --dataset_size 50000 \
  --mode box \
  --batch_size 2048 \
  --mini_batch_size 8 \
  --entailment_name new_entailment_dataset_with_sister \
  --required_model llama-2-13b-chat \
  --base_directory ./outputs/models
```

Use `--save_location` to cache embeddings and `--saved_embeddings_location` to reuse a cache.

## Visualization And Clustering

Generate a box t-SNE HTML visualization:

```bash
python visualization/visualize_box_tsne.py \
  --dataset_size 100 \
  --required_model llama-2-13b-chat \
  --use_tsne
```

Run box-based hierarchical clustering:

```bash
python hierarchical_clustering/hierarchical_clustering.py \
  --model_name llama-2-13b-chat \
  --dataset_name ultrafeedback \
  --count 500
```

The clustering script currently contains an empty checkpoint path placeholder before `SentenceTransformer(path)`. Set `path` in the script or adapt it to accept your trained checkpoint path before running.

## Citation

If you use this repository or the paper, please cite:

```bibtex
@inproceedings{bhuiya-etal-2026-prompt2box,
    title = "{P}rompt2{B}ox: Improving {LLM} Weakness Discovery and Specificity Estimation by Uncovering Entailment Structure among Prompts",
    author = "Bhuiya, Neeladri  and
      Dasgupta, Shib Sankar  and
      McCallum, Andrew  and
      Chang, Haw-Shiuan",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.2495/",
    doi = "10.18653/2026.emnlp-main.2495",
    pages = "56643--56670",
    ISBN = "979-8-89176-459-0",
    abstract = "To discover the weaknesses of LLMs, researchers often embed prompts into a vector space and cluster them to extract insightful patterns. However, vector embeddings primarily capture topical similarity. As a result, prompts that share a topic but differ in specificity, and consequently in difficulty, are often represented similarly, making fine-grained weakness analysis difficult. To address this limitation, we propose Prompt2Box:, which embeds prompts into a box embedding space using a trained encoder. The encoder, trained on existing and synthesized datasets, outputs box embeddings that capture not only semantic similarity but also specificity relations between prompts (e.g., ``writing an adventure story'' is more specific than ``writing a story''. We further develop a novel dimension reduction technique for box embeddings to facilitate dataset visualization and comparison. Our experiments demonstrate that box embeddings consistently capture prompt specificity better than vector baselines and achieve up to 45{\%} error reduction compared to the prompt length baseline. On the downstream task of creating hierarchical clustering trees for 17 LLMs from the UltraFeedback dataset, Prompt2Box: can identify 13.5{\%} more LLM weaknesses than vector baselines and achieves an approximately 33{\%} stronger correlation between hierarchical depth and instruction specificity."
}
```

## License

This project is licensed under the Apache License 2.0. See [`LICENSE.md`](LICENSE.md).
