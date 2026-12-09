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
See [the dataset card](DATASET_CARD.md) for row counts, schemas, provenance, and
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
Trained model checkpoints are not included in the dataset archive. The pretrained
Prompt2Box checkpoint is available at
[Zawedcvg/box_embeddings_base](https://huggingface.co/Zawedcvg/box_embeddings_base).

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
@misc{bhuiya2026prompt2boxuncoveringentailmentstructure,
      title={PROMPT2BOX: Uncovering Entailment Structure among LLM Prompts},
      author={Neeladri Bhuiya and Shib Sankar Dasgupta and Andrew McCallum and Haw-Shiuan Chang},
      year={2026},
      eprint={2603.21438},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2603.21438},
}
```

## License

This project is licensed under the Apache License 2.0. See [`LICENSE.md`](LICENSE.md).
