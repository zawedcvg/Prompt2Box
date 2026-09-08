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

Some workflows also expect local datasets or checkpoints, for example:

- `./dataset_files/mnli_triplets`
- `./dataset_files/followbench_dataset`
- `./dataset_files/links_dataset_with_negative_fixed/`
- `./dataset_files/synthesized_dataset`
- `./dataset_files/synthesized_dataset_negative_new`
- `./data/raw/datasets/new_entailment_dataset_with_sister/`
- trained SentenceTransformer checkpoint directories passed to evaluation or visualization scripts

Create these paths or update the command-line arguments before running the corresponding workflows.

## Training

Train a box embedding model with `box_sentence_trainer.py`:

```bash
python box_sentence_trainer.py \
  --model pretrained \
  --dataset_size 50000 \
  --run_name prompt2box \
  --batch_size 2048 \
  --mini_batch_size 8 \
  --entailment_type ./data/raw/datasets/new_entailment_dataset_with_sister/ \
  --use_links
```

Add `--use_vector_mode` to train a vector baseline instead of box embeddings. Training reports to Weights & Biases, so run `wandb login` or configure W&B before launching training.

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
