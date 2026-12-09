---
license: apache-2.0
language:
- en
task_categories:
- sentence-similarity
tags:
- prompt2box
- entailment
- box-embeddings
pretty_name: Prompt2Box Training Datasets
---

# Prompt2Box Training Datasets

Version: `v1.0.1`.

Local training and validation datasets for
[Prompt2Box](https://arxiv.org/abs/2603.21438). This repository distributes a ZIP
of Hugging Face `save_to_disk` datasets, not a dataset directly loadable with
`load_dataset()`.

## License

Prompt2Box's original contributions to this dataset release are licensed under
the [Apache License 2.0](LICENSE). Third-party source material remains subject
to its original licenses and terms; this release does not relicense that material
or override upstream restrictions.

## Download And Verify

Run these commands from the Prompt2Box code repository root with the Hugging Face
CLI installed.

```bash
hf download Zawedcvg/Prompt2Box-datasets \
  dataset_files.zip dataset_files.zip.sha256 \
  --repo-type dataset --revision v1.0.1 --local-dir .
sha256sum --check dataset_files.zip.sha256
unzip dataset_files.zip
```

The archive contains a top-level `dataset_files/` directory. Extract it into the
root of the Prompt2Box GitHub repository so the training script can find the
datasets at their expected paths.

## Dataset Inventory

All paths below are relative to `dataset_files/`. All columns are strings.

| Directory | Rows | Columns | Role |
|---|---:|---|---|
| `mnli_triplets` | 130,896 | `anchor`, `positive`, `negative` | Always loaded for training |
| `followbench_dataset` | 7,517 | `anchor`, `positive`, `negative`, `sources` | Evaluation; trainer uses up to 5,000 rows |
| `links_dataset_with_negative_fixed` | 3,144 | `anchor`, `positive`, `negative`, `sources` | Always loaded; trained with `--use_links` |
| `new_entailment_dataset_with_sister` | 169,092 | `anchor`, `positive`, `negative`, `sources` | SURI-derived entailment triplets |
| `new_entailment_dataset_with_sister_with_negative` | 253,320 | `anchor`, `positive`, `negative`, `sources` | SURI-derived triplets with additional parent negatives; validation fallback for `--entailment_type none` |
| `synthesized_dataset` | 180,794 | `anchor`, `positive`, `sources` | Optional `--use_synthesized` |
| `synthesized_dataset_negative_new` | 277,374 | `anchor`, `positive`, `negative`, `sources` | Optional `--use_synthesized_negative` |


## Sources And Construction

- **MNLI:** [nyu-mll/multi_nli](https://huggingface.co/datasets/nyu-mll/multi_nli), training split. Entailment hypotheses are anchors, shared premises are positives, and contradiction hypotheses are negatives.
- **FollowBench:** [YuxinJiang/FollowBench](https://huggingface.co/datasets/YuxinJiang/FollowBench). Constraint levels form intermediate-to-specific positive pairs and less-constrained negatives.
- **SURI variants:** [chtmp223/suri](https://huggingface.co/datasets/chtmp223/suri), training split. Instruction/constraint subsets form parent, sister, and more-specific instructions. Both variants already include a `negative` column. The second adds parent-negative triplets. SURI's own card documents upstream source and copyright caveats.
- **Synthesized:** [allenai/WildChat](https://huggingface.co/datasets/allenai/WildChat) user instructions, filtered and deduplicated, then expanded into generalization chains through the OpenAI API. The available generation code names `gpt-4.1`, but does not prove the model used for every archived row. Pairs/triplets come from cleaned chains.
- **Links:** Infinity-Instruct English instructions and WildChat-derived synthetic chains, linked using embedding retrieval and OpenAI-assisted relationship selection. Hard negatives come from chain structure.

## Use With Prompt2Box

```python
from datasets import load_from_disk

dataset = load_from_disk("dataset_files/new_entailment_dataset_with_sister")
print(len(dataset), dataset.column_names)
```

Training example, from the code repository root:

```bash
python box_sentence_trainer.py \
  --model pretrained --mode box \
  --dataset_size 50000 --run_name prompt2box \
  --batch_size 2048 --mini_batch_size 8 \
  --entailment_type ./dataset_files/new_entailment_dataset_with_sister \
  --use_links
```

Install the code repository's dependencies first and configure Weights & Biases. The archive does not
include Infinity-Instruct's main instruction-response training
split, or STS-B validation data. The trainer downloads the latter two separately;
Infinity-Instruct requires accepting its access conditions on Hugging Face.
