"""Complete evaluation script for box embedding models.

This script evaluates various box embedding models using the UltraFeedback dataset.
It supports multiple evaluation metrics including RMSE, correlation analysis,
and parent-child relationship scoring.
"""

import argparse
import os
import pickle
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import SentenceTransformer

sys.path.insert(1, os.path.join(sys.path[0], ".."))

from box.box_wrapper import CenterDeltaBoxTensor
from box_sentence_trainer import (
    similarity_function,
    similarity_function_entailment,
)  # noqa

# Set random seed for reproducibility
RANDOM_SEED = 21
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# Default values for model path construction
DEFAULT_VOLUME_TEMP = 1.0
DEFAULT_INTERSECTION_TEMP = 0.001
DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_GRAD_NORM = 1.0


def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate box embedding models on the UltraFeedback dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model path construction arguments (matching box_sentence_trainer.py naming)
    parser.add_argument(
        "-m",
        "--model_type",
        required=True,
        choices=["pretrained", "finetuned", "e5-base"],
        help="Model type (pretrained/finetuned/e5-base)",
    )
    parser.add_argument(
        "-d",
        "--dataset_size",
        type=int,
        required=True,
        help="Dataset size used for training",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["vector", "box"],
        help="Model mode: vector or box embeddings",
    )
    parser.add_argument(
        "-b",
        "--batch_size",
        type=int,
        required=True,
        help="Batch size used during training",
    )
    parser.add_argument(
        "-mb",
        "--mini_batch_size",
        type=int,
        required=True,
        help="Mini batch size used during training",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help="Learning rate used during training",
    )
    parser.add_argument(
        "--volume_temp",
        type=float,
        default=DEFAULT_VOLUME_TEMP,
        help="Volume temperature used during training",
    )
    parser.add_argument(
        "--intersection_temp",
        type=float,
        default=DEFAULT_INTERSECTION_TEMP,
        help="Intersection temperature used during training",
    )
    parser.add_argument(
        "--use_links",
        action="store_true",
        help="Whether links dataset was used during training",
    )
    parser.add_argument(
        "--entailment_name",
        required=True,
        help="Name of entailment dataset used (e.g., 'new_entailment_dataset_with_sister')",
    )
    parser.add_argument(
        "--synthesized_suffix",
        choices=["", "synth", "synth_neg"],
        default="",
        help="Synthesized dataset suffix (_synth, _synth_neg, or empty)",
    )
    parser.add_argument(
        "--grad_norm",
        type=float,
        default=DEFAULT_GRAD_NORM,
        help="Gradient norm used during training",
    )

    # Evaluation arguments
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        help="Threshold value for evaluation (legacy, may not be used)",
    )
    parser.add_argument(
        "--unweighted",
        action="store_true",
        help="Use unweighted average instead of weighted",
    )
    parser.add_argument(
        "--remove_most_similar",
        action="store_true",
        help="Remove the most similar element in calculation",
    )
    parser.add_argument(
        "--use_train_for_eval",
        action="store_true",
        help="Use training data for evaluation instead of test data",
    )
    parser.add_argument(
        "--required_model",
        required=True,
        help="Name of the model whose responses will be evaluated",
    )
    parser.add_argument(
        "--save_location", help="File path where computed embeddings will be saved"
    )
    parser.add_argument(
        "--saved_embeddings_location",
        help="File path to load pre-computed embeddings from",
    )
    parser.add_argument(
        "--use_concatenate", action="store_true", help="Use concatenated embeddings"
    )
    parser.add_argument(
        "--base_directory",
        default="/work/pi_mccallum_umass_edu/nbhuiya_umass_edu/box_embeddings",
        help="Base directory for model paths",
    )

    parser.add_argument("--use_base", action="store_true", help="use base model")

    return parser


def construct_model_path(args: argparse.Namespace) -> str:
    """Construct model path based on training parameters.

    This follows the same naming convention as box_sentence_trainer.py.

    Args:
        args: Parsed command line arguments

    Returns:
        Full path to the trained model
    """
    from pathlib import Path

    if args.use_base:
        return "microsoft/mpnet-base"

    # Add prefix underscore for synthesized suffix if not empty
    synth_suffix = f"_{args.synthesized_suffix}" if args.synthesized_suffix else ""

    model_path = (
        f"{args.model_type}_"
        f"ds{args.dataset_size}_"
        f"{args.mode}_"
        f"bs{args.batch_size}_"
        f"mbs{args.mini_batch_size}_"
        f"lr{args.learning_rate}_"
        f"vt{args.volume_temp}_"
        f"it{args.intersection_temp}_"
        f"links{args.use_links}_"
        f"{args.entailment_name}"
        f"{synth_suffix}"
        f"_grad_norm_{args.grad_norm}"
    )

    # model_path = "./pretrained_ds50000_vector_bs2048_mbs8_lr2e-05_vt1.0_it0.001_linksTrue_new_entailment_dataset_with_sister_with_negative_synth_neg_grad_norm_1.0/"
    full_path = Path(args.base_directory) / model_path
    # full_path = "/work/pi_mccallum_umass_edu/nbhuiya_umass_edu/box_embeddings/pretrained_ds50000_box_bs2048_mbs8_lr2e-05_vt1.0_it0.001_linksTrue_new_entailment_dataset_with_sister_with_negative_synth_neg_grad_norm_1.0_i_am_built_different"
    return str(full_path)


def print_configuration(args: argparse.Namespace) -> None:
    """Print the current configuration settings."""
    print("=" * 50)
    print("EVALUATION CONFIGURATION")
    print("=" * 50)
    print(f"Model type: {args.model_type}")
    print(f"Dataset size: {args.dataset_size}")
    print(f"Mode: {args.mode}")
    print(f"Batch size: {args.batch_size}")
    print(f"Mini batch size: {args.mini_batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Volume temp: {args.volume_temp}")
    print(f"Intersection temp: {args.intersection_temp}")
    print(f"Use links: {args.use_links}")
    print(f"Entailment name: {args.entailment_name}")
    print(
        f"Synthesized suffix: {args.synthesized_suffix if args.synthesized_suffix else 'None'}"
    )
    print(f"Grad norm: {args.grad_norm}")
    print(f"Model path: {construct_model_path(args)}")
    print()
    print(f"Required model: {args.required_model}")
    print(f"Unweighted: {args.unweighted}")
    print(f"Use concatenated embeddings: {args.use_concatenate}")
    print(f"Remove most similar: {args.remove_most_similar}")
    print(f"Use train for eval: {args.use_train_for_eval}")
    if args.saved_embeddings_location:
        print(f"Loading embeddings from: {args.saved_embeddings_location}")
    if args.save_location:
        print(f"Saving embeddings to: {args.save_location}")
    print("=" * 50)


def create_required_details(
    sample: Dict[str, Any], required_model: str
) -> Dict[str, Any]:
    """Extract details for the required model from the sample.

    Args:
        sample: Dataset sample containing completions from multiple models
        required_model: Name of the model to extract details for

    Returns:
        Modified sample with only the required model's completion

    Raises:
        ValueError: If the required model is not found in the sample
    """
    target_completion = None
    for completion in sample["completions"]:
        if completion["model"] == required_model:
            target_completion = completion
            break

    if target_completion is None:
        raise ValueError(
            f"Required model '{required_model}' not found in sample completions"
        )

    sample["completions"] = target_completion
    sample["score"] = target_completion["overall_score"]
    return sample


def load_and_split_dataset(test_size: float = 0.3, shuffle: bool = False) -> Any:
    """Load and split the UltraFeedback dataset.

    Args:
        test_size: Fraction of data to use for testing
        shuffle: Whether to shuffle data before splitting

    Returns:
        Dataset split into train/test
    """
    try:
        ds = load_dataset("openbmb/UltraFeedback", split="train")
        return ds.train_test_split(test_size=test_size, shuffle=shuffle)
    except Exception as e:
        raise RuntimeError(f"Failed to load UltraFeedback dataset: {e}")


def create_index_with_model(
    model: SentenceTransformer, required_model: str, dataset: Any
) -> Tuple[Any, torch.Tensor]:
    """Create embeddings index for the corpus using the specified model.

    Args:
        model: SentenceTransformer model for encoding
        required_model: Name of the model to filter for
        dataset: Dataset to process

    Returns:
        Tuple of (filtered dataset, corpus embeddings)
    """

    # Filter dataset to only include samples with the required model
    def temp_func(x):
        if required_model in x["models"]:
            for i in x["completions"]:
                if i["model"] == required_model:
                    return True
        else:
            return False

    dataset = dataset.filter(temp_func)

    # Map the create_required_details function with the required_model parameter
    dataset = dataset.map(
        lambda x: create_required_details(x, required_model)
    ).remove_columns(["models", "source"])

    # Extract instructions from training data
    corpus = [item["instruction"] for item in dataset["train"]]

    print(f"Encoding {len(corpus)} instructions...")
    corpus_embeddings = model.encode(
        corpus,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32,  # Add batch size for memory efficiency
    )

    return dataset, torch.tensor(corpus_embeddings)


#
# def evaluate_ranking(model_scores, ground_truth_scores):
#     required_combination = list(
#         itertools.combinations(zip(model_scores, ground_truth_scores), 2)
#     )
#     correct = sum(
#         (m1.item() > m2.item()) == (g1 > g2)
#         for (m1, g1), (m2, g2) in required_combination
#     )
#     accuracy = correct / len(list(required_combination))
#     return {"ranking_accuracy": accuracy}
def evaluate_ranking(
    model_scores: np.ndarray, ground_truth_scores: np.ndarray
) -> Dict[str, float]:
    """Evaluate ranking performance using correlation metrics.

    Args:
        model_scores: Predicted scores from the model
        ground_truth_scores: True scores for comparison

    Returns:
        Dictionary containing Pearson and Spearman correlation coefficients
    """
    if len(model_scores) != len(ground_truth_scores):
        raise ValueError(
            "Model scores and ground truth scores must have the same length"
        )

    if len(model_scores) == 0:
        return {"pearson_correlation": 0.0, "spearman_correlation": 0.0}

    # Calculate correlations with error handling
    try:
        pearson_corr, _ = pearsonr(model_scores, ground_truth_scores)
        spearman_corr, _ = spearmanr(model_scores, ground_truth_scores)

        # Handle NaN values
        pearson_corr = 0.0 if np.isnan(pearson_corr) else pearson_corr
        spearman_corr = 0.0 if np.isnan(spearman_corr) else spearman_corr

    except Exception as e:
        print(f"Warning: Error calculating correlations: {e}")
        pearson_corr, spearman_corr = 0.0, 0.0

    return {"pearson_correlation": pearson_corr, "spearman_correlation": spearman_corr}


def get_volume_length_correlation(
    corpus_embeddings: torch.Tensor, test_scores: np.ndarray, test_length: List[int]
) -> None:
    """Calculate correlations between box volumes, scores, and text lengths.

    Args:
        corpus_embeddings: Tensor of corpus embeddings
        test_scores: Array of test scores
        test_length: List of text lengths
    """
    print("\nCalculating volume-length correlations...")

    volumes = []
    for embedding in corpus_embeddings:
        try:
            box_embedding = CenterDeltaBoxTensor.from_split(embedding)
            log_volume = box_embedding.log_soft_volume_adjusted(
                volume_temp=1.0, intersection_temp=0.001
            )
            volumes.append(log_volume.item())
        except Exception as e:
            print(f"Warning: Error calculating volume for embedding: {e}")
            volumes.append(0.0)

    # Volume vs scores correlation
    try:
        eval_pearson, _ = pearsonr(volumes, test_scores)
        eval_spearman, _ = spearmanr(volumes, test_scores)
        print("Volume-Score Correlations:")
        print(f"  Pearson: {eval_pearson:.4f}")
        print(f"  Spearman: {eval_spearman:.4f}")
    except Exception as e:
        print(f"Error calculating volume-score correlations: {e}")

    # Volume vs length correlation
    try:
        eval_pearson, _ = pearsonr(test_length, volumes)
        eval_spearman, _ = spearmanr(test_length, volumes)
        print("Volume-Length Correlations:")
        print(f"  Pearson: {eval_pearson:.4f}")
        print(f"  Spearman: {eval_spearman:.4f}")
    except Exception as e:
        print(f"Error calculating volume-length correlations: {e}")


def get_rmse_score(
    scores_input: np.ndarray,
    scores_test: np.ndarray,
    corpus_embeddings: torch.Tensor,
    test_embeddings: torch.Tensor,
    use_train_for_eval: bool = False,
    batch_size: int = 16,
) -> None:
    """Calculate RMSE scores using k-nearest neighbors approach.

    Args:
        scores_input: Training scores
        scores_test: Test scores
        corpus_embeddings: Training embeddings
        test_embeddings: Test embeddings
        use_train_for_eval: Whether to use training data for evaluation
        batch_size: Batch size for processing
    """
    print("\nCalculating RMSE scores with k-nearest neighbors...")

    neighbors = list(range(2, 7))
    num_test = len(test_embeddings)
    num_neighbors = len(neighbors)

    estimated_scores = np.empty((num_test, num_neighbors))
    gold_values = scores_input if use_train_for_eval else scores_test

    # Check device availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("Warning: CUDA not available, using CPU (will be slower)")

    # Process embeddings in batches
    for curr_idx in range(0, num_test, batch_size):
        batch_end = min(curr_idx + batch_size, num_test)
        batch_test = test_embeddings[curr_idx:batch_end].to(device)
        batch_corpus = corpus_embeddings.to(device)

        try:
            # Calculate similarity scores
            similarity_scores = similarity_function(batch_test, batch_corpus)

            # For each number of neighbors
            for neighbor_idx, num_neighbors_k in enumerate(neighbors):
                # Get top-k most similar indices
                most_similar = torch.topk(
                    similarity_scores, num_neighbors_k
                ).indices.cpu()

                # Calculate scores for this batch
                neighbor_scores = scores_input[most_similar]
                batch_estimated = np.average(neighbor_scores, axis=1)
                estimated_scores[curr_idx:batch_end, neighbor_idx] = batch_estimated

        except Exception as e:
            print(f"Error processing batch {curr_idx // batch_size + 1}: {e}")
            # Fill with zeros on error
            estimated_scores[curr_idx:batch_end, :] = 0.0

    # Evaluate each neighbor count
    print(
        f"{'Neighbors':<10} {'Model RMSE':<12} {'Random RMSE':<13} {'Model Pearson':<14} {'Model Spearman':<15}"
    )
    print("-" * 70)

    for neighbor_idx, num_neighbors_k in enumerate(neighbors):
        # Generate random baseline scores
        random_scores = [
            np.average(
                scores_input[random.sample(range(len(scores_input)), num_neighbors_k)]
            )
            for _ in range(len(gold_values))
        ]

        # Calculate RMSE
        rmse_estimated = np.sqrt(
            np.mean((estimated_scores[:, neighbor_idx] - gold_values) ** 2)
        )
        rmse_random = np.sqrt(np.mean((np.array(random_scores) - gold_values) ** 2))

        # Calculate correlations
        model_corr = evaluate_ranking(estimated_scores[:, neighbor_idx], gold_values)

        print(
            f"{num_neighbors_k:<10} {rmse_estimated:<12.4f} {rmse_random:<13.4f} {model_corr['pearson_correlation']:<14.4f} {model_corr['spearman_correlation']:<15.4f}"
        )


def get_child_parent_score(
    scores_input: np.ndarray,
    scores_test: np.ndarray,
    corpus_embeddings: torch.Tensor,
    test_embeddings: torch.Tensor,
    batch_size: int = 16,
) -> None:
    """Calculate child-parent relationship scores using entailment similarity.

    Args:
        scores_input: Training scores
        scores_test: Test scores (gold values)
        corpus_embeddings: Training embeddings
        test_embeddings: Test embeddings
        batch_size: Batch size for processing
    """
    print("\nCalculating child-parent relationship scores...")

    neighbors = list(range(1, 9))
    num_test = len(test_embeddings)
    num_neighbors = len(neighbors)

    child_scores = np.empty((num_test, num_neighbors))
    gold_values = scores_test

    # Check device availability
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Process embeddings in batches
    for curr_idx in range(0, num_test, batch_size):
        batch_end = min(curr_idx + batch_size, num_test)
        batch_test = test_embeddings[curr_idx:batch_end].to(device)
        batch_corpus = corpus_embeddings.to(device)

        try:
            # Calculate entailment similarity scores
            similarity_scores = similarity_function_entailment(batch_test, batch_corpus)

            # For each number of neighbors
            for neighbor_idx, num_neighbors_k in enumerate(neighbors):
                most_similar = torch.topk(
                    similarity_scores, num_neighbors_k
                ).indices.cpu()
                neighbor_scores = scores_input[most_similar]
                batch_child_scores = np.average(neighbor_scores, axis=1)
                child_scores[curr_idx:batch_end, neighbor_idx] = batch_child_scores

        except Exception as e:
            print(f"Error processing batch {curr_idx // batch_size + 1}: {e}")
            child_scores[curr_idx:batch_end, :] = 0.0

    # Evaluate each neighbor count
    print(f"{'Neighbors':<10} {'Model Accuracy':<15} {'Random Accuracy':<16}")
    print("-" * 45)

    for neighbor_idx, num_neighbors_k in enumerate(neighbors):
        # Generate random baseline scores
        random_scores = [
            np.average(
                scores_input[random.sample(range(len(scores_input)), num_neighbors_k)]
            )
            for _ in range(len(gold_values))
        ]

        # Calculate accuracy (fraction where gold > predicted)
        model_accuracy = np.sum(gold_values > child_scores[:, neighbor_idx]) / len(
            gold_values
        )
        random_accuracy = np.sum(gold_values > np.array(random_scores)) / len(
            gold_values
        )

        print(f"{num_neighbors_k:<10} {model_accuracy:<15.4f} {random_accuracy:<16.4f}")


def load_model(model_path: str) -> SentenceTransformer:
    """Load the specified SentenceTransformer model.

    Args:
        model_path: Full path to the model directory

    Returns:
        Loaded SentenceTransformer model

    Raises:
        FileNotFoundError: If model path doesn't exist
        RuntimeError: If model loading fails
    """
    # Check if path exists
    # if not os.path.exists(model_path):
    #    raise FileNotFoundError(f"Model path does not exist: {model_path}")

    print(f"Loading model from: {model_path}")
    try:
        model = SentenceTransformer(model_path)
        print(f"Successfully loaded model from: {model_path}")
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load model from {model_path}: {e}")


def load_or_compute_embeddings(
    model: Optional[SentenceTransformer],
    required_model: str,
    dataset: Any,
    saved_embeddings_location: Optional[str] = None,
    save_location: Optional[str] = None,
    use_train_for_eval: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, List[int]]:
    """Load pre-computed embeddings or compute them from scratch.

    Args:
        model: SentenceTransformer model (required if computing embeddings)
        required_model: Name of the required model
        dataset: Dataset to process
        saved_embeddings_location: Path to load pre-computed embeddings
        save_location: Path to save computed embeddings
        use_train_for_eval: Whether to use training data for evaluation

    Returns:
        Tuple of (corpus_embeddings, test_embeddings, scores_input, scores_test, corpus_lengths)
    """
    if saved_embeddings_location is not None:
        print(f"Loading pre-computed embeddings from: {saved_embeddings_location}")

        try:
            with open(saved_embeddings_location, "rb") as fin:
                cache_data = pickle.load(fin)
                return (
                    cache_data["corpus_embeddings"],
                    cache_data["test_embeddings"],
                    cache_data["scores_input"],
                    cache_data["scores_test"],
                    cache_data["corpus_lengths"],
                )
        except Exception as e:
            raise RuntimeError(f"Failed to load cached embeddings: {e}")

    else:
        if model is None:
            raise ValueError("Model is required when computing embeddings from scratch")

        print("Computing embeddings from scratch...")
        ds, corpus_embeddings = create_index_with_model(model, required_model, dataset)

        # Extract text data
        corpus = [item["instruction"] for item in ds["train"]]
        test_corpus = [item["instruction"] for item in ds["test"]]

        corpus_lengths = [len(text) for text in corpus]

        # Compute test embeddings
        if use_train_for_eval:
            test_embeddings = corpus_embeddings
        else:
            print(f"Encoding {len(test_corpus)} test instructions...")
            test_embeddings = torch.tensor(
                model.encode(
                    test_corpus,
                    normalize_embeddings=True,
                    show_progress_bar=True,
                    batch_size=32,
                )
            )

        # Extract scores
        scores_input = np.array([item["score"] for item in ds["train"]])
        scores_test = np.array([item["score"] for item in ds["test"]])

        # Save embeddings if requested
        if save_location is not None:
            print(f"Saving embeddings to: {save_location}")
            try:
                os.makedirs(os.path.dirname(save_location), exist_ok=True)
                with open(save_location, "wb") as fout:
                    pickle.dump(
                        {
                            "corpus_embeddings": corpus_embeddings,
                            "test_embeddings": test_embeddings,
                            "scores_input": scores_input,
                            "scores_test": scores_test,
                            "corpus_lengths": corpus_lengths,
                        },
                        fout,
                    )
            except Exception as e:
                print(f"Warning: Failed to save embeddings: {e}")

        return (
            corpus_embeddings,
            test_embeddings,
            scores_input,
            scores_test,
            corpus_lengths,
        )


def main() -> None:
    """Main evaluation pipeline."""
    # Parse arguments
    parser = create_argument_parser()
    args = parser.parse_args()

    # Print configuration
    print_configuration(args)

    try:
        # Load dataset
        ds = load_and_split_dataset()

        # Load model if needed
        model = None
        if args.saved_embeddings_location is None:
            model_path = construct_model_path(args)
            model = load_model(model_path)

        # Load or compute embeddings
        (
            corpus_embeddings,
            test_embeddings,
            scores_input,
            scores_test,
            corpus_lengths,
        ) = load_or_compute_embeddings(
            model=model,
            required_model=args.required_model,
            dataset=ds,
            saved_embeddings_location=args.saved_embeddings_location,
            save_location=args.save_location,
            use_train_for_eval=args.use_train_for_eval,
        )

        # Run evaluations
        print("\n" + "=" * 50)
        print("STARTING EVALUATIONS")
        print("=" * 50)

        # RMSE evaluation
        print("\n[1/3] RMSE and Correlation Analysis")
        get_rmse_score(
            scores_input,
            scores_test,
            corpus_embeddings,
            test_embeddings,
            use_train_for_eval=args.use_train_for_eval,
        )

        # Volume-length correlation
        print("\n[2/3] Volume-Length Correlation Analysis")
        get_volume_length_correlation(corpus_embeddings, scores_input, corpus_lengths)

        # Parent-child correlation
        print("\n[3/3] Parent-Child Relationship Analysis")
        get_child_parent_score(
            scores_input, scores_test, corpus_embeddings, test_embeddings
        )

        print("\n" + "=" * 50)
        print("EVALUATION COMPLETED SUCCESSFULLY")
        print("=" * 50)

    except Exception as e:
        print(f"\nError during evaluation: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
