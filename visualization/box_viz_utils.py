"""
Box Visualization Utilities

Shared utilities for box embedding visualization scripts.
Contains common functionality while preserving exact HTML output.
"""

import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.manifold import TSNE
from torch.nn.modules.loss import KLDivLoss

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from box.box_wrapper import CenterDeltaBoxTensor, CenterScalarDeltaBoxTensor
from box_sentence_trainer import MLPHead  # noqa
from box_similarity import (similarity_function,
                            similarity_function_entailment,
                            similarity_function_entailment_opposite,
                            similarity_function_entailment_square,
                            similarity_function_square)


@dataclass
class BaseConfig:
    """Base configuration class for visualization parameters."""

    sigma_two_d: float = 1.0
    sigma_n_d: float = 1.0
    intersection_factor: float = 1.0
    entailment_factor: float = 1.0
    use_square: bool = True
    use_joint: bool = False
    use_opposite_entailment: bool = False
    use_tsne: bool = False
    use_flattened_entailment: bool = False
    use_flattened_intersection: bool = False
    save_location: Optional[str] = None
    saved_embeddings_location: Optional[str] = None
    required_model: str = "llama-2-13b-chat"
    num_epochs: int = 10000
    learning_rate: float = 0.05
    random_seed: int = 21
    use_tsne_variance: bool = False


class DataProcessor:
    """Handles common data processing operations."""

    @staticmethod
    def deduplicate_preserve_order(seq: List[str]) -> List[str]:
        """Remove duplicates while preserving order."""
        seen = set()
        return [x for x in seq if not (x in seen or seen.add(x))]


class BaseBoxEmbeddingOptimizer:
    """Base class for box embedding optimization with common functionality."""

    def __init__(self, config: BaseConfig):
        self.config = config
        self.intersection_function = (
            similarity_function_square if config.use_square else similarity_function
        )
        self.entailment_function = self._get_entailment_function()

    def _get_entailment_function(self):
        """Select appropriate entailment function based on config."""
        if self.config.use_square:
            return similarity_function_entailment_square
        elif self.config.use_opposite_entailment:
            return similarity_function_entailment_opposite
        else:
            return similarity_function_entailment


    def _initialize(
        self, size: int, dim: int, high: float = 10, low: float = -10
    ) -> torch.Tensor:
        """Initialize regular box embeddings."""
        centers = (high - low) * torch.rand(size, dim, dtype=torch.float32) + low
        deltas = torch.ones(size, dim) * 5  # Fixed delta initialization
        return torch.cat([centers, deltas], dim=-1)

    def _initialize_for_square(
        self, size: int, dim: int, high: float = 10, low: float = -10
    ) -> torch.Tensor:
        """Initialize square box embeddings."""
        centers = (high - low) * torch.rand(size, dim, dtype=torch.float32) + low
        deltas = torch.ones(size, dim - 1) * 5  # One less dimension for square
        return torch.cat([centers, deltas], dim=-1)

    def _initialize_from_tsne_nd_boxes(
        self, nd_embeddings: torch.Tensor, size: int, delta_init: float = 5.0
    ) -> torch.Tensor:
        """Initialize 2D box embeddings from t-SNE projection of ND embeddings."""
        # Extract centers from the ND box embeddings
        centers_nd = torch.stack(
            [CenterDeltaBoxTensor.from_split(e).center for e in nd_embeddings]
        )

        # Compute 2D t-SNE projections
        perplexity = min(5, size // 4)
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, init="pca")
        centers_2d = tsne.fit_transform(centers_nd.detach().cpu().numpy())
        centers_2d = torch.tensor(centers_2d, dtype=torch.float32) / 10.0

        # Concatenate with fixed deltas
        deltas = torch.ones(centers_2d.shape[0], 1) * delta_init
        # deltas = torch.ones_like(centers_2d) * delta_init # this is incorrect
        embedded_2d = torch.cat([centers_2d, deltas], dim=-1)

        return embedded_2d

    def initialize_embeddings(
        self, size: int, dim: int = 2, nd_embeddings: Optional[torch.Tensor] = None
    ) -> torch.nn.Parameter:
        """Initialize box embeddings with optional t-SNE initialization."""
        if self.config.use_tsne and nd_embeddings is not None:
            return torch.nn.Parameter(
                self._initialize_from_tsne_nd_boxes(nd_embeddings, size)
            )
        elif self.config.use_square:
            return torch.nn.Parameter(self._initialize_for_square(size, dim, 10, -10))
        else:
            return torch.nn.Parameter(self._initialize(size, dim, 10, -10))

    def get_probability_dist(
        self, similarity_matrix: torch.Tensor, sigma: float = 0.5
    ) -> torch.Tensor:
        """Calculate probability distribution from similarity matrix."""
        size = similarity_matrix.shape[0]
        # Create a mask: True everywhere except diagonal
        mask = ~torch.eye(size, dtype=torch.bool, device=similarity_matrix.device)
        # Reshape to (n, n-1)
        similarity_matrix = similarity_matrix[mask].view(size, size - 1)
        similarity_matrix /= sigma
        denom = torch.logsumexp(similarity_matrix, dim=1, keepdim=True)
        print(f"similarity_matrix is {similarity_matrix}")
        print(f"exponentiated_shit similarity_matrix is {torch.exp(similarity_matrix)}")
        a = similarity_matrix - denom  # torch.log(probabilities)
        print(f"exponentiated_shit is {torch.exp(a)}")
        input()
        return a

    def get_probability_dist_target(
        self, similarity_matrix: torch.Tensor, sigma: float = 0.5
    ) -> torch.Tensor:
        """Calculate probability distribution from similarity matrix."""

        size = similarity_matrix.shape[0]
        # Create a mask: True everywhere except diagonal
        mask = ~torch.eye(size, dtype=torch.bool, device=similarity_matrix.device)
        # Reshape to (n, n-1)
        similarity_matrix = similarity_matrix[mask].view(size, size - 1)
        # similarity_matrix /= sigma
        # denom = torch.logsumexp(similarity_matrix, dim=1, keepdim=True)
        # a = similarity_matrix - denom # torch.log(probabilities)
        # return a

        # a = similarity_matrix - denom # torch.log(probabilities)
        # probabilities = torch.exp(a)
        perplexity = 50

        # do a search. for perplexity
        # Binary search for optimal sigma to achieve target perplexity
        log_prob_matrix = torch.zeros_like(similarity_matrix)
        tolerance = 1e-5
        max_iterations = 50

        # Process each row (datapoint) independently
        for i in range(size):
            # Extract similarities for point i (completely excluding self-similarity)
            similarities = similarity_matrix[i]

            # Binary search for optimal sigma
            sigma_low = 1e-20
            sigma_high = 1e3
            current_perplexity = 0

            for _ in range(max_iterations):
                sigma = (sigma_low + sigma_high) / 2.0

                # Calculate conditional probabilities with current sigma
                scaled_similarities = similarities / sigma
                log_sum_exp = torch.logsumexp(scaled_similarities, dim=0)
                log_probs = scaled_similarities - log_sum_exp
                probs = torch.exp(log_probs)

                # Calculate Shannon entropy: H(Pi) = -sum(p_j|i * log2(p_j|i))
                # Convert to log2 and handle zero probabilities
                log_probs_base2 = log_probs / torch.log(torch.tensor(2.0))
                entropy = -torch.sum(probs * log_probs_base2)

                # Calculate perplexity: Perp(Pi) = 2^H(Pi)
                current_perplexity = torch.pow(torch.tensor(2.0), entropy)

                # Check convergence
                if torch.abs(current_perplexity - perplexity) < tolerance:
                    break

                # Adjust search bounds
                if current_perplexity > perplexity:
                    sigma_high = sigma
                else:
                    sigma_low = sigma

            # Store the final log probabilities for this row (excluding diagonal)
            final_scaled_similarities = similarities / sigma
            final_log_sum_exp = torch.logsumexp(final_scaled_similarities, dim=0)
            final_log_probs = final_scaled_similarities - final_log_sum_exp

            log_prob_matrix[i] = final_log_probs

        # print(similarity_matrix)
        # print(log_prob_matrix)
        # input()

        return log_prob_matrix

    def get_probability_dist_target_exp(
        self, similarity_matrix: torch.Tensor, sigma: float = 0.5
    ) -> torch.Tensor:
        """Calculate probability distribution from similarity matrix."""

        size = similarity_matrix.shape[0]
        # Create a mask: True everywhere except diagonal
        mask = ~torch.eye(size, dtype=torch.bool, device=similarity_matrix.device)
        # Reshape to (n, n-1)
        similarity_matrix = similarity_matrix[mask].view(size, size - 1)

        row_means = torch.mean(similarity_matrix, dim=1, keepdim=True)
        normalized = similarity_matrix - row_means
        normalized = torch.exp(normalized)

        # denom = torch.logsumexp(normalized, dim=1, keepdim=True)
        perplexity = 50

        # do a search. for perplexity
        # Binary search for optimal sigma to achieve target perplexity
        log_prob_matrix = torch.zeros_like(similarity_matrix)
        tolerance = 1e-5
        max_iterations = 50

        # Process each row (datapoint) independently
        for i in range(size):
            # Extract similarities for point i (completely excluding self-similarity)
            similarities = similarity_matrix[i]

            # Binary search for optimal sigma
            sigma_low = 1e-20
            sigma_high = 1e3
            current_perplexity = 0

            for _ in range(max_iterations):
                sigma = (sigma_low + sigma_high) / 2.0

                # Calculate conditional probabilities with current sigma
                scaled_similarities = similarities / sigma
                log_sum_exp = torch.logsumexp(scaled_similarities, dim=0)
                log_probs = scaled_similarities - log_sum_exp
                probs = torch.exp(log_probs)

                # Calculate Shannon entropy: H(Pi) = -sum(p_j|i * log2(p_j|i))
                # Convert to log2 and handle zero probabilities
                log_probs_base2 = log_probs / torch.log(torch.tensor(2.0))
                entropy = -torch.sum(probs * log_probs_base2)

                # Calculate perplexity: Perp(Pi) = 2^H(Pi)
                current_perplexity = torch.pow(torch.tensor(2.0), entropy)

                # Check convergence
                if torch.abs(current_perplexity - perplexity) < tolerance:
                    break

                # Adjust search bounds
                if current_perplexity > perplexity:
                    sigma_high = sigma
                else:
                    sigma_low = sigma

            # Store the final log probabilities for this row (excluding diagonal)
            final_scaled_similarities = similarities / sigma
            final_log_sum_exp = torch.logsumexp(final_scaled_similarities, dim=0)
            final_log_probs = final_scaled_similarities - final_log_sum_exp

            log_prob_matrix[i] = final_log_probs

        return log_prob_matrix

    #NOTE: These two are just wrong. fix them

    # def get_probability_dist_log_normal_distance(
    #     self, similarity_matrix: torch.Tensor, sigma: float = 1.0
    # ) -> torch.Tensor:
    #     """Calculate normal probability distribution from similarity matrix in a row-wise manner. Use distance.
    #     Me thinks this is the only correct version"""
    #     size = similarity_matrix.shape[0]
    #     mask = torch.eye(size, size).bool()
    #
    #     similarity_matrix = similarity_matrix.masked_fill(mask, 0)
    #
    #     # row_mins, _ = torch.mean(similarity_matrix, dim=1, keepdim=True)
    #     row_mins = torch.mean(similarity_matrix, dim=1, keepdim=True)
    #     normalized = (similarity_matrix - row_mins) / 1.0
    #     normalized = torch.exp(normalized)
    #     distance = 1 - normalized
    #
    #     normalized = normalized.masked_fill(mask, -1e31)
    #
    #     denom = torch.logsumexp(normalized, dim=1, keepdim=True)
    #     probabilities = normalized - denom
    #
    #     return probabilities
    #
    # def get_probability_dist_log_normal(
    #     self, similarity_matrix: torch.Tensor, sigma: float = 1.0
    # ) -> torch.Tensor:
    #     """Calculate normal probability distribution from similarity matrix in a row-wise manner."""
    #     size = similarity_matrix.shape[0]
    #     # Create a mask: True everywhere except diagonal
    #     mask = ~torch.eye(size, dtype=torch.bool, device=similarity_matrix.device)
    #     similarity_matrix = similarity_matrix[mask].view(size, size - 1)
    #
    #     row_means = torch.mean(similarity_matrix, dim=1, keepdim=True)
    #     normalized = similarity_matrix - row_means
    #     normalized = torch.exp(normalized)
    #
    #     denom = torch.logsumexp(normalized, dim=1, keepdim=True)
    #     probabilities = normalized - denom
    #
    #     return probabilities

    def get_probability_dist_log_student_t(
        self, similarity_matrix: torch.Tensor, sigma: float = 1.0, nu: float = 1.0
    ) -> torch.Tensor:
        """Calculate Student-t probability distribution from similarity matrix in a row-wise manner."""
        size = similarity_matrix.shape[0]
        mask = torch.eye(size, size).bool()
        similarity_matrix = similarity_matrix.masked_fill(mask, 0)

        row_means = torch.mean(similarity_matrix, dim=1, keepdim=True)
        normalized = similarity_matrix - row_means  # Use sigma

        # Clip to prevent overflow
        # normalized = torch.clamp(normalized, min=-10, max=10)
        # normalized
        normalized = torch.exp(normalized)

        # Proper Student-t (simplified version)
        student_t_values = torch.pow(1 + normalized, -1)
        # student_t_values = 1 / (1 + normalized)
        student_t_values = student_t_values.masked_fill(mask, 0)

        # Add small epsilon to prevent division by zero
        denom = torch.sum(student_t_values, dim=1, keepdim=True) + 1e-10
        probabilities = student_t_values / denom

        # Add epsilon before log to prevent log(0)
        return torch.log(probabilities + 1e-10)

    def get_probability_dist_flattened(
        self, similarity_matrix: torch.Tensor, sigma: float = 1.0
    ) -> torch.Tensor:
        """Calculate flattened probability distribution."""
        size = similarity_matrix.shape[0]
        mask = torch.eye(size, size).bool()
        similarity_matrix.masked_fill_(mask, -1e31)
        similarity_matrix /= sigma
        denom = torch.logsumexp(similarity_matrix.flatten(), dim=0)
        return similarity_matrix - denom

    def get_probability_dist_joint(
        self, similarity_matrix: torch.Tensor, sigma: float = 0.5
    ) -> torch.Tensor:
        """Calculate joint probability distribution."""
        prob_dist = self.get_probability_dist(similarity_matrix, sigma)
        conditional_sum = torch.logsumexp(
            torch.stack([prob_dist, prob_dist.T]), dim=0, keepdim=False
        )
        joint_distribution = conditional_sum - torch.log(
            torch.tensor(2.0 * similarity_matrix.shape[0])
        )
        return joint_distribution

    def optimize_embeddings(
        self,
        small_dim_embeddings: torch.nn.Parameter,
        target_prob_intersection: torch.Tensor,
        target_prob_entailment: torch.Tensor,
    ) -> torch.nn.Parameter:
        """Optimize box embeddings using KL divergence."""
        optimizer = optim.AdamW([small_dim_embeddings], lr=self.config.learning_rate)
        loss_fn = KLDivLoss(reduction="batchmean", log_target=True)

        for epoch in range(self.config.num_epochs):
            optimizer.zero_grad()

            # Forward pass
            small_dim_similarity = self.intersection_function(
                small_dim_embeddings,
                small_dim_embeddings,
                volume_temp=1,
                # intersection_temp=1e-1,
            )

            small_dim_similarity_entailment = self.entailment_function(
                small_dim_embeddings,
                small_dim_embeddings,
                volume_temp=1,
                # intersection_temp=1e-1,
            )

            # Calculate probability distributions
            if self.config.use_joint:
                actual_prob = self.get_probability_dist_joint(
                    small_dim_similarity, sigma=self.config.sigma_two_d
                )
            elif self.config.use_flattened_intersection:
                actual_prob = self.get_probability_dist_flattened(
                    small_dim_similarity, sigma=self.config.sigma_two_d
                )
            else:
                # actual_prob = self.get_probability_dist_log_student_t(
                #     small_dim_similarity, sigma=self.config.sigma_two_d
                # )
                # actual_prob = self.get_probability_dist_log_normal(
                #     small_dim_similarity, sigma=self.config.sigma_two_d
                # )
                actual_prob = self.get_probability_dist(
                    small_dim_similarity, sigma=self.config.sigma_two_d
                )

            if self.config.use_flattened_entailment:
                actual_prob_entailment = self.get_probability_dist_flattened(
                    small_dim_similarity_entailment, sigma=self.config.sigma_two_d
                )
            else:
                # actual_prob_entailment = self.get_probability_dist(
                #     small_dim_similarity_entailment, sigma=self.config.sigma_two_d
                # )

                #WARNING: remember to change this back
                actual_prob_entailment = self.get_probability_dist(
                    small_dim_similarity_entailment, 1.0
                )

            # Calculate loss
            loss = self.config.intersection_factor * loss_fn(
                actual_prob, target_prob_intersection
            ) + self.config.entailment_factor * loss_fn(
                actual_prob_entailment, target_prob_entailment
            )

            # Check for NaN
            if torch.isnan(loss):
                print(f"Epoch {epoch}: Loss is NaN. Stopping training.")
                break

            loss.backward()
            optimizer.step()

            if epoch % 10 == 0 or epoch == self.config.num_epochs - 1:
                print(f"Epoch {epoch}: loss = {loss.item():.6f}")

        return small_dim_embeddings


class BaseDatasetLoader:
    """Base class for dataset loading operations."""

    def __init__(self, config: BaseConfig):
        self.config = config

    def _change_dataset_format(self, sample):
        """Transform UltraFeedback sample format."""
        temp = None
        for i in sample["completions"]:
            if i["model"] == self.config.required_model:
                temp = i
                break
        assert temp is not None
        sample["anchor"] = sample["instruction"]
        sample["positive"] = temp["response"]
        sample["score"] = temp["overall_score"]
        return sample

    def _preprocess_wild_chat(self, sample):
        """Transform WildChat sample format."""
        sample["instruction"] = sample["conversation"][0]["content"]
        return sample


class CorrelationCalculator:
    """Calculates various correlation statistics."""

    @staticmethod
    def get_correlation_stats(
        low_dim_volumes: List[float],
        high_dim_volumes: List[float],
        all_similarity: torch.Tensor,
        small_dim_similarity: torch.Tensor,
        all_similarity_entailment: torch.Tensor,
        small_dim_similarity_entailment: torch.Tensor,
        small_embeddings,
    ) -> Dict[str, float]:
        """Calculate comprehensive correlation statistics."""

        # Volume correlations
        pearson_vol, _ = pearsonr(low_dim_volumes, high_dim_volumes)
        spearman_vol, _ = spearmanr(low_dim_volumes, high_dim_volumes)

        # Similarity matrix correlations
        pearson_sim, _ = pearsonr(
            all_similarity.flatten(), small_dim_similarity.detach().flatten()
        )
        spearman_sim, _ = spearmanr(
            all_similarity.flatten(), small_dim_similarity.detach().flatten()
        )

        # Entailment matrix correlations
        pearson_ent, _ = pearsonr(
            all_similarity_entailment.flatten(),
            small_dim_similarity_entailment.detach().flatten(),
        )
        spearman_ent, _ = spearmanr(
            all_similarity_entailment.flatten(),
            small_dim_similarity_entailment.detach().flatten(),
        )

        # get clustering stats
        # get all the centers. get the overall center. then use 2 * delta to normalize?
        CorrelationCalculator.get_clustering_stats(small_embeddings)

        stats = {
            "pearson_volume": pearson_vol,
            "spearman_volume": spearman_vol,
            "pearson_similarity": pearson_sim,
            "spearman_similarity": spearman_sim,
            "pearson_entailment": pearson_ent,
            "spearman_entailment": spearman_ent,
        }

        return stats

    @staticmethod
    def get_clustering_stats(data):
        all_centers = []
        all_deltas = []
        data = [CenterScalarDeltaBoxTensor.from_split(i) for i in data]
        for i in data:
            all_centers.append(i.center)
            all_deltas.append(2 * i.delta)

        all_centers_stacked = torch.stack(all_centers)
        overall_mean = torch.mean(all_centers_stacked, dim=0)
        overall_deltas = torch.sum(torch.stack(all_deltas))

        # Calculate distances from overall_mean to all centers
        distances = torch.norm(all_centers_stacked - overall_mean, dim=1)

        # Normalize distances by overall deltas
        normalized_distances = distances / overall_deltas

        print(f"Overall mean: {overall_mean}")
        print(f"Overall deltas: {overall_deltas}")
        # print(f"Distances from overall mean: {distances}")
        # print(f"Normalized distances: {normalized_distances}")
        print(f"Sum normalized distance: {torch.sum(normalized_distances):.6f}")

        return {
            "overall_mean": overall_mean,
            "overall_deltas": overall_deltas,
            "distances": distances,
            "normalized_distances": normalized_distances,
            "sum": torch.sum(normalized_distances).item(),
        }

    @staticmethod
    def print_correlation_stats(
        stats: Dict[str, float],
        all_similarity_entailment=None,
        small_dim_similarity_entailment=None,
        all_similarity=None,
        small_dim_similarity=None,
    ):
        """Print comprehensive correlation statistics in a formatted way."""
        print("\n" + "=" * 60)
        print("COMPREHENSIVE CORRELATION STATISTICS")
        print("=" * 60)

        # Basic correlation stats
        print("Volume Correlations:")
        print(f"  Pearson:  {stats['pearson_volume']:.6f}")
        print(f"  Spearman: {stats['spearman_volume']:.6f}")
        print("\nSimilarity Matrix Correlations:")
        print(f"  Pearson:  {stats['pearson_similarity']:.6f}")
        print(f"  Spearman: {stats['spearman_similarity']:.6f}")
        print("\nEntailment Matrix Correlations:")
        print(f"  Pearson:  {stats['pearson_entailment']:.6f}")
        print(f"  Spearman: {stats['spearman_entailment']:.6f}")

        # Additional detailed metrics if provided
        if all(
            [
                x is not None
                for x in [
                    all_similarity_entailment,
                    small_dim_similarity_entailment,
                    all_similarity,
                    small_dim_similarity,
                ]
            ]
        ):
            print("\n" + "-" * 40)
            print("DETAILED RANKING METRICS")
            print("-" * 40)

            # Ranking analysis for entailment
            sort_indices = np.argsort(all_similarity_entailment)
            reordered_list2 = np.array(small_dim_similarity_entailment)[sort_indices]
            x_positions = np.arange(1, len(all_similarity_entailment) + 1)
            y_rankings = rankdata(reordered_list2, method="min")

            plt.scatter(all_similarity_entailment, small_dim_similarity_entailment)
            plt.show()

            # Mean Absolute Deviation (MAD)
            mad = np.mean(np.abs(x_positions - y_rankings))
            print(f"Mean Absolute Deviation: {mad:.3f}")
            print("  (Average absolute difference between positions and rankings)")

            # Root Mean Square Error (RMSE)
            rmse = np.sqrt(np.mean((x_positions - y_rankings) ** 2))
            print(f"Root Mean Square Error: {rmse:.3f}")
            print("  (Square root of average squared differences)")

            # Kendall's Tau for both similarity types
            try:
                import scipy.stats

                tau_intersection, _ = scipy.stats.kendalltau(
                    all_similarity.flatten(),
                    small_dim_similarity.detach().flatten(),
                )
                print(f"Kendall's Tau (Intersection): {tau_intersection:.3f}")

                tau_entailment, _ = scipy.stats.kendalltau(
                    all_similarity_entailment.flatten(),
                    small_dim_similarity_entailment.detach().flatten(),
                )
                print(f"Kendall's Tau (Entailment): {tau_entailment:.3f}")
                print("  (Measures ordinal association, 1.0 = perfect agreement)")

            except ImportError:
                print("Kendall's Tau: scipy not available")

            # Normalized difference (0 to 1 scale)
            max_possible_diff = np.sum(np.abs(x_positions - x_positions[::-1]))
            actual_diff = np.sum(np.abs(x_positions - y_rankings))
            normalized_diff = actual_diff / max_possible_diff
            print(f"Normalized Difference between rankings: {normalized_diff:.3f}")
            print("  (0.0 = identical, 1.0 = maximally different)")

        print("=" * 60)


class HTMLGenerator:
    """Generates HTML visualization files."""

    @staticmethod
    def _create_base_html_template(
        points_json: List[Dict],
        visualization_type: str,
        total_points: int,
        initial_max_boxes: int = 100,
        seed: int = 42,
    ) -> str:
        """Create the base HTML template with common structure."""
        # Prepare JSON with proper escaping for HTML embedding
        points_json_str = json.dumps(points_json, ensure_ascii=True)
        points_json_str = points_json_str.replace("</script>", "<\\/script>")

        return f"""<!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Rectangle Data Visualization</title>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js"></script>
        <style>
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
            }}

            .container {{
                max-width: 1200px;
                margin: 0 auto;
                background: rgba(255, 255, 255, 0.95);
                border-radius: 20px;
                padding: 30px;
                box-shadow: 0 20px 60px rgba(0, 0, 0, 0.2);
            }}

            h1 {{
                text-align: center;
                color: #2c3e50;
                margin-bottom: 30px;
                font-size: 2.5em;
                font-weight: 300;
            }}

            .chart-container {{
                background: white;
                border-radius: 15px;
                padding: 20px;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
                margin-bottom: 30px;
            }}

            .tooltip {{
                position: absolute;
                background: rgba(0, 0, 0, 0.9);
                color: white;
                padding: 12px;
                border-radius: 8px;
                font-size: 14px;
                pointer-events: none;
                opacity: 0;
                transition: opacity 0.3s;
                max-width: 400px;
                z-index: 1000;
            }}

            .tooltip strong {{
                color: #64b5f6;
            }}

            .axis {{
                font-size: 12px;
                color: #666;
            }}

            .axis-label {{
                font-size: 14px;
                font-weight: 500;
                fill: #333;
            }}

            .grid line {{
                stroke: #e0e0e0;
                stroke-dasharray: 2,2;
            }}

            .grid path {{
                stroke-width: 0;
            }}

            .rectangle {{
                cursor: pointer;
                transition: all 0.3s ease;
                stroke: #333;
                stroke-width: 1;
            }}

            .rectangle:hover {{
                stroke: #000;
                stroke-width: 3;
                filter: brightness(1.1);
            }}

            .stats {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                margin-top: 20px;
            }}

            .stat-card {{
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 20px;
                border-radius: 10px;
                text-align: center;
            }}

            .stat-value {{
                font-size: 2em;
                font-weight: bold;
                margin-bottom: 5px;
            }}

            .stat-label {{
                font-size: 0.9em;
                opacity: 0.9;
            }}

            .zoom-controls {{
                position: absolute;
                top: 10px;
                right: 10px;
                display: flex;
                gap: 5px;
                align-items: center;
            }}

            .zoom-btn {{
                background: #667eea;
                color: white;
                border: none;
                border-radius: 5px;
                width: 30px;
                height: 30px;
                cursor: pointer;
                font-size: 16px;
                font-weight: bold;
            }}

            .zoom-info {{
                background: rgba(0, 0, 0, 0.7);
                color: white;
                padding: 5px 10px;
                border-radius: 5px;
                font-size: 12px;
            }}

            .legend {{
                position: absolute;
                bottom: 10px;
                right: 10px;
                background: rgba(255, 255, 255, 0.9);
                padding: 15px;
                border-radius: 10px;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.2);
                font-size: 12px;
                max-width: 200px;
            }}

            .legend-title {{
                font-weight: bold;
                margin-bottom: 10px;
                font-size: 14px;
            }}

            .legend-item {{
                display: flex;
                align-items: center;
                margin-bottom: 5px;
            }}

            .legend-color {{
                width: 20px;
                height: 15px;
                margin-right: 8px;
                border: 1px solid #333;
            }}

            .legend-opacity {{
                margin-top: 10px;
                padding-top: 10px;
                border-top: 1px solid #ddd;
            }}

            .display-controls {{
                position: absolute;
                bottom: 10px;
                left: 10px;
                background: rgba(255, 255, 255, 0.95);
                padding: 15px;
                border-radius: 10px;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.2);
                font-size: 12px;
                display: flex;
                flex-direction: column;
                gap: 10px;
            }}

            .control-group {{
                display: flex;
                align-items: center;
                gap: 8px;
            }}

            .control-group label {{
                font-weight: bold;
                min-width: 70px;
            }}

            #box-count-slider {{
                width: 120px;
            }}

            #box-count-display {{
                font-weight: bold;
                color: #667eea;
                min-width: 30px;
            }}

            .control-btn {{
                background: #667eea;
                color: white;
                border: none;
                border-radius: 5px;
                width: 30px;
                height: 30px;
                cursor: pointer;
                font-size: 16px;
            }}

            .control-btn:hover {{
                background: #5a6fd8;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Rectangle Data Visualization</h1>

            <div class="chart-container">
                <div id="chart" style="position: relative;">
                    <div class="zoom-controls">
                        <button class="zoom-btn" id="zoom-in" title="Zoom In">+</button>
                        <button class="zoom-btn" id="zoom-out" title="Zoom Out">−</button>
                        <button class="zoom-btn" id="reset-zoom" title="Reset Zoom">⌂</button>
                        <div class="zoom-info" id="zoom-info">Zoom: 1x</div>
                    </div>
                    <div class="display-controls">
                        <div class="control-group">
                            <label for="box-count-slider">Show Boxes:</label>
                            <input type="range" id="box-count-slider" min="10" max="{min(total_points, 500)}" value="{min(initial_max_boxes, total_points)}" step="10">
                            <span id="box-count-display">{min(initial_max_boxes, total_points)}</span>
                        </div>
                        <div class="control-group">
                            <button id="shuffle-btn" class="control-btn" title="Shuffle Selection">🎲</button>
                        </div>
                    </div>
                    {HTMLGenerator._get_legend_html(visualization_type)}
                </div>
            </div>

            <div class="stats" id="stats"></div>
        </div>

        <div class="tooltip" id="tooltip"></div>

        <script>
            // Data points from Python
            const points = {points_json_str};

            // Set up dimensions and margins
            const margin = {{top: 40, right: 60, bottom: 60, left: 60}};
            const width = 900 - margin.left - margin.right;
            const height = 700 - margin.top - margin.bottom;

            // Create SVG
            const svg = d3.select("#chart")
                .append("svg")
                .attr("width", width + margin.left + margin.right)
                .attr("height", height + margin.top + margin.bottom);

            const container = svg.append("g")
                .attr("transform", `translate(${{margin.left}},${{margin.top}})`);

            // Create a clipping path
            svg.append("defs").append("clipPath")
                .attr("id", "clip")
                .append("rect")
                .attr("width", width)
                .attr("height", height)
                .attr("transform", `translate(${{margin.left}},${{margin.top}})`);

            const g = container.append("g")
                .attr("clip-path", "url(#clip)");

            // Define zoom behavior with reduced sensitivity
            const zoom = d3.zoom()
                .scaleExtent([0.5, 8])
                .wheelDelta(function(event) {{
                    return -event.deltaY * 0.002;
                }})
                .on("zoom", function(event) {{
                    const transform = event.transform;
                    g.attr("transform", transform);

                    // Update zoom info
                    d3.select("#zoom-info").text(`Zoom: ${{transform.k.toFixed(1)}}x`);

                    // Update axes with zoom
                    const newXScale = transform.rescaleX(xScale);
                    const newYScale = transform.rescaleY(yScale);

                    container.select(".x-axis").call(d3.axisBottom(newXScale));
                    container.select(".y-axis").call(d3.axisLeft(newYScale));

                    // Update grid
                    container.select(".x-grid").call(d3.axisBottom(newXScale).tickSize(-height).tickFormat(""));
                    container.select(".y-grid").call(d3.axisLeft(newYScale).tickSize(-width).tickFormat(""));
                }});

            // Apply zoom to SVG
            svg.call(zoom);

            // Extract all x and y coordinates for scaling
            const allX = points.flatMap(d => [d.coords[0][0], d.coords[1][0]]);
            const allY = points.flatMap(d => [d.coords[0][1], d.coords[1][1]]);

            // Calculate extents
            const xExtent = d3.extent(allX);
            const yExtent = d3.extent(allY);
            const xRange = xExtent[1] - xExtent[0];
            const yRange = yExtent[1] - yExtent[0];

            // Add padding factor (1.0 = no padding, 1.2 = 20% padding, etc.)
            const paddingFactor = 1.0;

            // Calculate scale to maintain aspect ratio (equal scale for x and y)
            const dataAspectRatio = xRange / yRange;
            const svgAspectRatio = width / height;

            let xDomain, yDomain;

            if (dataAspectRatio > svgAspectRatio) {{
                // Data is wider than SVG, fit to width
                const xCenter = (xExtent[0] + xExtent[1]) / 2;
                const xHalfRange = (xRange * paddingFactor) / 2;
                xDomain = [xCenter - xHalfRange, xCenter + xHalfRange];

                const yCenter = (yExtent[0] + yExtent[1]) / 2;
                const yHalfRange = (xRange * paddingFactor) / svgAspectRatio / 2;
                yDomain = [yCenter - yHalfRange, yCenter + yHalfRange];
            }} else {{
                // Data is taller than SVG, fit to height
                const yCenter = (yExtent[0] + yExtent[1]) / 2;
                const yHalfRange = (yRange * paddingFactor) / 2;
                yDomain = [yCenter - yHalfRange, yCenter + yHalfRange];

                const xCenter = (xExtent[0] + xExtent[1]) / 2;
                const xHalfRange = (yRange * paddingFactor) * svgAspectRatio / 2;
                xDomain = [xCenter - xHalfRange, xCenter + xHalfRange];
            }}

            // Create scales with equal scaling factors
            const xScale = d3.scaleLinear()
                .domain(xDomain)
                .range([0, width])
                .nice();

            const yScale = d3.scaleLinear()
                .domain(yDomain)
                .range([height, 0])
                .nice();

            {HTMLGenerator._get_color_scale_js(visualization_type)}

            // Opacity scale based on volume (higher volume = more transparent)
            const volumeExtent = d3.extent(points, d => d.volume);
            const opacityScale = d3.scaleLinear()
                .domain(volumeExtent)
                .range([0.9, 0.3]) // Lower volume = more opaque, higher volume = more transparent
                .clamp(true);

            {HTMLGenerator._get_color_function_js(visualization_type)}

            // Function to get opacity based on volume
            const getOpacity = (d) => {{
                return opacityScale(d.volume);
            }};

            // Add grid
            const xGrid = d3.axisBottom(xScale)
                .tickSize(-height)
                .tickFormat("");

            const yGrid = d3.axisLeft(yScale)
                .tickSize(-width)
                .tickFormat("");

            container.append("g")
                .attr("class", "grid x-grid")
                .attr("transform", `translate(0,${{height}})`)
                .call(xGrid);

            container.append("g")
                .attr("class", "grid y-grid")
                .call(yGrid);

            // Add axes
            container.append("g")
                .attr("class", "axis x-axis")
                .attr("transform", `translate(0,${{height}})`)
                .call(d3.axisBottom(xScale));

            container.append("g")
                .attr("class", "axis y-axis")
                .call(d3.axisLeft(yScale));

            // Add axis labels
            container.append("text")
                .attr("class", "axis-label")
                .attr("transform", `translate(${{width/2}}, ${{height + 40}})`)
                .style("text-anchor", "middle")
                .text("X Coordinate");

            container.append("text")
                .attr("class", "axis-label")
                .attr("transform", "rotate(-90)")
                .attr("y", 0 - margin.left)
                .attr("x", 0 - (height / 2))
                .attr("dy", "1em")
                .style("text-anchor", "middle")
                .text("Y Coordinate");

            // Create tooltip
            const tooltip = d3.select("#tooltip");

            // Add rectangles
            const rectangles = g.selectAll(".rectangle")
                .data(points.sort((a, b) => b.volume - a.volume)) // Sort by volume (largest first for proper layering)
                .enter()
                .append("rect")
                .attr("class", "rectangle")
                .attr("x", d => xScale(d.coords[0][0])) // x1 (bottom-left x)
                .attr("y", d => yScale(d.coords[1][1])) // y2 (top-right y, inverted for SVG)
                .attr("width", d => Math.abs(xScale(d.coords[1][0]) - xScale(d.coords[0][0]))) // x2 - x1
                .attr("height", d => Math.abs(yScale(d.coords[0][1]) - yScale(d.coords[1][1]))) // y2 - y1
                .attr("fill", d => getColor(d))
                .attr("stroke", "#333")
                .attr("stroke-width", 0.5)
                .attr("opacity", 0)
                .on("mouseover", function(event, d) {{
                    d3.select(this)
                        .transition()
                        .duration(200)
                        .attr("opacity", Math.min(getOpacity(d) + 0.3, 1.0)) // Increase opacity on hover
                        .attr("stroke-width", 2);

                    tooltip
                        .style("opacity", 1)
                        .html(`
                            <strong>Bottom-Left:</strong> (${{d.coords[0][0].toFixed(3)}}, ${{d.coords[0][1].toFixed(3)}})<br>
                            <strong>Top-Right:</strong> (${{d.coords[1][0].toFixed(3)}}, ${{d.coords[1][1].toFixed(3)}})<br>
                            <strong>Width:</strong> ${{(d.coords[1][0] - d.coords[0][0]).toFixed(3)}}<br>
                            <strong>Height:</strong> ${{(d.coords[1][1] - d.coords[0][1]).toFixed(3)}}<br>
                            <strong>Volume:</strong> ${{d.volume.toFixed(6)}}<br>
                            <strong>Prompt:</strong> ${{d.prompt.replace(/</g, '&lt;').replace(/>/g, '&gt;')}}<br>
                            <strong>Score:</strong> ${{d.score}}
                        `)
                        .style("left", (event.pageX + 10) + "px")
                        .style("top", (event.pageY - 10) + "px");
                }})
                .on("mouseout", function(event, d) {{
                    d3.select(this)
                        .transition()
                        .duration(200)
                        .attr("opacity", getOpacity(d))
                        .attr("stroke-width", 0.5);

                    tooltip.style("opacity", 0);
                }});

            // Initialize with seeded random selection
            let currentSeed = {seed};
            let visibleIndices = [];

            // Function to shuffle array using seeded random
            function seededShuffle(array, seed) {{
                const rng = function(seed) {{
                    let x = Math.sin(seed) * 10000;
                    return x - Math.floor(x);
                }};

                let shuffled = [...array];
                for (let i = shuffled.length - 1; i > 0; i--) {{
                    const j = Math.floor(rng(seed + i) * (i + 1));
                    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
                }}
                return shuffled;
            }}

            // Function to update visible rectangles
            function updateVisibleRectangles(maxCount) {{
                const allIndices = points.map((d, i) => i);
                const shuffledIndices = seededShuffle(allIndices, currentSeed);
                visibleIndices = shuffledIndices.slice(0, maxCount);

                rectangles.style("opacity", (d, i) => {{
                    return visibleIndices.includes(i) ? getOpacity(points[i]) : 0;
                }});


                // Update statistics for visible rectangles
                updateStatistics(maxCount);
            }}

            // Function to update statistics based on visible rectangles
            function updateStatistics(displayCount) {{
                const visiblePoints = points.filter((d, i) => visibleIndices.includes(i));
                const stats = {{
                    totalRects: visiblePoints.length,
                    totalOriginal: points.length,
                    avgVolume: visiblePoints.length > 0 ? d3.mean(visiblePoints, d => d.volume).toFixed(6) : "0.000000",
                    maxVolume: visiblePoints.length > 0 ? d3.max(visiblePoints, d => d.volume).toFixed(6) : "0.000000",
                    minVolume: visiblePoints.length > 0 ? d3.min(visiblePoints, d => d.volume).toFixed(6) : "0.000000",
                    avgWidth: visiblePoints.length > 0 ? d3.mean(visiblePoints, d => d.coords[1][0] - d.coords[0][0]).toFixed(3) : "0.000",
                    avgHeight: visiblePoints.length > 0 ? d3.mean(visiblePoints, d => d.coords[1][1] - d.coords[0][1]).toFixed(3) : "0.000"
                }};

                const statCards = [
                    {{label: "Total Available", value: stats.totalOriginal}},
                    {{label: "Random Sample", value: stats.totalRects}},
                    {{label: "Average Volume", value: stats.avgVolume}},
                    {{label: "Max Volume", value: stats.maxVolume}},
                    {{label: "Min Volume", value: stats.minVolume}},
                    {{label: "Average Width", value: stats.avgWidth}},
                    {{label: "Average Height", value: stats.avgHeight}}
                ];

                // Clear and rebuild stats
                d3.select("#stats").selectAll("*").remove();
                statCards.forEach(stat => {{
                    d3.select("#stats").append("div")
                        .attr("class", "stat-card")
                        .html(`
                            <div class="stat-value">${{stat.value}}</div>
                            <div class="stat-label">${{stat.label}}</div>
                        `);
                }});
            }}

            // Initialize which rectangles should be visible
            const initialCount = Math.min({initial_max_boxes}, points.length);
            updateVisibleRectangles(initialCount);

            // Slider control
            d3.select("#box-count-slider").on("input", function() {{
                const count = +this.value;
                d3.select("#box-count-display").text(count);
                updateVisibleRectangles(count);
            }});

            // Shuffle button
            d3.select("#shuffle-btn").on("click", function() {{
                currentSeed = Math.random() * 10000;
                const count = +d3.select("#box-count-slider").property("value");
                updateVisibleRectangles(count);
            }});

            // Zoom control buttons with reduced zoom steps
            d3.select("#zoom-in").on("click", function() {{
                svg.transition().call(zoom.scaleBy, 1.2);
            }});

            d3.select("#zoom-out").on("click", function() {{
                svg.transition().call(zoom.scaleBy, 1 / 1.2);
            }});

            d3.select("#reset-zoom").on("click", function() {{
                svg.transition().call(zoom.transform, d3.zoomIdentity);
            }});

            // Calculate and display statistics
            const stats = {{
                totalRects: points.length,
                avgVolume: points.length > 0 ? d3.mean(points, d => d.volume).toFixed(6) : "0.000000",
                maxVolume: points.length > 0 ? d3.max(points, d => d.volume).toFixed(6) : "0.000000",
                minVolume: points.length > 0 ? d3.min(points, d => d.volume).toFixed(6) : "0.000000",
                avgWidth: points.length > 0 ? d3.mean(points, d => d.coords[1][0] - d.coords[0][0]).toFixed(3) : "0.000",
                avgHeight: points.length > 0 ? d3.mean(points, d => d.coords[1][1] - d.coords[0][1]).toFixed(3) : "0.000"
            }};

            const statsContainer = d3.select("#stats");

            const statCards = [
                {{label: "Total Rectangles", value: stats.totalRects}},
                {{label: "Average Volume", value: stats.avgVolume}},
                {{label: "Max Volume", value: stats.maxVolume}},
                {{label: "Min Volume", value: stats.minVolume}},
                {{label: "Average Width", value: stats.avgWidth}},
                {{label: "Average Height", value: stats.avgHeight}}
            ];

            statCards.forEach(stat => {{
                statsContainer.append("div")
                    .attr("class", "stat-card")
                    .html(`
                        <div class="stat-value">${{stat.value}}</div>
                        <div class="stat-label">${{stat.label}}</div>
                    `);
            }});

            // Add title
            svg.append("text")
                .attr("x", (width + margin.left + margin.right) / 2)
                .attr("y", 25)
                .attr("text-anchor", "middle")
                .style("font-size", "18px")
                .style("font-weight", "bold")
                .style("fill", "#333")
                .text("Interactive Rectangle Visualization - Score Colors & Volume Transparency");
        </script>
    </body>
    </html>"""

    @staticmethod
    def _get_legend_html(visualization_type: str) -> str:
        """Get legend HTML based on visualization type."""
        if visualization_type == "score":
            return """<div class="legend">
                        <div class="legend-title">Legend</div>
                        <div class="legend-item">
                            <div class="legend-color" style="background: #ff0000;"></div>
                            <span>Score: 0 (Red)</span>
                        </div>
                        <div class="legend-item">
                            <div class="legend-color" style="background: #8000ff;"></div>
                            <span>Score: 5 (Purple)</span>
                        </div>
                        <div class="legend-item">
                            <div class="legend-color" style="background: #0000ff;"></div>
                            <span>Score: 10 (Blue)</span>
                        </div>
                        <div class="legend-opacity">
                            <strong>Transparency:</strong><br>
                            Higher volume = More transparent<br>
                            Lower volume = More opaque
                        </div>
                    </div>"""
        else:  # dataset type
            return """<div class="legend">
                        <div class="legend-title">Dataset Legend</div>
                        <div class="legend-item">
                            <div class="legend-color" style="background: #2E86AB;"></div>
                            <span>UltraFeedback Dataset</span>
                        </div>
                        <div class="legend-item">
                            <div class="legend-color" style="background: #F24236;"></div>
                            <span>Wild Chat</span>
                        </div>
                        <div class="legend-item">
                            <div class="legend-color" style="background: #28A745;"></div>
                            <span>hierarchical</span>
                        </div>
                        <div class="legend-item">
                            <div class="legend-color" style="background: #FFC107;"></div>
                            <span>WildBench</span>
                        </div>
                        <div class="legend-opacity">
                            <strong>Transparency:</strong><br>
                            Higher volume = More transparent<br>
                            Lower volume = More opaque
                        </div>
                    </div>"""

    @staticmethod
    def _get_color_scale_js(visualization_type: str) -> str:
        """Get color scale JavaScript based on visualization type."""
        if visualization_type == "score":
            return """// Color scale based on score (red to blue, 0 to 10)
            const scoreColorScale = d3.scaleLinear()
                .domain([0, 5, 10])
                .range(["#ff0000", "#8000ff", "#0000ff"]); // Red to Purple to Blue"""
        else:  # dataset type
            return """// Color scale for different datasets
            const datasetColorScale = d3.scaleOrdinal()
                .domain(["UltraFeedback", "wild_chat", "hierarchical", "wildbench"])
                .range(["#2E86AB", "#F24236", "#28A745", "#FFC107"]); // Blue, Red, Green, Yellow"""

    @staticmethod
    def _get_color_function_js(visualization_type: str) -> str:
        """Get color function JavaScript based on visualization type."""
        if visualization_type == "score":
            return """// Function to get color based on score
            const getColor = (d) => {
                return scoreColorScale(d.score);
            };"""
        else:  # dataset type
            return """// Function to get color based on dataset
            const getColor = (d) => {
                return datasetColorScale(d.dataset);
            };"""

    @staticmethod
    def create_score_visualization(
        points: List[Dict],
        model_name: str,
        max_boxes: Optional[int] = 100,
        seed: int = 42,
    ) -> str:
        """Create HTML visualization with score-based coloring."""
        # Prepare all points for the visualization (no pre-sampling)
        points_json = []
        for i, point in enumerate(points):
            points_json.append(
                {
                    "coords": [list(point["coords"][0]), list(point["coords"][1])],
                    "prompt": str(point["prompt"]),
                    "volume": float(point["volume"]),
                    "score": float(point["score"]),
                    "index": i,  # Add index for shuffling
                }
            )

        return HTMLGenerator._create_base_html_template(
            points_json, "score", len(points), max_boxes, seed
        )

    @staticmethod
    def create_dataset_visualization(
        points: List[Dict],
        model_name: str,
        max_boxes: Optional[int] = 100,
        seed: int = 42,
    ) -> str:
        """Create HTML visualization with dataset-based coloring."""
        # Prepare all points for the visualization (no pre-sampling)
        points_json = []
        for i, point in enumerate(points):
            points_json.append(
                {
                    "coords": [list(point["coords"][0]), list(point["coords"][1])],
                    "prompt": str(point["prompt"]),
                    "volume": float(point["volume"]),
                    "dataset": str(point["dataset"]),
                    "index": i,  # Add index for shuffling
                }
            )

        return HTMLGenerator._create_base_html_template(
            points_json, "dataset", len(points), max_boxes, seed
        )
