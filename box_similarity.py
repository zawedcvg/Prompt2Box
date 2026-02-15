import torch
import torch.nn.functional as F
from sentence_transformers import util

from box.box_wrapper import CenterDeltaBoxTensor, CenterScalarDeltaBoxTensor


def join_volume_batched(
    sentence1_embeddings,
    sentence2_embeddings,
    volume_temp=1.0,
):
    """
    Compute pairwise join (union bounding box) volumes in batched form.

    For two boxes, the join is computed as:
        z_join = min(z1, z2)  -- elementwise min of lower bounds
        Z_join = max(Z1, Z2)  -- elementwise max of upper bounds
        volume = sum(log(softplus(Z_join - z_join)))

    Args:
        sentence1_embeddings: Tensor of shape (n, embedding_dim) or box tensor
        sentence2_embeddings: Tensor of shape (m, embedding_dim) or box tensor
        volume_temp: Temperature for softplus in volume calculation

    Returns:
        Tensor of shape (n, m) containing pairwise join volumes
    """
    # Convert to box tensors if needed
    if not isinstance(sentence1_embeddings, CenterDeltaBoxTensor):
        sentence1_embeddings = CenterDeltaBoxTensor.from_split(sentence1_embeddings)
    if not isinstance(sentence2_embeddings, CenterDeltaBoxTensor):
        sentence2_embeddings = CenterDeltaBoxTensor.from_split(sentence2_embeddings)

    # Get z (lower) and Z (upper) bounds
    # For CenterDeltaBoxTensor: z = center - delta, Z = center + delta
    z1 = sentence1_embeddings.z  # (n, dim)
    Z1 = sentence1_embeddings.Z  # (n, dim)
    z2 = sentence2_embeddings.z  # (m, dim)
    Z2 = sentence2_embeddings.Z  # (m, dim)

    # Expand for pairwise computation: (n, 1, dim) and (1, m, dim)
    z1_expanded = z1[:, None, :]  # (n, 1, dim)
    Z1_expanded = Z1[:, None, :]  # (n, 1, dim)
    z2_expanded = z2[None, :, :]  # (1, m, dim)
    Z2_expanded = Z2[None, :, :]  # (1, m, dim)

    intersection_temp = 0.001

    z_join = -intersection_temp * torch.logaddexp(-z1_expanded / intersection_temp, -z2_expanded / intersection_temp)
    # z = torch.max(z, torch.min(t1.z, t2.z))
    Z_join = intersection_temp * torch.logaddexp(Z1_expanded / intersection_temp, Z2_expanded / intersection_temp)
    # Join operation: min of lower bounds, max of upper bounds
    # z_join = torch.minimum(z1_expanded, z2_expanded)  # (n, m, dim)
    # Z_join = torch.maximum(Z1_expanded, Z2_expanded)  # (n, m, dim)

    # Compute log soft volume: sum(log(softplus(Z - z)))
    join_volume = torch.sum(
        torch.log(F.softplus(Z_join - z_join, beta=volume_temp) + 1e-23),
        dim=-1
    )  # (n, m)

    return join_volume


def similarity_function_log_soft_volume(
    sentence1_embeddings,
    sentence2_embeddings,
    volume_temp=1.0,
    intersection_temp=0.001,
):
    sentence1_embeddings = CenterDeltaBoxTensor.from_split(sentence1_embeddings)
    sentence2_embeddings = CenterDeltaBoxTensor.from_split(sentence2_embeddings)
    shape1 = sentence1_embeddings.data.shape
    shape2 = sentence2_embeddings.data.shape

    if len(shape1) == 2:
        sentence1_embeddings.data = sentence1_embeddings[None, :, :]
        shape1 = sentence1_embeddings.data.shape
    if len(shape2) == 2:
        sentence2_embeddings.data = sentence2_embeddings[None, :, :]
        shape2 = sentence2_embeddings.data.shape

    sentence1_embeddings.data = sentence1_embeddings.data[:, None, :, :]
    sentence2_embeddings.data = sentence2_embeddings.data[None, :, :, :]

    intersection_similarity = sentence1_embeddings.intersection(
        sentence2_embeddings,
        intersection_temp=intersection_temp,
        bayesian=True
    ).log_soft_volume()

    return intersection_similarity

def similarity_function(
    sentence1_embeddings,
    sentence2_embeddings,
    volume_temp=1.0,
    intersection_temp=0.001,
):
    sentence1_embeddings = CenterDeltaBoxTensor.from_split(sentence1_embeddings)
    sentence2_embeddings = CenterDeltaBoxTensor.from_split(sentence2_embeddings)
    shape1 = sentence1_embeddings.data.shape
    shape2 = sentence2_embeddings.data.shape

    if len(shape1) == 2:
        sentence1_embeddings.data = sentence1_embeddings[None, :, :]
        shape1 = sentence1_embeddings.data.shape
    if len(shape2) == 2:
        sentence2_embeddings.data = sentence2_embeddings[None, :, :]
        shape2 = sentence2_embeddings.data.shape

    sentence1_embeddings.data = sentence1_embeddings.data[:, None, :, :]
    sentence2_embeddings.data = sentence2_embeddings.data[None, :, :, :]

    intersection_similarity = sentence1_embeddings.gumbel_intersection_log_volume(
        sentence2_embeddings,
        volume_temp=volume_temp,
        intersection_temp=intersection_temp,
    )

    return intersection_similarity


def similarity_function_square(
    sentence1_embeddings,
    sentence2_embeddings,
    volume_temp=1.0,
    intersection_temp=0.001,
):
    sentence1_embeddings = CenterScalarDeltaBoxTensor.from_split(sentence1_embeddings)
    sentence2_embeddings = CenterScalarDeltaBoxTensor.from_split(sentence2_embeddings)
    shape1 = sentence1_embeddings.data.shape
    shape2 = sentence2_embeddings.data.shape

    if len(shape1) == 2:
        sentence1_embeddings.data = sentence1_embeddings[None, :, :]
        shape1 = sentence1_embeddings.data.shape
    if len(shape2) == 2:
        sentence2_embeddings.data = sentence2_embeddings[None, :, :]
        shape2 = sentence2_embeddings.data.shape

    sentence1_embeddings.data = sentence1_embeddings.data[:, None, :, :]
    sentence2_embeddings.data = sentence2_embeddings.data[None, :, :, :]

    intersection_similarity = sentence1_embeddings.gumbel_intersection_log_volume(
        sentence2_embeddings,
        volume_temp=volume_temp,
        intersection_temp=intersection_temp,
    )

    return intersection_similarity


def similarity_function_entailment_square(
    sentence1_embeddings,
    sentence2_embeddings,
    volume_temp=1.0,
    intersection_temp=0.001,
):
    """calculate entailment similarity in a axb manner, and sentence2_embeddings is
    the smaller one.

    Args:
        sentence1_embeddings ():
        sentence2_embeddings ():
        volume_temp ():
        intersection_temp ():

    Returns:
        [TODO:return]
    """
    sentence1_embeddings = CenterScalarDeltaBoxTensor.from_split(sentence1_embeddings)
    sentence2_embeddings = CenterScalarDeltaBoxTensor.from_split(sentence2_embeddings)
    shape1 = sentence1_embeddings.data.shape
    shape2 = sentence2_embeddings.data.shape

    if len(shape1) == 2:
        sentence1_embeddings.data = sentence1_embeddings[None, :, :]
        shape1 = sentence1_embeddings.data.shape
    if len(shape2) == 2:
        sentence2_embeddings.data = sentence2_embeddings[None, :, :]
        shape2 = sentence2_embeddings.data.shape

    sentence1_embeddings.data = sentence1_embeddings.data[:, None, :, :]
    sentence2_embeddings.data = sentence2_embeddings.data[None, :, :, :]

    intersection_similarity = sentence1_embeddings.gumbel_intersection_log_volume(
        sentence2_embeddings,
        volume_temp=volume_temp,
        intersection_temp=intersection_temp,
    )

    log_volume_sentence2 = sentence2_embeddings.log_soft_volume_adjusted(
        volume_temp=volume_temp, intersection_temp=intersection_temp
    )

    conditional_prob = intersection_similarity - log_volume_sentence2

    return conditional_prob


def similarity_function_pairwise(
    sentence1_embeddings,
    sentence2_embeddings,
    volume_temp=1.0,
    intersection_temp=0.001,
):
    sentence1_embeddings = CenterDeltaBoxTensor.from_split(sentence1_embeddings)
    sentence2_embeddings = CenterDeltaBoxTensor.from_split(sentence2_embeddings)

    intersection_similarity = sentence1_embeddings.gumbel_intersection_log_volume(
        sentence2_embeddings,
        volume_temp=volume_temp,
        intersection_temp=intersection_temp,
    )

    return intersection_similarity


def similarity_function_entailment_pairwise(
    sentence1_embeddings,
    sentence2_embeddings,
    volume_temp=1.0,
    intersection_temp=0.001,
):
    sentence1_embeddings = CenterDeltaBoxTensor.from_split(sentence1_embeddings)
    sentence2_embeddings = CenterDeltaBoxTensor.from_split(sentence2_embeddings)

    intersection_similarity = sentence1_embeddings.gumbel_intersection_log_volume(
        sentence2_embeddings,
        volume_temp=volume_temp,
        intersection_temp=intersection_temp,
    )

    log_volume_sentence2 = sentence2_embeddings.log_soft_volume_adjusted(
        volume_temp=volume_temp, intersection_temp=intersection_temp
    )

    conditional_prob = intersection_similarity - log_volume_sentence2
    return conditional_prob


def similarity_function_entailment(
    sentence1_embeddings,
    sentence2_embeddings,
    volume_temp=1.0,
    intersection_temp=0.001,
):
    """calculate entailment similarity in a axb manner, and sentence2_embeddings is
    the smaller one.

    Args:
        sentence1_embeddings ():
        sentence2_embeddings ():
        volume_temp ():
        intersection_temp ():

    Returns:
        [TODO:return]
    """
    sentence1_embeddings = CenterDeltaBoxTensor.from_split(sentence1_embeddings)
    sentence2_embeddings = CenterDeltaBoxTensor.from_split(sentence2_embeddings)
    shape1 = sentence1_embeddings.data.shape
    shape2 = sentence2_embeddings.data.shape

    if len(shape1) == 2:
        sentence1_embeddings.data = sentence1_embeddings[None, :, :]
        shape1 = sentence1_embeddings.data.shape
    if len(shape2) == 2:
        sentence2_embeddings.data = sentence2_embeddings[None, :, :]
        shape2 = sentence2_embeddings.data.shape

    sentence1_embeddings.data = sentence1_embeddings.data[:, None, :, :]
    sentence2_embeddings.data = sentence2_embeddings.data[None, :, :, :]

    intersection_similarity = sentence1_embeddings.gumbel_intersection_log_volume(
        sentence2_embeddings,
        volume_temp=volume_temp,
        intersection_temp=intersection_temp,
    )

    log_volume_sentence2 = sentence2_embeddings.log_soft_volume_adjusted(
        volume_temp=volume_temp, intersection_temp=intersection_temp
    )

    conditional_prob = intersection_similarity - log_volume_sentence2

    return conditional_prob


def similarity_function_entailment_opposite(
    sentence1_embeddings,
    sentence2_embeddings,
    volume_temp=1.0,
    intersection_temp=0.001,
):
    sentence1_embeddings = CenterDeltaBoxTensor.from_split(sentence1_embeddings)
    sentence2_embeddings = CenterDeltaBoxTensor.from_split(sentence2_embeddings)
    shape1 = sentence1_embeddings.data.shape
    shape2 = sentence2_embeddings.data.shape

    if len(shape1) == 2:
        sentence1_embeddings.data = sentence1_embeddings[None, :, :]
        shape1 = sentence1_embeddings.data.shape
    if len(shape2) == 2:
        sentence2_embeddings.data = sentence2_embeddings[None, :, :]
        shape2 = sentence2_embeddings.data.shape

    sentence1_embeddings.data = sentence1_embeddings.data[:, None, :, :]
    sentence2_embeddings.data = sentence2_embeddings.data[None, :, :, :]

    intersection_similarity = sentence1_embeddings.gumbel_intersection_log_volume(
        sentence2_embeddings,
        volume_temp=volume_temp,
        intersection_temp=intersection_temp,
    )

    log_volume_sentence1 = sentence1_embeddings.log_soft_volume_adjusted(
        volume_temp=volume_temp, intersection_temp=intersection_temp
    )

    conditional_prob = intersection_similarity - log_volume_sentence1

    return conditional_prob


def vector_entailment_similarity_csdelta(
    embedding1: torch.Tensor,
    embedding2: torch.Tensor,
) -> torch.Tensor:
    similarity_scores = util.cos_sim(embedding1, embedding2)

    norms_1 = torch.linalg.norm(embedding1, ord=1, axis=1)  # shape: (a,)
    norms_2 = torch.linalg.norm(embedding2, ord=1, axis=1)  # shape: (b,)

    difference = norms_1[:, None] - norms_2[None, :]

    return similarity_scores * difference


def vector_entailment_similarity_csdelta_pairwise(
    embedding1: torch.Tensor,
    embedding2: torch.Tensor,
) -> torch.Tensor:
    similarity_scores = util.cos_sim(embedding1, embedding2)

    norms_1 = torch.linalg.norm(embedding1, ord=1, axis=1)  # shape: (a,)
    norms_2 = torch.linalg.norm(embedding2, ord=1, axis=1)  # shape: (b,)

    difference = norms_1[:, None] - norms_2[None, :]

    return similarity_scores * difference
