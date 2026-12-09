import torch
import torch.nn.functional as F  # noqa
from torch import Tensor


def lorentzian_inner_product(a: Tensor, b: Tensor) -> Tensor:
    """
    Given vectors a, b in H^{d, beta} we calculate the Lorentzian inner product:
        -a_0 b_0 + sum_i a_i b_i

    :param a: tensor of shape (..., d+1) representing vectors in H^{d, beta}
    :param b: tensor of shape (..., d+1) representing vectors in H^{d, beta}
    :return: tensor of shape (...,) representing the inner product <a, b>_L
    """
    prod = a * b
    prod[..., 0] *= -1
    return torch.sum(prod, dim=-1)


def squared_lorentzian_distance(a: Tensor, b: Tensor, beta: float = 1.0):
    """
    Given vectors a, b in H^{d, beta} we calculate the squared Lorentzian distance:
        ||a - b||_L = -2 beta - 2 <a, b>_L
    where <a, b>_L is the Lorentzian inner-product.

    :param a: tensor of shape (..., d+1) representing vectors in H^{d, beta}
    :param b: tensor of shape (..., d+1) representing vectors in H^{d, beta}
    :param beta: -1/curvature
    :return: tensor of shape (...,) representing the distance ||a - b||_L
    """
    # First we map from RR^d to H^(d, beta) by calculating the first coordinate
    # Note: if we're using this for gradient descent, we can probably remove the radius from this
    # subsequent calculation. We could also simply perform the inner product, and use this as a direct
    # replacement of the inner product on RR^d...
    return -2 * beta - 2 * lorentzian_inner_product(a, b)


def hyperbolic_similarity_entailment(embedding1, embedding2, beta, alpha=5.0):
    """
    This embedding model uses the (symmetric) squared lorentzian distance function from Law et al. 2019
    (http://proceedings.mlr.press/v97/law19a/law19a.pdf) for training, and an adaptation of the score function from
    equation (8) of Nickel & Kiela 2017 (https://arxiv.org/pdf/1705.08039.pdf) for evaluation. Namely, our
    evaluation function will be

        -(1 + alpha (||u||^2 - ||v||^2)) ||u - v||_L^2

    where ||.||_L is the Lorentzian distance.

    :param alpha: penalty for distance, where higher alpha emphasises distance as a determining factor
        for edge direction more
    :param beta: -1/curvature
    """
    hyperboloid_embeddings_1 = hyperboloid_vector(embedding1, beta)[:, None, :]
    hyperboloid_embeddings_2 = hyperboloid_vector(embedding2, beta)[None, :, :]
    dist = squared_lorentzian_distance(
        hyperboloid_embeddings_1,
        hyperboloid_embeddings_2,
        beta,
    )
    euclidean_norm_1 = torch.norm(embedding1[:, None, :], dim=-1)
    euclidean_norm_2 = torch.norm(embedding2[None, :, :], dim=-1)

    similarity = -dist - alpha * F.softplus(euclidean_norm_1 - euclidean_norm_2)
    return similarity


def hyperbolic_similarity(embedding1, embedding2, beta=1.0):
    """
    This embedding model uses the (symmetric) squared lorentzian distance function from Law et al. 2019
    (http://proceedings.mlr.press/v97/law19a/law19a.pdf) for training, and an adaptation of the score function from
    equation (8) of Nickel & Kiela 2017 (https://arxiv.org/pdf/1705.08039.pdf) for evaluation. Namely, our
    evaluation function will be

        -||u - v||_L^2

    where ||.||_L is the Lorentzian distance.

    :param alpha: penalty for distance, where higher alpha emphasises distance as a determining factor
        for edge direction more
    :param beta: -1/curvature
    """
    hyperboloid_embeddings_1 = hyperboloid_vector(embedding1, beta)[:, None, :]
    hyperboloid_embeddings_2 = hyperboloid_vector(embedding2, beta)[None, :, :]
    dist = squared_lorentzian_distance(
        hyperboloid_embeddings_1,
        hyperboloid_embeddings_2,
        beta,
    )

    similarity = -dist
    return similarity


def hyperboloid_vector(u: Tensor, beta: float = 1.0):
    """
    Given a vector u in RR^d, we map it to a vector a in the hyperboloid H^{d, beta} (where -1/beta is the
    curvature) by setting
        a_0 = sqrt(||a||^2 + radius),   a_i = u_i

    :param u: tensor of shape (..., d) representing vectors in RR^d
    :param beta: -1/curvature
    :return: tensor of shape (...,d+1) representing a vector in H^{d, beta}
    """
    a_0 = (u.pow(2).sum(dim=-1, keepdim=True) + beta).sqrt()
    return torch.cat((a_0, u), dim=-1)


def hyperbolic_similarity_entailment_pairwise(embedding1, embedding2, beta, alpha=5.0):
    """
    This embedding model uses the (symmetric) squared lorentzian distance function from Law et al. 2019
    (http://proceedings.mlr.press/v97/law19a/law19a.pdf) for training, and an adaptation of the score function from
    equation (8) of Nickel & Kiela 2017 (https://arxiv.org/pdf/1705.08039.pdf) for evaluation. Namely, our
    evaluation function will be

        -(1 + alpha (||u||^2 - ||v||^2)) ||u - v||_L^2

    where ||.||_L is the Lorentzian distance.

    :param alpha: penalty for distance, where higher alpha emphasises distance as a determining factor
        for edge direction more
    :param beta: -1/curvature
    """
    hyperboloid_embeddings_1 = hyperboloid_vector(embedding1, beta)
    hyperboloid_embeddings_2 = hyperboloid_vector(embedding2, beta)
    dist = squared_lorentzian_distance(
        hyperboloid_embeddings_1,
        hyperboloid_embeddings_2,
        beta,
    )

    euclidean_norm_1 = torch.norm(embedding1, dim=-1)
    euclidean_norm_2 = torch.norm(embedding2, dim=-1)

    similarity = -dist - alpha * F.softplus(euclidean_norm_1 - euclidean_norm_2)

    return similarity


def hyperbolic_similarity_pairwise(embedding1, embedding2, beta):
    """
    This embedding model uses the (symmetric) squared lorentzian distance function from Law et al. 2019
    (http://proceedings.mlr.press/v97/law19a/law19a.pdf) for training, and an adaptation of the score function from
    equation (8) of Nickel & Kiela 2017 (https://arxiv.org/pdf/1705.08039.pdf) for evaluation. Namely, our
    evaluation function will be

        -||u - v||_L^2

    where ||.||_L is the Lorentzian distance.

    :param alpha: penalty for distance, where higher alpha emphasises distance as a determining factor
        for edge direction more
    :param beta: -1/curvature
    """
    hyperboloid_embeddings_1 = hyperboloid_vector(embedding1, beta)
    hyperboloid_embeddings_2 = hyperboloid_vector(embedding2, beta)
    dist = squared_lorentzian_distance(
        hyperboloid_embeddings_1,
        hyperboloid_embeddings_2,
        beta,
    )
    similarity = -dist
    return similarity
