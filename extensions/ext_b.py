"""Extension B: Spatio-Temporal Kernel.

Three approaches:
1. Augmented: Append scaled timestamp to item embedding, use standard kernel.
2. Product: k((xi,ti), (xj,tj)) = k_space(xi, xj) * exp(-|ti - tj| / tau)
3. Additive: k((xi,ti), (xj,tj)) = k_space(xi, xj) + alpha * exp(-|ti - tj| / tau)
"""

import numpy as np
from extensions.kernels import (
    TemporalExponentialKernel,
    ProductSpatioTemporalKernel,
    AdditiveSpatioTemporalKernel,
)


def augment_with_timestamps(item_embs: np.ndarray,
                            hist_item: np.ndarray,
                            hist_timestamps: np.ndarray,
                            tau_kernel: float,
                            all_item_embs: np.ndarray,
                            item_batch_index: np.ndarray) -> tuple:
    """Augment item embeddings with scaled timestamp dimension.

    For observed items: uses actual interaction timestamps (per-user normalized).
    For candidate items at inference: uses each user's t_now (latest timestamp).

    Normalization is per-user: each user's timestamps are mapped to [0, 1]
    using their own min/max, then scaled by tau_kernel. This ensures that
    candidates at inference time align with each user's temporal frame.

    Args:
        item_embs: All item embeddings, shape (num_items, emb_dim).
        hist_item: User history item indices, shape (num_users, maxlen).
        hist_timestamps: Unix timestamps, shape (num_users, maxlen).
        tau_kernel: Temporal scaling factor in seconds.
        all_item_embs: Unused (kept for API compat), same as item_embs.
        item_batch_index: Indices of candidate items for this batch.

    Returns:
        obs_augmented: Augmented observation embeddings, shape (num_users, maxlen, emb_dim+1).
        candidate_augmented: Augmented candidate embeddings, shape (num_users, batch_items, emb_dim+1).
    """
    hist_timestamps = np.array(hist_timestamps, dtype=np.float64)
    num_users = hist_timestamps.shape[0]

    # Per-user normalization to [0, 1]
    t_min = hist_timestamps.min(axis=-1, keepdims=True)  # (num_users, 1)
    t_max = hist_timestamps.max(axis=-1, keepdims=True)  # (num_users, 1)
    t_range = t_max - t_min + 1e-8  # (num_users, 1)
    t_norm = (hist_timestamps - t_min) / t_range  # (num_users, maxlen), per-user [0, 1]

    # Keep in [0, 1] per user — let the kernel handle tau via tau_kernel param
    t_scaled = t_norm  # (num_users, maxlen)

    # Get observation embeddings
    hist_item_arr = np.array(hist_item)
    obs_embs = item_embs[hist_item_arr]  # (num_users, maxlen, emb_dim)

    # Append timestamp dimension
    obs_augmented = np.concatenate(
        [obs_embs, t_scaled[:, :, np.newaxis]],
        axis=-1
    )  # (num_users, maxlen, emb_dim + 1)

    # For candidates: use per-user t_now = 1.0 (each user's latest timestamp)
    candidate_embs = item_embs[item_batch_index]  # (batch_items, emb_dim)
    n_batch = candidate_embs.shape[0]

    # Each user's t_now in normalized space is 1.0 (most recent interaction)
    t_now_scaled = np.ones((num_users, 1), dtype=np.float64)  # (num_users, 1)

    # Broadcast: (num_users, batch_items, emb_dim+1)
    candidate_embs_broadcast = np.broadcast_to(
        candidate_embs[np.newaxis, :, :], (num_users, n_batch, candidate_embs.shape[-1])
    )
    t_now_broadcast = np.broadcast_to(
        t_now_scaled[:, :, np.newaxis] * np.ones((1, n_batch, 1)),
        (num_users, n_batch, 1)
    )
    candidate_augmented = np.concatenate(
        [candidate_embs_broadcast, t_now_broadcast],
        axis=-1
    )  # (num_users, batch_items, emb_dim + 1)

    return obs_augmented.astype(np.float32), candidate_augmented.astype(np.float32)


def build_spatiotemporal_kernel(kernel_type: str,
                                spatial_kernel,
                                tau_seconds: float,
                                alpha: float = 1.0,
                                spatial_dims: int = 16):
    """Build a spatio-temporal kernel.

    Args:
        kernel_type: 'product' or 'additive'.
        spatial_kernel: Base spatial kernel (e.g., ExponentiatedQuadratic).
        tau_seconds: Temporal length scale.
        alpha: Weight for additive kernel temporal component.
        spatial_dims: Dimensionality of spatial (embedding) features.

    Returns:
        Combined spatio-temporal kernel.
    """
    # tau_seconds operates in [0,1] normalized timestamp space.
    # A value of 0.3 means "30% of user's history" as correlation length.
    temporal_kernel = TemporalExponentialKernel(tau_seconds=tau_seconds)

    if kernel_type == 'product':
        return ProductSpatioTemporalKernel(
            spatial_kernel=spatial_kernel,
            temporal_kernel=temporal_kernel,
            spatial_dims=spatial_dims,
        )
    elif kernel_type == 'additive':
        return AdditiveSpatioTemporalKernel(
            spatial_kernel=spatial_kernel,
            temporal_kernel=temporal_kernel,
            alpha=alpha,
            spatial_dims=spatial_dims,
        )
    else:
        raise ValueError(f"Unknown kernel_type: {kernel_type}")
