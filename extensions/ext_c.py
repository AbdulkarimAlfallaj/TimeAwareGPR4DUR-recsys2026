"""Extension C: Per-User Learned Tau.

Two approaches:
1. Grid Search: Find optimal tau per user via LOO predictive log-likelihood.
2. Bucketing: Group users by activity level, grid-search one tau per bucket.
"""

import numpy as np
import scipy.linalg
from extensions.ext_a import compute_time_decay, TAU_GRID


def gp_loo_log_likelihood(item_embs: np.ndarray,
                          hist_items: np.ndarray,
                          decay_weights: np.ndarray,
                          kernel_params: dict) -> float:
    """Compute leave-one-out predictive log-likelihood for a GP.

    Uses the closed-form LOO formula (Rasmussen & Williams, Eq. 5.12):
        LOO_residual_i = (K^{-1} y)_i / (K^{-1})_{ii}
        sigma_LOO_i^2 = 1 / (K^{-1})_{ii}
        LOO_LL = sum_i [ -0.5 * log(sigma_LOO_i^2) - 0.5 * residual_i^2 / sigma_LOO_i^2 ]

    The GP targets y are all 1s (uniform implicit feedback, as in GPR4DUR).
    Decay weights modulate observation noise: older observations get higher
    noise variance (o_noise / weight_i), representing lower confidence.
    The -0.5 * log(2*pi) constant is omitted (cancels in argmax).

    Args:
        item_embs: All item embeddings, shape (num_items, emb_dim).
        hist_items: Item indices for this user, shape (maxlen,).
        decay_weights: Temporal decay weights, shape (maxlen,). Used to
            scale per-observation noise (higher weight = more trusted).
        kernel_params: Dict with 'amplitude', 'length_scale', 'o_noise'.

    Returns:
        Total LOO log-likelihood (higher is better).
    """
    # Get observation embeddings
    obs_embs = item_embs[hist_items]  # (maxlen, emb_dim)

    # Find non-padded observations (where decay > threshold)
    valid_mask = decay_weights > 1e-8
    if valid_mask.sum() < 3:
        return -np.inf

    obs_embs_valid = obs_embs[valid_mask]
    weights_valid = decay_weights[valid_mask]
    n_valid = obs_embs_valid.shape[0]

    # GP targets: use decay weights to match the GP pipeline
    # In prediction.py: hist_rate = ones * degrade_fact = degrade_fact
    y_valid = weights_valid.astype(np.float64)

    # Compute RBF kernel matrix
    amp = kernel_params.get('amplitude', 1.0)
    ls = kernel_params.get('length_scale', 0.1)
    o_noise = kernel_params.get('o_noise', 10.0)

    # K_ij = amp^2 * exp(-||x_i - x_j||^2 / (2 * ls^2))
    diff = obs_embs_valid[:, None, :] - obs_embs_valid[None, :, :]
    sq_dist = np.sum(diff ** 2, axis=-1)
    K = amp ** 2 * np.exp(-sq_dist / (2 * ls ** 2))

    # Decay-modulated noise: less trusted (lower weight) -> higher noise
    noise_per_obs = o_noise / np.maximum(weights_valid, 1e-8)
    K += np.diag(noise_per_obs) + 1e-6 * np.eye(n_valid)  # jitter

    try:
        L = np.linalg.cholesky(K)
        K_inv_y = scipy.linalg.cho_solve((L, True), y_valid)
        L_inv = scipy.linalg.solve_triangular(L, np.eye(n_valid), lower=True)
        K_inv_diag = np.sum(L_inv ** 2, axis=0)
    except np.linalg.LinAlgError:
        return -np.inf

    # Prevent division by zero
    K_inv_diag = np.maximum(K_inv_diag, 1e-10)

    # LOO residual and variance (R&W Eq. 5.12)
    loo_residual = K_inv_y / K_inv_diag
    sigma2_loo = 1.0 / K_inv_diag

    # LOO log-likelihood (constant -0.5*log(2*pi) omitted — cancels in argmax)
    loo_ll = -0.5 * np.log(sigma2_loo) - 0.5 * loo_residual ** 2 / sigma2_loo
    return float(np.sum(loo_ll))


def find_optimal_tau_per_user(item_embs: np.ndarray,
                              hist_items: np.ndarray,
                              hist_timestamps: np.ndarray,
                              kernel_params: dict,
                              candidate_taus: np.ndarray = None,
                              decay_type: str = 'exponential') -> float:
    """Find optimal tau for a single user via grid search.

    Args:
        item_embs: All item embeddings.
        hist_items: User's item history.
        hist_timestamps: User's interaction timestamps.
        kernel_params: GP kernel parameters.
        candidate_taus: Array of tau values to try.

    Returns:
        Best tau value.
    """
    if candidate_taus is None:
        candidate_taus = TAU_GRID

    best_tau = candidate_taus[len(candidate_taus) // 2]  # default: median
    best_score = -np.inf

    hist_ts_arr = np.array(hist_timestamps, dtype=np.float64).reshape(1, -1)

    for tau in candidate_taus:
        decay = compute_time_decay(hist_ts_arr, tau, decay_type)[0]
        score = gp_loo_log_likelihood(item_embs, hist_items, decay, kernel_params)
        if score > best_score:
            best_score = score
            best_tau = tau

    return best_tau


def compute_activity_metrics(hist_timestamps: np.ndarray) -> np.ndarray:
    """Compute per-user activity metrics for bucketing.

    Args:
        hist_timestamps: Shape (num_users, maxlen) with Unix timestamps.

    Returns:
        activity_scores: Shape (num_users,) — higher means more active/recent.
    """
    hist_ts = np.array(hist_timestamps, dtype=np.float64)

    # Remove padding (zeros or repeated first timestamp)
    scores = np.zeros(hist_ts.shape[0])
    for i in range(hist_ts.shape[0]):
        ts = hist_ts[i]
        unique_ts = np.unique(ts[ts > 0])
        if len(unique_ts) < 2:
            scores[i] = 0.0
            continue

        # Time span of interactions
        time_span = unique_ts.max() - unique_ts.min()
        # Interaction frequency (interactions per day)
        freq = len(unique_ts) / max(time_span / 86400.0, 1.0)
        scores[i] = freq

    return scores


def bucket_users(hist_timestamps: np.ndarray,
                 n_buckets: int = 5) -> tuple:
    """Assign users to activity-based buckets.

    Args:
        hist_timestamps: Shape (num_users, maxlen).
        n_buckets: Number of buckets.

    Returns:
        bucket_assignments: Shape (num_users,) with bucket indices.
        bucket_boundaries: The percentile boundaries used.
    """
    activity_scores = compute_activity_metrics(hist_timestamps)
    percentiles = np.linspace(0, 100, n_buckets + 1)
    bucket_boundaries = np.percentile(activity_scores, percentiles)

    bucket_assignments = np.digitize(activity_scores, bucket_boundaries[1:-1])
    return bucket_assignments, bucket_boundaries


def find_optimal_tau_per_bucket(item_embs: np.ndarray,
                                hist_items: np.ndarray,
                                hist_timestamps: np.ndarray,
                                kernel_params: dict,
                                n_buckets: int = 5,
                                candidate_taus: np.ndarray = None,
                                sample_per_bucket: int = 50,
                                decay_type: str = 'exponential') -> dict:
    """Find optimal tau per user bucket.

    Args:
        item_embs: All item embeddings.
        hist_items: Shape (num_users, maxlen).
        hist_timestamps: Shape (num_users, maxlen).
        kernel_params: GP kernel parameters.
        n_buckets: Number of buckets.
        candidate_taus: Tau values to try.
        sample_per_bucket: Max users to evaluate per bucket.

    Returns:
        Dict mapping bucket_id -> optimal_tau.
    """
    if candidate_taus is None:
        candidate_taus = TAU_GRID

    hist_ts = np.array(hist_timestamps, dtype=np.float64)
    hist_items_arr = np.array(hist_items)
    bucket_assignments, _ = bucket_users(hist_ts, n_buckets)

    bucket_taus = {}
    for bucket_id in range(n_buckets):
        user_indices = np.where(bucket_assignments == bucket_id)[0]
        if len(user_indices) == 0:
            bucket_taus[bucket_id] = candidate_taus[len(candidate_taus) // 2]
            continue

        # Sample users from this bucket
        if len(user_indices) > sample_per_bucket:
            user_indices = np.random.choice(user_indices, sample_per_bucket, replace=False)

        # Aggregate LOO scores across sampled users
        tau_scores = np.zeros(len(candidate_taus))
        for tau_idx, tau in enumerate(candidate_taus):
            for uid in user_indices:
                decay = compute_time_decay(
                    hist_ts[uid:uid+1], tau, decay_type
                )[0]
                score = gp_loo_log_likelihood(
                    item_embs, hist_items_arr[uid], decay, kernel_params
                )
                if np.isfinite(score):
                    tau_scores[tau_idx] += score

        best_idx = np.argmax(tau_scores)
        bucket_taus[bucket_id] = candidate_taus[best_idx]

    return bucket_taus


def get_per_user_tau(user_idx: int,
                     item_embs: np.ndarray,
                     hist_items: np.ndarray,
                     hist_timestamps: np.ndarray,
                     args) -> float:
    """Get tau for a specific user based on the per_user_tau strategy.

    This is the main entry point called from prediction.py.
    """
    per_user_tau = getattr(args, 'per_user_tau', 'none')

    if per_user_tau == 'none':
        return getattr(args, 'tau_seconds', 2592000)

    kernel_params = {
        'amplitude': args.amp,
        'length_scale': args.scale,
        'o_noise': args.o_noise,
    }

    if per_user_tau == 'grid':
        return find_optimal_tau_per_user(
            item_embs,
            np.array(hist_items[user_idx]),
            np.array(hist_timestamps[user_idx]),
            kernel_params,
        )
    elif per_user_tau == 'bucket':
        # Bucket approach uses precomputed bucket_taus from args
        bucket_taus = getattr(args, '_bucket_taus', None)
        if bucket_taus is None:
            return getattr(args, 'tau_seconds', 2592000)
        bucket_assignments = getattr(args, '_bucket_assignments', None)
        if bucket_assignments is None:
            return getattr(args, 'tau_seconds', 2592000)
        bucket_id = bucket_assignments[user_idx]
        return bucket_taus.get(bucket_id, getattr(args, 'tau_seconds', 2592000))

    return getattr(args, 'tau_seconds', 2592000)
