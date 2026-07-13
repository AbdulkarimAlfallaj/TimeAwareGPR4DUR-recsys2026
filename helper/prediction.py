# @title prediction

"""Generate prediction score and full_rec_list."""
import time
import jax
import numpy as np
from tensorflow_probability.substrates import jax as tfp
from helper.preparation import prepare_data
from extensions.ext_a import compute_time_decay
from extensions.ext_b import augment_with_timestamps, build_spatiotemporal_kernel
from extensions.ext_c import find_optimal_tau_per_user


def infer_user_embs(sess, model, args, mode='valid'):
    if mode == 'valid':
        data = args.valid_data
    elif mode == 'test':
        data = args.test_data
    item_embs = model.output_item(sess)
    # min_index = data.min_index
    user_embs_full = None
    for src, tgt in data:
        (
            nick_id,
            item_id,
            _,
            _,
            _,
            hist_item,
            hist_mask,
            hist_rate,
            hist_ts,
        ) = prepare_data(src, tgt)
        print('# user val/test:', len(nick_id))
        if args.model_type in ['MF']:
            min_index = min(nick_id)
            user_index = sorted(np.array(nick_id) - min_index)
            user_embs = None
            for u in user_index:
                hist_rating = np.array(hist_rate[u]).reshape(1, -1)
                item_emb = item_embs[hist_item[u]]
                user_emb = np.dot(
                    np.dot(hist_rating, item_emb),
                    np.linalg.inv(np.dot(item_emb.T, item_emb)),
                )
                if u == 0:
                    user_embs = user_emb
                else:
                    user_embs = np.concatenate((user_embs, user_emb), 0)
        else:
            user_embs = model.output_user(sess, [hist_item, hist_mask])
        if user_embs_full is None:
            user_embs_full = user_embs
        else:
            user_embs_full = np.concatenate((user_embs_full, user_embs), 0)
    # print('user_embs_full:', user_embs_full.shape)
    return user_embs_full


def get_topn(rating_pred, hist_item, topn):
    # print('rating_pred:', np.shape(rating_pred))
    # print('hist_item:', np.shape(hist_item))
    rating_pred_final = rating_pred.copy()
    np.put_along_axis(
        rating_pred_final, np.array(hist_item), -1e5, axis=1
    )  # set those history items with score -1e5
    ind = np.argpartition(rating_pred_final, -topn)
    ind = ind[:, -topn:]
    arr_ind = rating_pred_final[np.arange(len(rating_pred_final))[:, None], ind]
    arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred_final)), ::-1]
    rec_index = ind[np.arange(len(rating_pred_final))[:, None], arr_ind_argsort]
    rec_rating = np.take_along_axis(rating_pred_final, rec_index, axis=-1)
    return rec_rating, rec_index


def generate_full_sur(sess, test_data, model, args):
    topn = 100
    item_embs = model.output_item(sess)
    user_embs_full = None
    hist_item_full = None
    for src, tgt in test_data:
        (
            nick_id,
            item_id,
            _,
            _,
            _,
            hist_item,
            hist_mask,
            hist_rate,
            hist_ts,
        ) = prepare_data(src, tgt)
        if args.model_type == 'MF':
            min_index = min(nick_id)
            user_index = sorted(np.array(nick_id) - min_index)
            user_embs = None
            for u in user_index:
                hist_rating = np.array(hist_rate[u]).reshape(1, -1)
                item_emb = item_embs[hist_item[u]]
                user_emb = np.dot(
                    np.dot(hist_rating, item_emb),
                    np.linalg.inv(np.dot(item_emb.T, item_emb)),
                )
                if u == 0:
                    user_embs = user_emb
                else:
                    user_embs = np.concatenate((user_embs, user_emb), 0)
        else:
            user_embs = model.output_user(sess, [hist_item, hist_mask])
        if user_embs_full is None:
            user_embs_full = user_embs
            hist_item_full = hist_item
        else:
            user_embs_full = np.concatenate((user_embs_full, user_embs), 0)
            hist_item_full = np.concatenate((hist_item_full, hist_item), 0)
    rating_pred_full = np.matmul(user_embs_full, item_embs.T)
    _, rec_list_full = get_topn(rating_pred_full, hist_item_full, topn)
    # print('rating_pred_full:', rating_pred_full.shape)
    # print('rec_list_full:', np.shape(rec_list_full))
    return rec_list_full, rating_pred_full, item_embs


def generate_full_mur(sess, test_data, model, args):
    topn = 100
    item_embs = model.output_item(sess)
    user_embs_full = np.array(['None'])
    hist_item_full = None
    full_rec_list = np.array(['None'])
    for src, tgt in test_data:
        (
            nick_id,
            item_id,
            _,
            _,
            _,
            hist_item,
            hist_mask,
            hist_rate,
            hist_ts,
        ) = prepare_data(src, tgt)
        user_embs = model.output_user(sess, [hist_item, hist_mask])
        if user_embs_full == 0:
            user_embs_full = user_embs
            hist_item_full = hist_item
        else:
            user_embs_full = np.concatenate((user_embs_full, user_embs), 0)
            hist_item_full = np.concatenate((hist_item_full, hist_item), 0)
    user_embs_copy = user_embs_full.copy()
    ni = user_embs_copy.shape[1]
    rating_pred_full = np.matmul(user_embs_full, item_embs.T).max(1)
    user_embs_full = np.reshape(user_embs_full, [-1, user_embs_full.shape[-1]])
    rec_list_full = []
    rating_pred = np.matmul(user_embs_full, item_embs.T)
    hist_item_repeat = np.repeat(hist_item_full, 4, axis=0)
    d_mur, i_mur = get_topn(rating_pred, hist_item_repeat, topn)
    for i in range(user_embs_copy.shape[0]):
        item_list_set = set()
        item_cor_list = []
        item_list = list(
            zip(
                np.reshape(i_mur[i * ni: (i + 1) * ni], -1),
                np.reshape(d_mur[i * ni: (i + 1) * ni], -1),
            )
        )
        item_list.sort(key=lambda x: x[1], reverse=True)
        for j in range(len(item_list)):
            if item_list[j][0] not in item_list_set:  # we do not pad 0.
                item_list_set.add(item_list[j][0])
                item_cor_list.append(item_list[j][0])
                if len(item_list_set) >= topn:
                    break
        while len(item_cor_list) < topn:
            item_cor_list.append(item_cor_list[-1])
        rec_list_full.append(item_cor_list)
    rec_list_full = np.array(rec_list_full)
    return rec_list_full, rating_pred_full, item_embs


def get_topn_thompson(rating_pred, hist_item):
    rec_index, rating_pred_all = ['None'], ['None']
    rating_pred_tom = None
    num_users, num_items = rating_pred[0].shape[0], rating_pred[0].shape[1]
    mask = np.zeros((num_users, num_items))
    np.put_along_axis(mask, np.array(hist_item), -1e5, axis=1)
    for i in range(rating_pred.shape[0] - 1):
        rating_pred_sample = rating_pred[i].copy()
        # Add mask: filter out hist_items (and recommended items)
        rating_pred_sample += mask
        # Get the index of the max value by row and save
        max_index = np.argmax(rating_pred_sample, 1).reshape(-1, 1)
        raing_pred_cur = np.take_along_axis(rating_pred_sample, max_index, axis=1)
        if rec_index == ['None']:
            rec_index = max_index
            rating_pred_tom = raing_pred_cur
        else:
            rec_index = np.concatenate((rec_index, max_index), axis=1)
            rating_pred_tom = np.concatenate(
                (rating_pred_tom, raing_pred_cur), axis=1
            )
        # Generate mask
        np.put_along_axis(mask, max_index, -1e5, axis=1)
    not_select_full = []
    for i in range(num_users):
        not_select = list(set(np.arange(num_items)) - set(rec_index[i]))
        not_select_full.append(not_select)
    rating_pred_not_select = np.take_along_axis(
        rating_pred[-1], np.array(not_select_full).astype(np.int64), axis=1
    )
    rating_pred_tom = np.concatenate(
        (rating_pred_tom, rating_pred_not_select), axis=1
    )
    print('rating_pred_tom:', rating_pred_tom.shape)
    print(rating_pred_tom.min())
    return rating_pred_tom, rec_index


def _build_kernel(args, item_embs):
    """Build the GP kernel based on args. Shared by fit_gp and precompute_gp."""
    kernel_type, length_scale, amplitude = args.kernel_type, args.scale, args.amp
    psd_kernels = tfp.math.psd_kernels

    if kernel_type == 'dot':
        spatial_kernel = psd_kernels.Linear(
            bias_amplitude=length_scale, slope_amplitude=amplitude
        )
    elif kernel_type == 'expon':
        spatial_kernel = psd_kernels.ExponentiatedQuadratic(
            amplitude=amplitude, length_scale=length_scale
        )
    elif kernel_type == 'matern':
        spatial_kernel = psd_kernels.MaternOneHalf(
            amplitude=amplitude, length_scale=length_scale
        )

    ext_kernel = getattr(args, 'ext_kernel', 'none')
    if ext_kernel in ('product', 'additive'):
        tau_kernel = getattr(args, 'tau_kernel', 2592000)
        alpha = getattr(args, 'alpha_additive', 1.0)
        emb_dim = item_embs.shape[1]
        gp_kernel = build_spatiotemporal_kernel(
            kernel_type=ext_kernel,
            spatial_kernel=spatial_kernel,
            tau_seconds=tau_kernel,
            alpha=alpha,
            spatial_dims=emb_dim,
        )
    else:
        gp_kernel = spatial_kernel

    return gp_kernel


def precompute_gp(item_embs, user_item_sequences, hist_rate, args,
                  obs_augmented=None):
    """Precompute Cholesky + solve for observations (once per user batch).

    Returns (gp_kernel, obs_data, obs_values, cached_cholesky, cached_solve).
    """
    tfd = tfp.distributions
    ext_kernel = getattr(args, 'ext_kernel', 'none')

    if ext_kernel != 'none' and obs_augmented is not None:
        obs_data = obs_augmented
    else:
        obs_data = item_embs[np.array(user_item_sequences)]

    obs_values = np.array(hist_rate).astype(np.float32)
    gp_kernel = _build_kernel(args, item_embs)

    # Use a single dummy candidate point to trigger precomputation
    dummy_point = obs_data[:, :1, :]  # (num_users, 1, dim)
    pre = tfd.GaussianProcessRegressionModel.precompute_regression_model(
        kernel=gp_kernel,
        observation_index_points=obs_data.astype(np.float32),
        observations=obs_values,
        index_points=dummy_point.astype(np.float32),
        observation_noise_variance=args.o_noise,
        predictive_noise_variance=args.p_noise,
    )
    cached_chol = pre._precomputed_divisor_matrix_cholesky
    cached_solve = pre._precomputed_solve_on_observation

    return gp_kernel, obs_data, obs_values, cached_chol, cached_solve


def predict_gp_batch(gp_kernel, obs_data, obs_values, cached_chol,
                     cached_solve, candidate_points, args):
    """Predict for item batch using cached Cholesky (cheap cross-covariance only)."""
    tfd = tfp.distributions
    gprm = tfd.GaussianProcessRegressionModel.precompute_regression_model(
        kernel=gp_kernel,
        observation_index_points=obs_data.astype(np.float32),
        observations=obs_values,
        index_points=candidate_points.astype(np.float32),
        observation_noise_variance=args.o_noise,
        predictive_noise_variance=args.p_noise,
        _precomputed_divisor_matrix_cholesky=cached_chol,
        _precomputed_solve_on_observation=cached_solve,
    )
    return gprm


def fit_gp(
        item_embs,
        user_item_sequences,
        hist_rate,
        item_batch_index,
        args,
        obs_augmented=None,
        candidate_augmented=None,
):
    """Original fit_gp — kept as fallback for Thompson sampling or debugging."""
    tfd = tfp.distributions
    ext_kernel = getattr(args, 'ext_kernel', 'none')

    if ext_kernel == 'augmented' and obs_augmented is not None and candidate_augmented is not None:
        index_points = candidate_augmented
        data = obs_augmented
    elif ext_kernel in ('product', 'additive') and obs_augmented is not None and candidate_augmented is not None:
        index_points = candidate_augmented
        data = obs_augmented
    else:
        index_points = item_embs[item_batch_index]
        data = item_embs[np.array(user_item_sequences)]

    observe_value = np.array(hist_rate)
    gp_kernel = _build_kernel(args, item_embs)

    gprm = tfd.GaussianProcessRegressionModel(
        kernel=gp_kernel,
        index_points=index_points.astype(np.float32),
        observation_index_points=data.astype(np.float32),
        observations=observe_value.astype(np.float32),
        observation_noise_variance=args.o_noise,
        predictive_noise_variance=args.p_noise,
    )
    return gprm


def generate_full_gpr(sess, data_for_use, model, args):
    topn = 100
    item_embs = model.output_item(sess)
    init_key, _ = jax.random.split(jax.random.PRNGKey(np.random.randint(200)))
    item_count = item_embs.shape[0]
    batch_size = getattr(args, 'item_batch_size', 256)
    num_batches = item_count // batch_size + 1
    max_users = getattr(args, 'max_users', 0)

    # Pre-allocate full output arrays (Phase 2: avoid O(n^2) concatenation)
    # We'll collect per-user-batch results in lists, then stack once at end
    all_rating_pred = []
    all_mean_gpr = []
    all_std_gpr = []
    all_rec_list = []

    gpr_start_time = time.time()
    total_users_done = 0
    user_batch_idx = 0

    for src, tgt in data_for_use:
        (
            nick_id,
            item_id,
            _,
            _,
            _,
            hist_item,
            hist_mask,
            hist_rate,
            hist_ts,
        ) = prepare_data(src, tgt)

        # max_users support: truncate if needed
        if max_users > 0 and total_users_done >= max_users:
            break
        if max_users > 0 and total_users_done + len(nick_id) > max_users:
            remaining = max_users - total_users_done
            hist_item = hist_item[:remaining]
            hist_mask = hist_mask[:remaining]
            hist_rate = hist_rate[:remaining]
            if hist_ts is not None:
                hist_ts = hist_ts[:remaining]

        hist_item = np.array(hist_item)
        hist_rate = np.array(hist_rate)
        num_users = hist_item.shape[0]

        """start gpr process"""
        st_time = time.time()

        # --- Compute decay weights ONCE (independent of item batch) ---
        hist_rate = np.ones_like(hist_rate)  # input all 1 into GPR
        time_mode = getattr(args, 'time_mode', 'positional')
        per_user_tau = getattr(args, 'per_user_tau', 'none')
        if time_mode == 'timestamp' and hist_ts is not None:
            decay_type = getattr(args, 'decay_type', 'exponential')
            hist_ts_arr = np.array(hist_ts, dtype=np.float64)
            if per_user_tau == 'grid':
                kernel_params = {
                    'amplitude': args.amp,
                    'length_scale': args.scale,
                    'o_noise': args.o_noise,
                }
                degrade_fact = np.zeros_like(hist_ts_arr, dtype=np.float64)
                for u_idx in range(hist_ts_arr.shape[0]):
                    user_tau = find_optimal_tau_per_user(
                        item_embs,
                        np.array(hist_item[u_idx]),
                        hist_ts_arr[u_idx],
                        kernel_params,
                    )
                    degrade_fact[u_idx] = compute_time_decay(
                        hist_ts_arr[u_idx:u_idx+1], user_tau, decay_type
                    )[0]
            elif per_user_tau == 'bucket':
                bucket_assignments = getattr(args, '_bucket_assignments', None)
                bucket_taus = getattr(args, '_bucket_taus', None)
                if bucket_assignments is not None and bucket_taus is not None:
                    degrade_fact = np.zeros_like(hist_ts_arr, dtype=np.float64)
                    for u_idx in range(hist_ts_arr.shape[0]):
                        b_id = bucket_assignments[u_idx]
                        user_tau = bucket_taus.get(b_id, getattr(args, 'tau_seconds', 2592000))
                        degrade_fact[u_idx] = compute_time_decay(
                            hist_ts_arr[u_idx:u_idx+1], user_tau, decay_type
                        )[0]
                else:
                    tau_seconds = getattr(args, 'tau_seconds', 2592000)
                    degrade_fact = compute_time_decay(hist_ts_arr, tau_seconds, decay_type)
            else:
                tau_seconds = getattr(args, 'tau_seconds', 2592000)
                degrade_fact = compute_time_decay(hist_ts_arr, tau_seconds, decay_type)
        else:
            degrade_fact = (np.exp(-np.arange(args.maxlen) * args.decay))[::-1]
        hist_rate_augment = hist_rate * degrade_fact
        # Zero-weight padded positions using hist_mask
        hist_mask_arr = np.array(hist_mask, dtype=np.float32)
        hist_rate_augment = hist_rate_augment * hist_mask_arr

        # Precompute Extension B observation augmentation (independent of item batch)
        ext_kernel = getattr(args, 'ext_kernel', 'none')
        obs_aug_base = None
        if ext_kernel != 'none' and hist_ts is not None:
            tau_kernel = getattr(args, 'tau_kernel', 2592000)
            obs_aug_base, _ = augment_with_timestamps(
                item_embs, hist_item, np.array(hist_ts),
                tau_kernel, item_embs, np.arange(1),
            )

        # --- Phase 1: Precompute Cholesky ONCE per user batch ---
        precompute_t0 = time.time()
        gp_kernel, obs_data, obs_values, cached_chol, cached_solve = precompute_gp(
            item_embs, hist_item, hist_rate_augment, args,
            obs_augmented=obs_aug_base,
        )
        precompute_time = time.time() - precompute_t0

        # Pre-allocate arrays for this user batch (Phase 2)
        mean_gpr = np.empty((num_users, item_count), dtype=np.float32)
        std_gpr = np.empty((num_users, item_count), dtype=np.float32)
        if args.gpr_method == 'thompson++':
            rating_pred = np.empty((51, num_users, item_count), dtype=np.float32)
        else:
            rating_pred = np.empty((num_users, item_count), dtype=np.float32)

        for batch_id in range(num_batches):
            start = batch_id * batch_size
            end = start + batch_size
            if batch_id == num_batches - 1:
                if start < item_count:
                    end = item_count
                else:
                    break
            item_batch_index = np.arange(item_count)[start:end]

            # Build candidate points for this batch
            if ext_kernel != 'none' and hist_ts is not None:
                _, cand_aug = augment_with_timestamps(
                    item_embs, hist_item, np.array(hist_ts),
                    tau_kernel, item_embs, item_batch_index,
                )
                candidate_points = cand_aug
            else:
                candidate_points = item_embs[item_batch_index]

            # Use cached Cholesky — only cross-covariance computed here
            jax_gpr = predict_gp_batch(
                gp_kernel, obs_data, obs_values, cached_chol,
                cached_solve, candidate_points, args,
            )

            batch_mean = np.array(jax_gpr.mean())
            batch_std = np.array(jax_gpr.stddev())

            # Fill pre-allocated arrays
            mean_gpr[:, start:end] = batch_mean
            std_gpr[:, start:end] = batch_std
            if args.gpr_method == 'thompson':
                rating_pred[:, start:end] = np.array(jax_gpr.sample(seed=init_key))
            elif args.gpr_method == 'thompson++':
                rating_pred[:, :, start:end] = np.array(jax_gpr.sample(sample_shape=51, seed=init_key))
            elif args.gpr_method == 'ucb':
                rating_pred[:, start:end] = batch_mean + args.gamma * batch_std

        elapsed = time.time() - st_time
        predict_time = elapsed - precompute_time
        total_users_done += num_users
        user_batch_idx += 1
        total_elapsed = time.time() - gpr_start_time
        print(f'User batch {user_batch_idx}: {num_users} users, '
              f'GPR: {elapsed:.1f}s (precompute: {precompute_time:.1f}s, '
              f'predict: {predict_time:.1f}s), '
              f'total: {total_elapsed:.0f}s, users done: {total_users_done}')

        assert np.isnan(rating_pred.sum()) == 0
        if args.gpr_method == 'thompson++':
            rating_pred_cum, rec_list = get_topn_thompson(rating_pred, hist_item)
        else:
            _, rec_list = get_topn(rating_pred, hist_item, topn)
            rating_pred_cum = rating_pred

        all_rating_pred.append(rating_pred_cum)
        all_mean_gpr.append(mean_gpr)
        all_std_gpr.append(std_gpr)
        all_rec_list.append(rec_list)

    # Stack all user batches (single concatenation at end)
    rating_pred_full = np.concatenate(all_rating_pred, axis=0)
    mean_gpr_full = np.concatenate(all_mean_gpr, axis=0)
    std_gpr_full = np.concatenate(all_std_gpr, axis=0)
    rec_list_full = np.concatenate(all_rec_list, axis=0)

    print(f'GPR complete: {total_users_done} users, {time.time() - gpr_start_time:.1f}s total')
    return rec_list_full, rating_pred_full, mean_gpr_full, std_gpr_full, item_embs
