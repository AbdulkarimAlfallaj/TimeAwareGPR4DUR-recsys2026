# @title tune_gpr

import pickle
import warnings
warnings.filterwarnings('ignore')
import tensorflow as tf
import tensorflow.compat.v1 as tf
from helper.eval_new import compute_all_metrics
from helper.prediction import generate_full_gpr
from helper.preparation import get_exp_name
from model.model_dnn import Model_DNN
from model.model_gru4rec import Model_GRU4REC
from model.model_mf import Model_MF
from model.model_ydnn import Model_YDNN

# tf.compat.v1.disable_eager_execution()


def run_tune_gpr(num_cate, item_cate_dict, cate_item_map, args):
    # load from args
    gpr_data, test_data = args.gpr_data, args.test_data
    # item_pairwise_sim = args.item_pairwise_sim
    model_type = args.model_type
    exp_name = get_exp_name(args)
    best_model_path = (
            'best_model/' + exp_name + '/'
    )
    print('best_model_path:', best_model_path)
    gpu_options = tf.GPUOptions(allow_growth=True)
    if model_type == 'MF':
        model = Model_MF(args)
    elif model_type == 'DNN' or model_type == 'DNN+':
        model = Model_DNN(args)
    elif model_type == 'YDNN':
        model = Model_YDNN(args)
    elif model_type == 'GRU4REC':
        model = Model_GRU4REC(args)
    with tf.Session(config=tf.ConfigProto(gpu_options=gpu_options)) as sess:
        model.restore(sess, best_model_path)
        # Extension C (bucket): compute bucket taus using item embeddings
        if getattr(args, 'per_user_tau', 'none') == 'bucket' and getattr(args, '_bucket_taus', None) is None:
            item_embs_for_bucket = model.output_item(sess)
            if args.gpr_hist is not None and args.gpr_hist_ts is not None:
                from extensions.ext_c import find_optimal_tau_per_bucket
                import numpy as np
                kernel_params = {
                    'amplitude': args.amp,
                    'length_scale': args.scale,
                    'o_noise': args.o_noise,
                }
                args._bucket_taus = find_optimal_tau_per_bucket(
                    item_embs_for_bucket,
                    args.gpr_hist,
                    np.array(args.gpr_hist_ts, dtype=np.float64),
                    kernel_params,
                    n_buckets=args.n_buckets,
                    decay_type=getattr(args, 'decay_type', 'exponential'),
                )
                print(f'Bucket taus computed: {args._bucket_taus}')
        # Use gpr bucket assignments for tuning phase
        if getattr(args, 'per_user_tau', 'none') == 'bucket':
            args._bucket_assignments = getattr(args, '_bucket_assignments_gpr', None)
        # Truncate holdout for max_users if needed
        max_users = getattr(args, 'max_users', 0)
        if max_users > 0:
            args.gpr_holdout = args.gpr_holdout[:max_users]
            args.gpr_holdout_rate = args.gpr_holdout_rate[:max_users]
        rec_list_full_tune, rating_pred_full_tune, _, _, item_embs = (
            generate_full_gpr(
                sess,
                gpr_data,
                model,
                args,
            )
        )
        (
            cover_tune,
            relevance_tune,
            exposure_tune,
            tail_exposure_tune,
        ) = compute_all_metrics(
            rec_list_full_tune,
            rating_pred_full_tune,
            item_cate_dict,
            # item_pairwise_sim,
            item_embs,
            num_cate,
            args,
            mode='tune',
        )
        # Switch to test bucket assignments for test phase
        if getattr(args, 'per_user_tau', 'none') == 'bucket':
            args._bucket_assignments = getattr(args, '_bucket_assignments_test', None)
        if max_users > 0:
            args.test_holdout = args.test_holdout[:max_users]
            args.test_holdout_rate = args.test_holdout_rate[:max_users]
        rec_list_full_test, rating_pred_full_test, _, _, item_embs = (
            generate_full_gpr(
                sess,
                test_data,
                model,
                args,
            )
        )
        (
            cover_test,
            relevance_test,
            exposure_test,
            tail_exposure_test,
        ) = compute_all_metrics(
            rec_list_full_test,
            rating_pred_full_test,
            item_cate_dict,
            # item_pairwise_sim,
            item_embs,
            num_cate,
            args,
            mode='test',
        )
        ### Save the results.###
        res_dict = {
            'cover_tune': cover_tune,
            'relevance_tune': relevance_tune,
            'exposure_tune': exposure_tune,
            'tail_exposure_tune': tail_exposure_tune,
            'cover_test': cover_test,
            'relevance_test': relevance_test,
            'exposure_test': exposure_test,
            'tail_exposure_test': tail_exposure_test,
        }
        res_save_path = 'tune_gpr/' + exp_name
        if tf.io.gfile.exists(res_save_path) is False:
            tf.io.gfile.makedirs(res_save_path)
        exp_setting = '{}-{}-{}-{}-{}-{}-{}-{}'.format(
            args.gpr_method,
            args.kernel_type,
            args.amp,
            args.scale,
            args.gamma,
            args.o_noise,
            args.p_noise,
            args.decay,
        )
        with tf.io.gfile.GFile(
                res_save_path + '/tune_{}.pickle'.format(exp_setting), mode='wb'
        ) as f:
            pickle.dump(res_dict, f)
