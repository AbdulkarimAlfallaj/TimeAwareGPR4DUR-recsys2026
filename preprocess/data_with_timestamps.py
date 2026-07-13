"""Preprocessing script that preserves Unix timestamps.

Usage:
    python data_with_timestamps.py ml1m 25

Produces data files with format:
    user_id, item_id, positional_index, exp_rating, imp_rating, unix_timestamp
"""

import os
import sys
import json
import gzip
import random
from collections import defaultdict
from datetime import datetime

import numpy as np

random.seed(1230)

name = 'ml1m'
filter_size = 25
if len(sys.argv) > 1:
    name = sys.argv[1]
if len(sys.argv) > 2:
    filter_size = int(sys.argv[2])

users = defaultdict(list)
item_count = defaultdict(int)


def read_from_amazon(source):
    # Support both plain JSON and gzipped JSON
    if source.endswith('.gz'):
        opener = gzip.open(source, 'rt', encoding='utf-8')
    else:
        opener = open(source, 'r')
    with opener as f:
        for line in f:
            r = json.loads(line.strip())
            uid = r['reviewerID']
            iid = r['asin']
            item_count[iid] += 1
            ts = float(r['unixReviewTime'])
            rating = int(r.get('overall', 0))
            users[uid].append((iid, ts, rating))


def read_from_taobao(source):
    with open(source, 'r') as f:
        for line in f:
            conts = line.strip().split(',')
            uid = int(conts[0])
            iid = int(conts[1])
            if conts[3] != 'pv':
                continue
            item_count[iid] += 1
            ts = int(conts[4])
            users[uid].append((iid, ts, 0))


def read_from_ml20m(source):
    """ML-20M uses CSV format: userId,movieId,rating,timestamp"""
    with open(source, 'r') as f:
        header = f.readline()  # skip header
        for line in f:
            conts = line.strip().split(',')
            uid = int(conts[0])
            iid = int(conts[1])
            item_count[iid] += 1
            ts = int(conts[3])
            rating = int(float(conts[2]))
            users[uid].append((iid, ts, rating))


def read_from_ml1m(source):
    with open(source, 'r') as f:
        for line in f:
            conts = line.strip().split('::')
            uid = int(conts[0])
            iid = int(conts[1])
            item_count[iid] += 1
            ts = int(conts[3])
            rating = int(conts[2])
            users[uid].append((iid, ts, rating))


if name == 'book':
    read_from_amazon('../data_raw/reviews_Books_5.json')
elif name == 'beauty':
    read_from_amazon('../data_raw/All_Beauty.json')
elif name == 'taobao':
    read_from_taobao('../data_raw/UserBehavior.csv')
elif name == 'ml20m':
    read_from_ml20m('../data_raw/ml-20m/ratings.csv')
elif 'ml1m' in name:
    read_from_ml1m('../data_raw/ratings.dat')
elif name == 'cd':
    cd_path = '../data_raw/CDs_and_Vinyl.json'
    if not os.path.exists(cd_path) and os.path.exists(cd_path + '.gz'):
        cd_path = cd_path + '.gz'
    read_from_amazon(cd_path)

items = list(item_count.items())
items.sort(key=lambda x: x[1], reverse=True)

item_total = 0
for index, (iid, num) in enumerate(items):
    if num >= filter_size:
        item_total = index + 1
    else:
        break

item_map = dict(zip(
    [items[i][0] for i in range(item_total)],
    list(range(item_total))
))
num_items = len(item_map)

user_ids = list(users.keys())
filter_user_ids = []
for user in user_ids:
    item_list = users[user]
    index = 0
    for item, timestamp, rating in item_list:
        if item in item_map:
            index += 1
    if index >= filter_size:
        filter_user_ids.append(user)
user_ids = filter_user_ids

random.shuffle(user_ids)
num_users = len(user_ids)
user_map = dict(zip(user_ids, list(range(num_users))))
split_1 = int(num_users * 0.8)
split_2 = int(num_users * 0.9)
train_users = user_ids[:split_1]
valid_users = user_ids[split_1:split_2]
test_users = user_ids[split_2:]


def export_map(filepath, map_dict):
    with open(filepath, 'w') as f:
        for key, value in map_dict.items():
            f.write('%s,%d\n' % (key, value))


def export_data(filepath, user_list):
    """Export data with Unix timestamps preserved.

    Output format for rated datasets:
        user_id, item_id, positional_index, exp_rating, imp_rating, unix_timestamp
    Output format for unrated datasets:
        user_id, item_id, positional_index, 0, 0, unix_timestamp
    """
    total_data = 0
    with open(filepath, 'w') as f:
        for user in user_list:
            if user not in user_map:
                continue
            item_list = users[user]
            item_list.sort(key=lambda x: x[1])
            index = 0
            if name != 'taobao':
                for item, timestamp, rating in item_list:
                    if item in item_map:
                        # Compute implicit rating (1 if rating >= 4, else 0)
                        imp_rating = 1 if rating >= 4 else 0
                        f.write('%d,%d,%d,%d,%d,%d\n' % (
                            user_map[user], item_map[item], index,
                            rating, imp_rating, int(timestamp)
                        ))
                        index += 1
                        total_data += 1
            else:
                for item, timestamp, _rating in item_list:
                    if item in item_map:
                        f.write('%d,%d,%d,%d,%d,%d\n' % (
                            user_map[user], item_map[item], index,
                            0, 0, int(timestamp)
                        ))
                        index += 1
                        total_data += 1
    return total_data


# Use _ts suffix for timestamp-preserving data directory
path = '../data/' + name + '_data_ts/'
if not os.path.exists(path):
    os.makedirs(path, exist_ok=True)

export_map(path + name + '_user_map.txt', user_map)
export_map(path + name + '_item_map.txt', item_map)

total_train = export_data(path + name + '_train.txt', train_users)
total_valid = export_data(path + name + '_valid.txt', valid_users)
total_test = export_data(path + name + '_test.txt', test_users)

# Also create train_valid combined file
total_train_valid = export_data(
    path + name + '_train_valid.txt',
    train_users + valid_users
)

print('total behaviors: ', total_train + total_valid + total_test)
print("num_users:", num_users)
print("num_items:", num_items)
print("density:", float((total_train + total_valid + total_test) / num_users / num_items))
print("avg degree:", float(total_train + total_valid + total_test) / num_users)

# Compute timestamp statistics
all_timestamps = []
for user in user_ids:
    item_list = users[user]
    for item, timestamp, *rest in item_list:
        if item in item_map:
            all_timestamps.append(int(timestamp))

ts_array = np.array(all_timestamps)
print("\n--- Timestamp Statistics ---")
print(f"Min timestamp: {ts_array.min()} ({datetime.fromtimestamp(ts_array.min())})")
print(f"Max timestamp: {ts_array.max()} ({datetime.fromtimestamp(ts_array.max())})")
print(f"Span: {(ts_array.max() - ts_array.min()) / 86400:.1f} days")
print(f"Median inter-event time: {np.median(np.diff(np.sort(ts_array))) / 3600:.1f} hours")
