import sys
import json
import ast
import gzip

name = 'taobao'
if len(sys.argv) > 1:
    name = sys.argv[1]

item_cate = {}
item_map = {}
cate_map = {}
with open('../data/%s_data/%s_item_map.txt' % (name, name), 'r') as f:
    for line in f:
        conts = line.strip().split(',')
        item_map[conts[0]] = conts[1]

if name == 'taobao':
    with open('../data_raw/UserBehavior.csv', 'r') as f:
        for line in f:
            conts = line.strip().split(',')
            iid = conts[1]
            if conts[3] != 'pv':
                continue
            cid = conts[2]
            if iid in item_map:
                if cid not in cate_map:
                    cate_map[cid] = len(cate_map)
                item_cate[item_map[iid]] = [cate_map[cid]]
elif name == 'book':
    with open('meta_Books.json', 'r') as f:
        for line in f:
            r = ast.literal_eval(line.strip())
            iid = r['asin']
            cates = r['categories']
            if iid not in item_map:
                continue
            cate = cates[0][-1]
            if cate not in cate_map:
                cate_map[cate] = len(cate_map)
            item_cate[item_map[iid]] = cate_map[cate]
elif name == 'beauty':
    with open('meta_All_Beauty.json', 'r') as f:
        for line in f:
            r = ast.literal_eval(line.strip())
            iid = r['asin']
            cates = r['category']
            if iid not in item_map:
                continue
            if cates == []:
                cate = 'xx'
            else:
                cate = cates[0][-1]
            if cate not in cate_map:
                cate_map[cate] = len(cate_map)
            item_cate[item_map[iid]] = cate_map[cate]
elif name == 'ml1m' or name == 'ml1m_exp':
    with open('../data_raw/movies.dat', 'r', encoding='latin-1') as f:
        for line in f:
            conts = line.strip().split('::')

            iid = conts[0]
            cates = conts[2]
            if iid not in item_map:
                continue
            if cates == []:
                cate = 'xx'
            else:
                cate = cates[:3]
            if cate not in cate_map:
                cate_map[cate] = len(cate_map)
            item_cate[item_map[iid]] = cate_map[cate]
elif name == 'ml20m':
    import csv
    with open('../data_raw/ml-20m/movies.csv', 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            iid = row[0]
            genres = row[2]
            if iid not in item_map:
                continue
            if not genres or genres == '(no genres listed)':
                cate = 'xx'
            else:
                cate = genres.split('|')[0][:3]
            if cate not in cate_map:
                cate_map[cate] = len(cate_map)
            item_cate[item_map[iid]] = cate_map[cate]
elif name == 'cd':
    import os
    meta_path = '../data_raw/meta_CDs_and_Vinyl.json'
    meta_path_gz = meta_path + '.gz'
    if os.path.exists(meta_path_gz) and not os.path.exists(meta_path):
        opener = gzip.open(meta_path_gz, 'rt', encoding='utf-8')
    else:
        opener = open(meta_path, 'r')
    with opener as f:
        for line in f:
            try:
                r = json.loads(line.strip())
            except (json.JSONDecodeError, ValueError):
                r = ast.literal_eval(line.strip())
            iid = r.get('asin', '')
            if iid not in item_map:
                continue
            cates = r.get('category', r.get('categories', []))
            if not cates:
                cate = 'xx'
            elif isinstance(cates[0], list):
                cate = cates[0][-1] if cates[0] else 'xx'
            elif len(cates) > 1 and isinstance(cates[1], list):
                cate = cates[1][0][-1] if cates[1] and cates[1][0] else 'xx'
            else:
                cate = str(cates[0]) if cates else 'xx'
            if cate not in cate_map:
                cate_map[cate] = len(cate_map)
            item_cate[item_map[iid]] = cate_map[cate]


with open('../data/%s_data/%s_cate_map.txt' % (name, name), 'w') as f:
    for key, value in cate_map.items():
        f.write('%s,%s\n' % (key, value))
with open('../data/%s_data/%s_item_cate.txt' % (name, name), 'w') as f:
    for key, value in item_cate.items():
        f.write('%s,%s\n' % (key, value))
