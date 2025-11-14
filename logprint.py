import os
import numpy as np
from tqdm import tqdm

import torch.nn.functional as F

import logging
from time import strftime, localtime

import ipdb
import pandas as pd

import csv
import ast

import shutil
import torch

from loguru import logger


def log_print(sorted_indices, sorted_distances, query_order, ref_indices, ref_names=None, args=None):
    start_time_stamp = strftime("%m-%d_%H%M", localtime())
    cur_fname = os.path.basename(__file__).rstrip('.py')
    log_save_dir = os.path.join('./logs', f'{cur_fname}_{start_time_stamp}.log')

    logger.add(log_save_dir, format="{message}", level="DEBUG")
    # logger.debug("This is a debug message")

    # logging.basicConfig(filename=log_save_dir, \
    #         level=logging.DEBUG, format='%(asctime)s - %(message)s', datefmt='%H:%M:%S')
    
    output_shape = []
    names = []
    lists = []

    # gt_loader = DataLoader(gt_dataset, batch_size=1, shuffle=False)
    df = pd.read_csv(args.testcsv)
    gt_len = sorted_distances.shape[1]

    count_50, count_500, count_1000, count_2000, count_3000, total = [0] * 6

    TOP_50 = 50
    TOP_500 = 500
    TOP_1000 = 1000
    TOP_2000 = 2000
    TOP_3000 = 3000

    # with open(csv_file, 'w', newline='') as csvfile:
    # writer = csv.writer(csvfile)
    # writer.writerow(['filename', 'top_50_indices', 'top_50_distances'])
    for qidx, (top_ranks, top_distances, query_file_name) in tqdm(enumerate(zip(sorted_indices, sorted_distances, query_order))):
        try:
            gt_file_name = df[df['cropped'] == query_file_name]['gt'].iloc[0]  # 첫 번째 일치하는 값 가져오기
        except:
            continue
        gt_indices = [ref_indices[gt_label] for gt_label in ast.literal_eval(gt_file_name)]

        top50_list = top_ranks[:TOP_50]
        top500_list = top_ranks[:TOP_500]
        top1000_list = top_ranks[:TOP_1000]
        top2000_list = top_ranks[:TOP_2000] # 0 부터
        top3000_list = top_ranks[:TOP_3000]
        
        top50_distances = top_distances[:TOP_50]
        # top index에 있으면 카운팅
        best_rank = float('inf')
        
        for gt_index in gt_indices:
            involve_index = (top_ranks == gt_index).nonzero(as_tuple=True)[0]
            if len(involve_index) > 0:  # 정답이 랭킹에 있는 경우
                rank = involve_index[0].item()  # 첫 번째 매치의 순위
                if rank < best_rank:
                    best_rank = rank
                    
        if best_rank != float('inf'):  
            if best_rank < TOP_50:
                count_50 += 1
            if best_rank < TOP_500:
                count_500 += 1
            if best_rank < TOP_1000:
                count_1000 += 1
            if best_rank < TOP_2000:
                count_2000 += 1
            if best_rank < TOP_3000:
                count_3000 += 1            
                
                sample_save = False
                if sample_save:
                    import os.path as osp
                    from_path = './data/PoliceLab/도메인 분리/transper_paper'
                    to_path = './data/PoliceLab/sample'
                    shutil.copyfile(osp.join(from_path, query_file_name) + '.png', osp.join(to_path, query_file_name) + '.png')
                
        total += 1

        # import ipdb; ipdb.set_trace()
        logger.debug(f"query_number: {query_file_name}, gt_query_label:{gt_file_name}")
        # logger.debug(f"top 1% distance index: {[i.item() for i in top1pct_list]}")
        # logger.debug(f"top 5% distance index: {[i.item() for i in top5pct_list]}")
        # logger.debug(f"top 10% distance index: {[i.item() for i in top10pct_list]}")
        logger.debug(f"top 50 distance index: {top50_list}")
        logger.debug(f'count top 50 accuracy: {count_50} / total: {total}')
        logger.debug(f'count top 500 accuracy: {count_500} / total: {total}')
        logger.debug(f'count top 1000 accuracy: {count_1000} / total: {total}')
        logger.debug(f'count top 2000 accuracy: {count_2000} / total: {total}')
        logger.debug(f'count top 3000 accuracy: {count_3000} / total: {total}\n')

        # values = top50_distances.cpu().tolist()

        # min_val = values[0] - 0.05
        # max_val = values[-1] + 0.01

        # # 백분위수 계산
        # similarity = [(value - min_val) / (max_val - min_val) * 100 for value in values][::-1]

        # top50_filenames = list(map(lambda x: list(ref_indices.keys())[x], top50_list.cpu().tolist()))

        # writer.writerow([query_file_name] + [top50_filenames] + [similarity])

        # # if qidx % 25 == 0:
        # #     del gt_indices
        # #     gc.collect()
        # #     torch.cuda.empty_cache()
        # tmp = []
        # names.append(query_file_name)

        # for j in top_ranks:
        #     tmp.append(ref_names[j])

        # lists.append(tmp[:])
    
    logger.debug(f"query_feat.shape: {output_shape}")
    logger.debug(f'Final top 50 accuracy: {(count_50 / total) * 100} %')
    logger.debug(f'FINAL top 500 accuracy: {(count_500 / total) * 100} %')
    logger.debug(f'FINAL top 1000 accuracy: {(count_1000 / total) * 100} %')
    logger.debug(f'FINAL top 2000 accuracy: {(count_2000 / total) * 100} %')
    logger.debug(f'FINAL top 3000 accuracy: {(count_3000 / total) * 100} %')

    # df = pd.DataFrame({'cropped': names, 'gt': lists})
    # df.to_csv('retrieval_results_top100.csv', index=False)

    return [(count_50 / total) * 100, (count_500 / total) * 100, (count_1000 / total) * 100, (count_2000 / total) * 100, (count_3000 / total) * 100]
