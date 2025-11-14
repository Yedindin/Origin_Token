#!/bin/bash

# python -m torch.distributed.launch --nproc_per_node=1 --use_env train.py \

python train_jk_x.py \
--training-dataset GLDv2 \
--imsize 512 \
--batch-size 16 \
--num-workers 16 \
--device cuda \
--num-epochs 500 \
--val-epoch 100 \
--warmup-epochs 0 \
--warmup-lr 0.0001 \
--base-lr 0.001 \
--final-lr 0 \
--momentum 0.9 \
--weight-decay 0.0001 \
--clip_max_norm -1.0 \
--update-every 1 \
--seed 11 \
--resume /home/piai/yejin/ieoo0321/Origin_Token/pretrained/epoch250_XSR.pth