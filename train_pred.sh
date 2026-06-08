#!/bin/bash

types=("block" "family")
ps=(1 2 3 4 5 6 7 8 9)

for type in "${types[@]}"; do
    for p in "${ps[@]}"; do
        python train.py \
            modality=tabular \
            experiment=larve \
            data.dataset.data_frame_path="datasets/larve/strategies/${type}_masking/benchmark_full_${p}.csv" \
            run.name="${type}_masking/benchmark_full_${p}"

        python predict.py \
            modality=tabular \
            experiment=larve \
            data.dataset.data_frame_path="datasets/larve/strategies/${type}_masking/benchmark_full_${p}.csv" \
            run.name="${type}_masking/benchmark_full_${p}" \
            model.tabular.ckpt_path="runs/larve/strategies/tabular/${type}_masking/benchmark_full_${p}/checkpoints/best.ckpt"
    done
done