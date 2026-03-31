#!/bin/bash

for pct in 30; do
  python train.py \
    modality=tabular \
    experiment=bear \
    "data.field_lengths_tabular=[4,6,2,4]" \
    data.dataset.n_features=8 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_family_masking/stark${pct}.csv \
    run.name=stark/trait_family_masking/${pct}
done

# for pct in 10 20 30 40 50 60 70 80 90; do
#   python train.py \
#     modality=tabular \
#     experiment=bear \
#     "data.field_lengths_tabular=[4,6,2,4]" \
#     data.dataset.n_features=8 \
#     data.dataset.data_frame_path=datasets/benchmark_noemie/trait_masking/stark${pct}.csv \
#     run.name=stark/trait_masking/${pct}
# done


# for pct in 10 20 30 40 50 60 70 80 90; do
#   python train.py \
#     modality=tabular \
#     experiment=bear \
#     "data.field_lengths_tabular=[11, 3, 3, 4, 10, 5]" \
#     data.dataset.n_features=22 \
#     data.dataset.data_frame_path=datasets/benchmark_noemie/uniform_masking/birdlife_${pct}.csv \
#     run.name=birdlife/uniform_masking/${pct}
# done