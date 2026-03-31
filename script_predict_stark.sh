#!/bin/bash
for pct in 10 20 30; do
  best_ckpt=$(realpath runs/benchmark_noemie/stark/trait_family_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  ln -sf "${best_ckpt}" runs/benchmark_noemie/stark/trait_family_masking/${pct}/checkpoints/best.ckpt
  python predict.py \
    modality=tabular \
    experiment=bear \
    "data.field_lengths_tabular=[4,6,2,4]" \
    data.dataset.n_features=8 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_family_masking/stark${pct}.csv \
    run.name=stark/trait_family_masking/${pct} \
    model.tabular.ckpt_path=runs/benchmark_noemie/stark/trait_family_masking/${pct}/checkpoints/best.ckpt
done

for pct in 10 20 30 40 50 60 70 80 90; do
  best_ckpt=$(realpath runs/benchmark_noemie/stark/uniform_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  ln -sf "${best_ckpt}" runs/benchmark_noemie/stark/uniform_masking/${pct}/checkpoints/best.ckpt
  python predict.py \
    modality=tabular \
    experiment=bear \
    "data.field_lengths_tabular=[4,6,2,4]" \
    data.dataset.n_features=8 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/uniform_masking/stark${pct}.csv \
    run.name=stark/uniform_masking/${pct} \
    model.tabular.ckpt_path=runs/benchmark_noemie/stark/uniform_masking/${pct}/checkpoints/best.ckpt
done

for pct in 10 20; do
  best_ckpt=$(realpath runs/benchmark_noemie/stark/trait_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  ln -sf "${best_ckpt}" runs/benchmark_noemie/stark/trait_masking/${pct}/checkpoints/best.ckpt
  python predict.py \
    modality=tabular \
    experiment=bear \
    "data.field_lengths_tabular=[4,6,2,4]" \
    data.dataset.n_features=8 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_masking/stark${pct}.csv \
    run.name=stark/trait_masking/${pct} \
    model.tabular.ckpt_path=runs/benchmark_noemie/stark/trait_masking/${pct}/checkpoints/best.ckpt
done