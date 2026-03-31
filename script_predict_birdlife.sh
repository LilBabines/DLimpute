#!/bin/bash
for pct in 10 20 30 40 50 60 70 80 90; do
  best_ckpt=$(realpath runs/benchmark_noemie/birdlife/trait_family_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  ln -sf "${best_ckpt}" runs/benchmark_noemie/birdlife/trait_family_masking/${pct}/checkpoints/best.ckpt
  python predict.py \
    modality=tabular \
    experiment=bear \
    "data.field_lengths_tabular=[11,3,3,4,10,5]" \
    data.dataset.n_features=22 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_family_masking/birdlife_${pct}.csv \
    run.name=birdlife/trait_family_masking/${pct} \
    model.tabular.ckpt_path=runs/benchmark_noemie/birdlife/trait_family_masking/${pct}/checkpoints/best.ckpt
done

for pct in 10 20 30 40 50 60 70 80 90; do
  best_ckpt=$(realpath runs/benchmark_noemie/birdlife/uniform_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  ln -sf "${best_ckpt}" runs/benchmark_noemie/birdlife/uniform_masking/${pct}/checkpoints/best.ckpt
  python predict.py \
    modality=tabular \
    experiment=bear \
    "data.field_lengths_tabular=[11,3,3,4,10,5]" \
    data.dataset.n_features=22 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/uniform_masking/birdlife_${pct}.csv \
    run.name=birdlife/uniform_masking/${pct} \
    model.tabular.ckpt_path=runs/benchmark_noemie/birdlife/uniform_masking/${pct}/checkpoints/best.ckpt
done

for pct in 10 20 30 40 50 60; do
  best_ckpt=$(realpath runs/benchmark_noemie/birdlife/trait_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  ln -sf "${best_ckpt}" runs/benchmark_noemie/birdlife/trait_masking/${pct}/checkpoints/best.ckpt
  python predict.py \
    modality=tabular \
    experiment=bear \
    "data.field_lengths_tabular=[11,3,3,4,10,5]" \
    data.dataset.n_features=22 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_masking/birdlife_${pct}.csv \
    run.name=birdlife/trait_masking/${pct} \
    model.tabular.ckpt_path=runs/benchmark_noemie/birdlife/trait_masking/${pct}/checkpoints/best.ckpt
done