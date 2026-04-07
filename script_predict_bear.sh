#!/bin/bash

for pct in 10 20 30 40; do
  # best_ckpt=$(realpath runs/benchmark_noemie/bear/trait_family_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  # ln -sf "${best_ckpt}" runs/benchmark_noemie/bear/trait_family_masking/${pct}/checkpoints/last.ckpt
  python predict.py \
    modality=image \
    experiment=bear \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_family_masking/bear__img_${pct}.csv \
    run.name=bear_img/image/trait_family_masking/${pct} \
    model.image.ckpt_path=runs/benchmark_noemie/bear_img/image/trait_family_masking/${pct}/checkpoints/last.ckpt
done

for pct in 10 20 30 40; do
  # best_ckpt=$(realpath runs/benchmark_noemie/bear/trait_family_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  # ln -sf "${best_ckpt}" runs/benchmark_noemie/bear/trait_family_masking/${pct}/checkpoints/last.ckpt
  python predict.py \
    modality=multimodal \
    experiment=bear \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_family_masking/bear__img_${pct}.csv \
    run.name=bear_img/multimodal/trait_family_masking/${pct} \
    model.multimodal.ckpt_path=runs/benchmark_noemie/bear_img/multimodal/trait_family_masking/${pct}/checkpoints/last.ckpt
done



for pct in 10 20 30 40 50 60 70 80 90; do
  # best_ckpt=$(realpath runs/benchmark_noemie/bear/uniform_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  # ln -sf "${best_ckpt}" runs/benchmark_noemie/bear/uniform_masking/${pct}/checkpoints/best.ckpt
  python predict.py \
    modality=image \
    experiment=bear \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    data.dataset.data_frame_path=datasets/benchmark_noemie/uniform_masking/bear__img_${pct}.csv \
    run.name=bear_img/image/uniform_masking/${pct} \
    model.image.ckpt_path=runs/benchmark_noemie/bear_img/image/uniform_masking/${pct}/checkpoints/last.ckpt
done

for pct in 10 20 30 40 50 60 70 80 90; do
  # best_ckpt=$(realpath runs/benchmark_noemie/bear/uniform_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  # ln -sf "${best_ckpt}" runs/benchmark_noemie/bear/uniform_masking/${pct}/checkpoints/best.ckpt
  python predict.py \
    modality=multimodal \
    experiment=bear \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    data.dataset.data_frame_path=datasets/benchmark_noemie/uniform_masking/bear__img_${pct}.csv \
    run.name=bear_img/multimodal/uniform_masking/${pct} \
    model.multimodal.ckpt_path=runs/benchmark_noemie/bear_img/multimodal/uniform_masking/${pct}/checkpoints/last.ckpt
done

for pct in 10 20 30; do
  # best_ckpt=$(realpath runs/benchmark_noemie/bear/trait_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  # ln -sf "${best_ckpt}" runs/benchmark_noemie/bear/trait_masking/${pct}/checkpoints/last.ckpt
  python predict.py \
    modality=image \
    experiment=bear \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_masking/bear__img_${pct}.csv \
    run.name=bear_img/image/trait_masking/${pct} \
    model.image.ckpt_path=runs/benchmark_noemie/bear_img/image/trait_masking/${pct}/checkpoints/last.ckpt
done

for pct in 10 20 30; do
  # best_ckpt=$(realpath runs/benchmark_noemie/bear/trait_masking/${pct}/checkpoints/best-epoch*.ckpt 2>/dev/null | head -n 1)  
  # ln -sf "${best_ckpt}" runs/benchmark_noemie/bear/trait_masking/${pct}/checkpoints/last.ckpt
  python predict.py \
    modality=multimodal \
    experiment=bear \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_masking/bear__img_${pct}.csv \
    run.name=bear_img/multimodal/trait_masking/${pct} \
    model.multimodal.ckpt_path=runs/benchmark_noemie/bear_img/multimodal/trait_masking/${pct}/checkpoints/last.ckpt
done