#!/bin/bash

for pct in 10 20 30 40 50 60 70 80 90; do
  python train.py \
    modality=image \
    experiment=bear \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/uniform_masking/bear__img_${pct}.csv \
    run.name=bear_img/image/uniform_masking/${pct} \
    trainer.max_epochs=500
done

for pct in 10 20 30 40 50 60 70 80 90 ; do
  python train.py \
    modality=tabular \
    experiment=bear \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/uniform_masking/bear__img_${pct}.csv \
    run.name=bear_img/tabular/uniform_masking/${pct} \
    trainer.max_epochs=1000
done

for pct in 10 20 30 40 50 60 70 80 90; do
  python train.py \
    modality=multimodal \
    experiment=bear \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/uniform_masking/bear__img_${pct}.csv \
    run.name=bear_img/multimodal/uniform_masking/${pct} \
    model.tabular.ckpt_path=runs/benchmark_noemie/bear_img/tabular/uniform_masking/${pct}/checkpoints/last.ckpt \
    model.image.ckpt_path=runs/benchmark_noemie/bear_img/image/uniform_masking/${pct}/checkpoints/last.ckpt \
    trainer.max_epochs=300
done




for pct in 10 20 30; do
  python train.py \
    modality=image \
    experiment=bear \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_masking/bear__img_${pct}.csv \
    run.name=bear_img/image/trait_masking/${pct} \
    trainer.max_epochs=500
done

for pct in 10 20 30; do
  python train.py \
    modality=tabular \
    experiment=bear \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_masking/bear__img_${pct}.csv \
    run.name=bear_img/tabular/trait_masking/${pct} \
    trainer.max_epochs=1000
done

for pct in 10 20 30; do
  python train.py \
    modality=multimodal \
    experiment=bear \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_masking/bear__img_${pct}.csv \
    run.name=bear_img/multimodal/trait_masking/${pct} \
    model.tabular.ckpt_path=runs/benchmark_noemie/bear_img/tabular/trait_masking/${pct}/checkpoints/last.ckpt \
    model.image.ckpt_path=runs/benchmark_noemie/bear_img/image/trait_masking/${pct}/checkpoints/last.ckpt \
    trainer.max_epochs=300
done



for pct in 10 20 30 40; do
  python train.py \
    modality=image \
    experiment=bear \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_family_masking/bear__img_${pct}.csv \
    run.name=bear_img/image/trait_family_masking/${pct} \
    trainer.max_epochs=500
done

for pct in 10 20 30 40; do
  python train.py \
    modality=tabular \
    experiment=bear \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_family_masking/bear__img_${pct}.csv \
    run.name=bear_img/tabular/trait_family_masking/${pct} \
    trainer.max_epochs=1000
done

for pct in 10 20 30 40; do
  python train.py \
    modality=multimodal \
    experiment=bear \
    data.dataset.dir_image_path=datasets/mouquet_bear/jpg \
    "data.field_lengths_tabular=[3]" \
    data.dataset.n_features=19 \
    data.dataset.data_frame_path=datasets/benchmark_noemie/trait_family_masking/bear__img_${pct}.csv \
    run.name=bear_img/multimodal/trait_family_masking/${pct} \
    model.tabular.ckpt_path=runs/benchmark_noemie/bear_img/tabular/trait_family_masking/${pct}/checkpoints/last.ckpt \
    model.image.ckpt_path=runs/benchmark_noemie/bear_img/image/trait_family_masking/${pct}/checkpoints/last.ckpt \
    trainer.max_epochs=300
done

