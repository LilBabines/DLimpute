$types = @("block", "family")
$ps = 1..1

foreach ($type in $types) {
    foreach ($p in $ps) {
        $pct = "0.$p"

        python predict.py `
            modality=multimodal `
            experiment=larve `
            data.dataset.data_frame_path="datasets/larve/$type`_masking/benchmark_full_$p`_with_image.csv" `
            run.name="$type`_masking/benchmark_full_$p" `
            model.multimodal.ckpt_path="runs/larve/multimodal/$type`_masking/benchmark_full_$p/checkpoints/best.ckpt"
    }
}