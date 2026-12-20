# Results (2000 steps each, ml.g5.xlarge)

## Experiment 1: SSD MobileNet V2 FPNLite 640x640
- Job: tf2-object-detection-2026-12-19-19-01-01-400, billable 1249 s
- Batch 16, lr base 0.01
- mAP 0.071 | AP50 0.146 | AP75 0.059
- AP small/medium/large: 0.023 / 0.264 / 0.594
- AR@100: 0.097
- Model: s3://sagemaker-us-east-1-133882759615/tf2-object-detection/tf2-object-detection-2026-12-19-19-01-01-400/output/model.tar.gz

## Experiment 2: SSD ResNet50 V1 FPN 640x640
- Job: tf2-object-detection-2026-12-19-20-05-34-208, billable 1114 s
- Batch 8, lr base 0.005
- mAP 0.103 | AP50 0.207 | AP75 0.090
- AP small/medium/large: 0.050 / 0.334 / 0.765
- AR@100: 0.149
- Model: s3://sagemaker-us-east-1-133882759615/tf2-object-detection/tf2-object-detection-2026-12-19-20-05-34-208/output/model.tar.gz

## Notes
- Cyclist label id is 4, so num_classes is 4 in both configs
- Image pinned to tensorflow/models commit 66e22c445732c82a0b58289f60c4e48476693971 (master needs Python 3.9+, image has 3.8)
- Batch sizes differ between the two models
- Validation loss and per-class AP: still to collect

## Experiment 3: SSD ResNet50 V1 FPN, 6000 steps, plus brightness/contrast augmentation
- Batch 8, lr base 0.005, same as experiment 2, apart from 6000 steps and the added augmentation
- Metrics and job name: to be added
- Exp 3 billable: 2696 s (about 45 min, about $1.06)
- Exp 3 job: tf2-object-detection-2026-12-19-20-37-13-589
- mAP 0.114 | AP50 0.223 | AP75 0.102 | small/medium/large 0.054 / 0.389 / 0.723
- Model: s3://sagemaker-us-east-1-133882759615/tf2-object-detection/tf2-object-detection-2026-12-19-20-37-13-589/output/model.tar.gz
- Chosen for deployment: highest mAP of the three

## Validation vs training loss (experiment 3, ckpt-7 = step 6000)
Validation (12 val segments, local CPU eval without include_metrics_per_category): total 0.7847 (loc 0.3378, cls 0.2201, reg 0.2269); mAP 0.114.
Training (mean of logged values, steps 5500-6000): total 0.4641 (loc 0.1338, cls 0.1035, reg 0.2269).
Ratio validation/training: total 1.69x; excluding regularization 2.35x.
Experiment 1 (MobileNet, step 2000): validation 1.3382 vs training 0.5168 (2.6x).
In-job eval for experiments 2 and 3 crashed (ValueError: Category stats do not exist) with include_metrics_per_category on. Experiment 3 re-run without it was clean. Experiment 2 not re-run.
