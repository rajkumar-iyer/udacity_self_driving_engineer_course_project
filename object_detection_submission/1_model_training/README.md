# Object Detection in an Urban Environment: model training

Three COCO-pretrained detectors were fine-tuned on the Waymo data (classes: vehicle, pedestrian, cyclist) with the TF Object Detection API on AWS SageMaker.

| # | Model | Setup | mAP | AP50 | AP75 | Config | Notebook |
|---|---|---|---|---|---|---|---|
| 1 | SSD MobileNet V2 FPNLite | 2000 steps, batch 16 | 0.071 | 0.146 | 0.059 | `configs/pipeline_ssd_mobilenet.config` | `1_train_model_ssd_mobilenet.ipynb` |
| 2 | SSD ResNet50 V1 FPN | 2000 steps, batch 8 | 0.103 | 0.207 | 0.090 | `configs/pipeline_ssd_resnet50.config` | `1_train_model_ssd_resnet50.ipynb` |
| 3 | SSD ResNet50 V1 FPN | 6000 steps, batch 8, brightness and contrast augmentation | **0.114** | 0.223 | 0.102 | `configs/pipeline_ssd_resnet50_exp3.config` | `1_train_model.ipynb` |

**Best model: experiment 3.** It was deployed for the inference video. `source_dir/pipeline.config` is the config it was trained with.

The summary of experiments, including the validation-vs-training loss discussion, is in the last markdown cell of `1_train_model.ipynb`. Supporting numbers are in `results_notes.md` and `eval_exp3_validation.log`.

Notes:
- The in-job evaluation for experiments 2 and 3 failed after printing the COCO table (`Category stats do not exist`) because `include_metrics_per_category` was on. mAP values are unaffected. Experiment 3's validation loss was recomputed from its saved checkpoint without that option.
- The experiment 3 notebook is `1_train_model.ipynb`.
