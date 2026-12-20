# Object Detection in an Urban Environment

A computer vision project from Udacity's Self-Driving Car Engineer course. It fine-tunes pretrained object detectors to find **vehicles, pedestrians and cyclists** in camera images from the [Waymo Open Dataset](https://waymo.com/open/), then deploys the best one to annotate a driving video.

## What was done

1. **Trained three models.** COCO-pretrained detectors were fine-tuned on 640x640 Waymo images with the TensorFlow Object Detection API, running on AWS SageMaker.
2. **Compared them** on the validation set using COCO metrics (mAP, AP50, AP75).
3. **Deployed the best model** to a SageMaker endpoint and ran it on 100 test frames.
4. **Created a video** of the detections: [`output.avi`](2_run_inference/output.avi).

## Results

| # | Model | Setup | mAP | AP50 | AP75 |
|---|---|---|---|---|---|
| 1 | SSD MobileNet V2 FPNLite | 2000 steps, batch 16 | 0.071 | 0.146 | 0.059 |
| 2 | SSD ResNet50 V1 FPN | 2000 steps, batch 8 | 0.103 | 0.207 | 0.090 |
| 3 | SSD ResNet50 V1 FPN | 6000 steps, batch 8, brightness and contrast augmentation | **0.114** | **0.223** | **0.102** |

Experiment 3 scored highest and was the model deployed.

- **Architecture:** ResNet50 beat MobileNet at the same number of steps, although the batch sizes differed.
- **Longer training and augmentation:** together these added a further 0.011 mAP. They were changed at the same time, so their separate effects are unknown.

## Limitations

- **Small objects are often missed.** For experiment 3, AP is 0.054 on small objects and 0.723 on large ones.
- **Cyclists are rare and score low.** The video uses a score threshold of 0.3 for cyclists and 0.6 for the other classes, which lets through a few false cyclist detections.
- **The models are undertrained.** Training loss was still falling at step 6000.

Possible next steps are training for longer with regular evaluation, using a higher input resolution, adding more cyclist examples, and trying a two-stage detector such as Faster R-CNN.

## Repository layout

| Path | Contents |
|---|---|
| [`1_model_training/`](1_model_training/) | Training notebooks, pipeline configs, metrics and evaluation log |
| [`2_run_inference/`](2_run_inference/) | Deployment notebook and output video |

The full experiment write-up is in the last cell of [`1_train_model.ipynb`](1_model_training/1_train_model.ipynb).

## Running the notebooks

The notebooks are meant to run on AWS SageMaker with the SageMaker Python SDK v3. They also need files from Udacity's starter project that are not included here, such as the Docker build files, `run_training.sh`, `visualization_utils` and the test frames. Training used an `ml.g5.xlarge` instance and inference an `ml.g4dn.xlarge`. Both are billed by AWS, so delete the endpoint when you finish.
