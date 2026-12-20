# Deployment and inference

- `2_deploy_model.ipynb`: deploys the best model (experiment 3, SSD ResNet50, 6000 steps) to a SageMaker endpoint and runs it on the test frames. The endpoint is deleted in the last cell.
- `output.avi`: 100 frames at 10 fps with vehicle, pedestrian and cyclist detections.

Display thresholds are class-specific: 0.6 for vehicle and pedestrian, 0.3 for cyclist. Cyclist is a rare class and the model scores it low, so no cyclist passes 0.6 in this clip. The lower cyclist threshold also produces a few false positives, for example a walking pedestrian labelled as a cyclist in one frame.
