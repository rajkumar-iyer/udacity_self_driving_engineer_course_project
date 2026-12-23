# Midterm write-up: 3D object detection from lidar

## 1. Data and tools

The vehicle examples come from Sequence 3 of the Waymo Open Dataset (`training_segment-10963653239323173269_1924_000_1944_000_with_camera_labels.tfrecord`). The point-cloud is computed from the range image of the roof-mounted lidar and displayed with Open3D by the function `show_pcl` in `student/objdet_pcl.py` (ID_S1_EX2). Open3D colors the points by height, not by intensity.

`view_vehicles.py` opens this viewer for a chosen frame. It uses the dataset's labels to zoom to each vehicle and to count the lidar points inside its label box.

## 2. Ten vehicles with varying visibility

The examples are sorted by the number of lidar points, from most to fewest. The inspected vehicle is in the red box, and green boxes mark other labelled vehicles. The pictures are enlarged sections of the screenshots from the 3D viewer, and each links to the full screenshot. The vehicle numbers are those of `view_vehicles.py`. Distances, point counts and the share of blocked beams were calculated from the lidar data and the label boxes.

### Example 1

[![Example 1](img/midterm_vehicles/example01.png)](img/midterm_vehicles/frame120_vehicle02.png)

- **Vehicle:** frame 120, vehicle 2, 13.4 m away, 2456 lidar points
- **What is visible:** The rear and the left side are densely covered, and the outline of a station wagon or SUV is easy to recognize. The far side and the front are missing.
- **Why:** The car is close and nothing blocks the view. The missing sides face away from the sensor.

### Example 2

[![Example 2](img/midterm_vehicles/example02.png)](img/midterm_vehicles/frame000_vehicle06.png)

- **Vehicle:** frame 0, vehicle 6, 17.5 m away, 1695 lidar points
- **What is visible:** The left side, the front corner, the hood and part of the roof are visible, and the wheel arches show up as gaps in the side. The right side and the rear are missing.
- **Why:** The car is seen almost from the side. About 12% of the lidar beams aimed at it hit other vehicles first.

### Example 3

[![Example 3](img/midterm_vehicles/example03.png)](img/midterm_vehicles/frame000_vehicle14_2.png)

- **Vehicle:** frame 0, vehicle 14, 26.5 m away, 674 lidar points
- **What is visible:** The front and the right side form a clear L-shape, with some points in the windshield area and on the roof. The left side and the rear are missing.
- **Why:** Only 4% of the beams are blocked, so the missing parts are mainly those that face away from the sensor.

### Example 4

[![Example 4](img/midterm_vehicles/example04.png)](img/midterm_vehicles/frame000_vehicle11.png)

- **Vehicle:** frame 0, vehicle 11, 25.6 m away, 552 lidar points
- **What is visible:** The left side is visible over nearly its full length as a band of horizontal lines. The roof and windows have few points, and the front is only a thin edge.
- **Why:** The car is seen from the side, so the front is at a steep angle to the sensor. A pole-like object stands in front of one end.

### Example 5

[![Example 5](img/midterm_vehicles/example05.png)](img/midterm_vehicles/frame000_vehicle12.png)

- **Vehicle:** frame 0, vehicle 12, 25.6 m away, 540 lidar points
- **What is visible:** The front and the right side are visible, along with parts of the roof. The lower part of the car has fewer points.
- **Why:** Another vehicle blocks about 17% of the beams.

### Example 6

[![Example 6](img/midterm_vehicles/example06.png)](img/midterm_vehicles/frame000_vehicle23.png)

- **Vehicle:** frame 0, vehicle 23, 38.0 m away, 319 lidar points
- **What is visible:** The left side is visible from the rear to about the middle of the car. The front end is missing completely.
- **Why:** Example 2 stands in front of it and hides the front. About 22% of the beams are blocked.

### Example 7

[![Example 7](img/midterm_vehicles/example07.png)](img/midterm_vehicles/frame000_vehicle16_2.png)

- **Vehicle:** frame 0, vehicle 16, 28.1 m away, 269 lidar points
- **What is visible:** The front shows up as a stack of curved lines, with a few more lines on the windshield and roof. The sides are barely visible.
- **Why:** The car is seen almost exactly from the front. Nothing blocks it, but only 12 lidar rows reach it.

### Example 8

[![Example 8](img/midterm_vehicles/example08.png)](img/midterm_vehicles/frame000_vehicle18.png)

- **Vehicle:** frame 0, vehicle 18, 34.1 m away, 157 lidar points
- **What is visible:** Part of the front and a few points along the left side are visible. The right part of the front is missing.
- **Why:** The car ahead in the same lane blocks about 24% of the beams, and the distance leaves only 11 lidar rows.

### Example 9

[![Example 9](img/midterm_vehicles/example09.png)](img/midterm_vehicles/frame000_vehicle21.png)

- **Vehicle:** frame 0, vehicle 21, 35.7 m away, 118 lidar points
- **What is visible:** The front and the front half of the left side are visible as a few curved lines. The rear half has almost no points.
- **Why:** About a third of the beams hit something else first, and the points are already sparse at this distance.

### Example 10

[![Example 10](img/midterm_vehicles/example10.png)](img/midterm_vehicles/frame000_vehicle36.png)

- **Vehicle:** frame 0, vehicle 36, 51.3 m away, 92 lidar points
- **What is visible:** A sparse L-shape of the front and the left side remains. No details can be made out.
- **Why:** This is the most distant example. About 20% of the beams aimed at it are blocked, and about half return no signal at all.

### Overview

| Example | Frame | Distance [m] | Lidar points | Visibility |
|---|---|---|---|---|
| 1 | 120 | 13.4 | 2456 | good |
| 2 | 0 | 17.5 | 1695 | good |
| 3 | 0 | 26.5 | 674 | good |
| 4 | 0 | 25.6 | 552 | partial |
| 5 | 0 | 25.6 | 540 | partial |
| 6 | 0 | 38.0 | 319 | partial |
| 7 | 0 | 28.1 | 269 | partial |
| 8 | 0 | 34.1 | 157 | poor |
| 9 | 0 | 35.7 | 118 | poor |
| 10 | 0 | 51.3 | 92 | poor |

Visibility falls with distance, from 2456 points at 13 m to 92 points at 51 m, but distance is not the only cause. Examples 3 and 7 are 26.5 m and 28.1 m away, yet Example 3 has 674 points and Example 7 only 269. The difference is partly the viewing angle: Example 3 shows its front and one side, while Example 7 shows little more than its front. Hidden parts matter as well, as Example 6 shows, where the whole front end is missing. In every example, the lidar sees only the surfaces that face the sensor, so no vehicle is ever complete.

## 3. Features that stay visible on most vehicles

| Feature | Seen in examples | In the point-cloud | In the intensity channel |
|---|---|---|---|
| Front or rear end with the bumper | All except 6 | Closely stacked, slightly curved horizontal lines | Often brighter than the rest of the car |
| Side facing the sensor | All, but only a few points in 7 and 8 | A flat band that forms an L-shape with the front or rear | Mostly dark, but very bright in Example 6 |
| Headlights or tail lights | 1, 2, 7, 8, 9, 10 | Not visible as a separate shape | Small, very bright spots near the corners |
| Windows | Weak in most examples | Fewer points than on the body, or gaps | Dark or without a signal |

**Most stable feature:** the front or rear end with the bumper. It appears in nine of the ten examples, including the most distant one, and is missing only where another vehicle hides it. It is upright and faces the sensor in traffic that drives in the same or the opposite direction, so it returns a signal even when little else does.

**Features that often disappear:** roofs and windows lose their points first. In Examples 3, 4 and 7, only 15% to 22% of the points lie in the upper 40% of the label box. Wheels can be recognized only on the closer vehicles, most clearly in Example 2.

## 4. Support from the lidar intensity channel

The function `show_range_image` (ID_S1_EX1) stacks the range channel (top) and the intensity channel (bottom), cropped to +/- 90 degrees around the driving direction. Intensity is scaled between its 1st and 99th percentile, because a few extreme values would otherwise turn the rest of the image black. A square root then brightens the darker surfaces. The numbers above the images are the vehicle numbers from the 3D viewer.

![Frame 0, range and intensity](img/midterm_vehicles/frame000_range_intensity.png)

![Frame 120, range and intensity](img/midterm_vehicles/frame120_range_intensity.png)

Examples 3, 5, 7, 9 and 10 are behind the sensor, so they lie outside these images. For them, the intensity was read directly from the points inside the label box. The other five are enlarged here:

![Enlarged range and intensity images](img/midterm_vehicles/intensity_examples.png)

The intensity channel supports the features from section 3:

- **Lights:** Example 1 is the clearest case. Both tail lights stand out as white spots about 1 m above the ground, with raw values above 5000, while the median of the whole car is 0.014. In Examples 2, 7, 8, 9 and 10, the strongest return also lies near a front corner, at a height where a headlight would be.
- **Single bright spot:** The strongest return in Example 4 comes from the side near the front, about 0.5 m above the ground. It may be a side reflector, but the data does not show this for certain.
- **License plate:** In Example 1, a bright rectangle appears between the tail lights at a height of about 0.9 m. This is most likely the license plate. Examples 5 and 8 have bright points low on the front, but the resolution is too coarse to identify a plate.
- **Front and rear end:** In Examples 1, 3, 5, 7, 8 and 9, the median intensity of the visible end is about two to five times that of the whole vehicle. In Examples 2 and 10 it is about the same, and in Example 4 it is slightly lower.
- **Windows:** The rear window in Example 1 and the side windows in Example 2 are clearly darker than the parts around them. In Examples 2, 4 and 8, some window areas return no signal and are black in both channels.
- **Paint:** Body panels vary a lot. Example 6 has a bright side with a median of 0.35, while Examples 1 and 2 are at 0.014. Brightness of the body is therefore not a stable feature.

Overall, the bumper area is the most reliable feature in the shape of the point-cloud, and the lights are the most noticeable one in the intensity channel. Both were found on most of the inspected vehicles, but ten examples from one sequence are too few to generalize.

## 5. Detection performance (optional)

Result of the darknet model on Sequence 1, frames 50 to 150, with a minimum overlap (IOU) of 0.5 and a confidence threshold of 0.5:

| Measure | Value |
|---|---|
| Precision | 0.929 |
| Recall | 0.944 |
| Vehicles found (true positives) | 289 of 306 |
| Vehicles missed (false negatives) | 17 |
| False alarms (false positives) | 22 |
| Average height error | 0.84 m |

![Detection performance](img/detection_performance_darknet.png)

The course page gives 0.996 precision and 0.814 recall for the same frames. This run found more of the vehicles but raised more false alarms. The course's saved darknet results for these frames score 0.954 precision and 0.948 recall with my evaluation code, close to my own run. The small remaining gap comes mainly from how I scale the intensity channel. I could not reproduce the published figures from the course's files.
