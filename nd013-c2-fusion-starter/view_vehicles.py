# ---------------------------------------------------------------------
# Purpose of this file : Inspect vehicles in the lidar point-cloud of Sequence 3 for the
#                        midterm write-up (ID_S1_EX2), without loading a detection model
#
# Usage (from the project folder) :
#   python view_vehicles.py 0 40 140        3d viewer for frames 0, 40 and 140
#   python view_vehicles.py 0 --range       range image (range on top, intensity below) of frame 0
#
# Keys in the 3d viewer :
#   N / P         zoom to the next / previous labelled vehicle (sorted by distance)
#   B             show / hide the label boxes
#   S             save the current view to img/midterm_vehicles
#   right arrow   next frame
#   mouse         drag to rotate, wheel to zoom, ctrl + drag to move
# ---------------------------------------------------------------------

import argparse
import os

import cv2
import numpy as np
import open3d as o3d

import misc.objdet_tools as tools
import student.objdet_pcl as pcl
from tools.waymo_reader.simple_waymo_open_dataset_reader import WaymoDataFileReader, dataset_pb2, label_pb2

PROJECT_DIR = os.path.dirname(os.path.realpath(__file__))
DATA_FILENAME = 'training_segment-10963653239323173269_1924_000_1944_000_with_camera_labels.tfrecord' # Sequence 3
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'img', 'midterm_vehicles')

MIN_POINTS = 10 # skip labelled vehicles with fewer lidar points than this
COLOR_BOX = (0.0, 0.6, 0.0)
COLOR_SELECTED = (0.9, 0.0, 0.0)


# list all labelled vehicles in a frame, sorted by distance, with the number of lidar points inside each label box
def find_vehicles(frame, lidar_pcl):
    vehicles = []
    for label in frame.laser_labels:
        if label.type != label_pb2.Label.Type.TYPE_VEHICLE:
            continue
        box = label.box

        # move points into the coordinate system of the box
        points = lidar_pcl[:, :3] - [box.center_x, box.center_y, box.center_z]
        cos_h, sin_h = np.cos(box.heading), np.sin(box.heading)
        along = points[:, 0] * cos_h + points[:, 1] * sin_h
        across = -points[:, 0] * sin_h + points[:, 1] * cos_h
        inside = (np.abs(along) <= box.length / 2) & (np.abs(across) <= box.width / 2) & (np.abs(points[:, 2]) <= box.height / 2)

        num_points = int(np.sum(inside))
        if num_points >= MIN_POINTS:
            vehicles.append({'box': box, 'points': num_points, 'distance': float(np.hypot(box.center_x, box.center_y))})
    return sorted(vehicles, key=lambda vehicle: vehicle['distance'])


def describe(vehicle):
    x, y = vehicle['box'].center_x, vehicle['box'].center_y
    direction = '%3.0f m %s, %3.0f m %s' % (abs(x), 'ahead ' if x >= 0 else 'behind', abs(y), 'left' if y >= 0 else 'right')
    return '%5.1f m away (%s), %5d points' % (vehicle['distance'], direction, vehicle['points'])


def print_vehicles(frame_id, vehicles):
    print('\nframe %d: %d labelled vehicles with at least %d lidar points' % (frame_id, len(vehicles), MIN_POINTS))
    for number, vehicle in enumerate(vehicles, start=1):
        print('  vehicle %2d: %s' % (number, describe(vehicle)))


# 3d viewer around the function show_pcl from ID_S1_EX2
class VehicleViewer:

    def __init__(self):
        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.pcd = o3d.geometry.PointCloud()
        self.boxes = []
        self.show_boxes = True
        self.vehicles = []
        self.selected = None
        self.frame_id = None

    def open(self, frame_id, lidar_pcl, vehicles):
        first_frame = self.frame_id is None
        self.pcd.points = o3d.utility.Vector3dVector(lidar_pcl[:, :3])
        if first_frame:
            self.vis.create_window(window_name='lidar point-cloud', width=1280, height=800)
            self.vis.register_key_callback(262, pcl.on_right_arrow)
            self.vis.register_key_callback(ord('N'), lambda vis: self.select(1))
            self.vis.register_key_callback(ord('P'), lambda vis: self.select(-1))
            self.vis.register_key_callback(ord('B'), self.toggle_boxes)
            self.vis.register_key_callback(ord('S'), self.save_view)
            self.vis.get_render_option().point_size = 2.0
            self.vis.add_geometry(self.pcd)

        self.clear_boxes()
        self.frame_id, self.vehicles, self.selected = frame_id, vehicles, None
        self.boxes = [self.create_box(vehicle['box']) for vehicle in vehicles]
        if self.show_boxes:
            for box in self.boxes:
                self.vis.add_geometry(box, reset_bounding_box=False)
        self.look_at([10.0, 0.0, 0.0], front=[-1.0, 0.0, 0.7], zoom=0.2) # overview, seen from behind the sensor

        # hand the prepared window over to show_pcl, which keeps it open until right-arrow is pressed
        pcl.pcl_viewer['vis'], pcl.pcl_viewer['pcd'] = self.vis, self.pcd
        pcl.show_pcl(lidar_pcl)
        return pcl.pcl_viewer['vis'] is not None # False if the window was closed by hand

    def create_box(self, box):
        rotation = o3d.geometry.get_rotation_matrix_from_xyz((0.0, 0.0, box.heading))
        center = [box.center_x, box.center_y, box.center_z]
        oriented_box = o3d.geometry.OrientedBoundingBox(center, rotation, [box.length, box.width, box.height])
        lines = o3d.geometry.LineSet.create_from_oriented_bounding_box(oriented_box)
        lines.paint_uniform_color(COLOR_BOX)
        return lines

    def clear_boxes(self):
        if self.show_boxes:
            for box in self.boxes:
                self.vis.remove_geometry(box, reset_bounding_box=False)
        self.boxes = []

    def look_at(self, center, front, zoom):
        view = self.vis.get_view_control()
        view.set_lookat(center)
        view.set_front(front)
        view.set_up([0.0, 0.0, 1.0])
        view.set_zoom(zoom)

    # zoom to another vehicle, seen from the side that faces the sensor
    def select(self, step):
        if not self.vehicles:
            return False
        if self.selected is None:
            index = 0 if step > 0 else len(self.vehicles) - 1
        else:
            self.boxes[self.selected].paint_uniform_color(COLOR_BOX)
            index = (self.selected + step) % len(self.vehicles)
        self.selected = index
        self.boxes[index].paint_uniform_color(COLOR_SELECTED)
        if self.show_boxes:
            for box in self.boxes:
                self.vis.update_geometry(box)

        vehicle = self.vehicles[index]
        box = vehicle['box']
        to_sensor = -np.array([box.center_x, box.center_y]) / vehicle['distance']
        self.look_at([box.center_x, box.center_y, box.center_z], front=[to_sensor[0], to_sensor[1], 0.5], zoom=0.03)
        print('frame %d, vehicle %d: %s' % (self.frame_id, index + 1, describe(vehicle)))
        return True

    def toggle_boxes(self, vis):
        self.show_boxes = not self.show_boxes
        for box in self.boxes:
            if self.show_boxes:
                vis.add_geometry(box, reset_bounding_box=False)
            else:
                vis.remove_geometry(box, reset_bounding_box=False)
        return True

    def save_view(self, vis):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        name = 'frame%03d' % self.frame_id
        if self.selected is not None:
            name += '_vehicle%02d' % (self.selected + 1)
        path, count = os.path.join(OUTPUT_DIR, name + '.png'), 1
        while os.path.exists(path): # never overwrite an earlier picture
            count += 1
            path = os.path.join(OUTPUT_DIR, '%s_%d.png' % (name, count))
        vis.capture_screen_image(path, do_render=True)
        print('saved ' + os.path.relpath(path, PROJECT_DIR))
        return False


# show the range image from ID_S1_EX1, with the vehicle numbers of the 3d viewer above it
def show_range(frame_id, frame, vehicles):
    img = pcl.show_range_image(frame, dataset_pb2.LaserName.TOP)
    scale = 2
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    header = np.zeros((76, img.shape[1]), dtype=np.uint8)
    placed = {row: [] for row in range(4)}
    for number, vehicle in enumerate(vehicles, start=1):
        # the image spans 180 deg., from the left (+90 deg.) to the right (-90 deg.) of the vehicle
        angle = np.degrees(np.arctan2(vehicle['box'].center_y, vehicle['box'].center_x))
        if abs(angle) >= 90:
            continue
        col = int((90 - angle) / 180 * img.shape[1])
        # use the first row with enough room; the closest vehicles come first, so only distant ones are left out
        for row, columns in placed.items():
            if all(abs(col - other) > 26 for other in columns):
                columns.append(col)
                cv2.putText(header, str(number), (col - 8, 70 - 18 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA)
                break
    img = np.vstack((header, img))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, 'frame%03d_range_intensity.png' % frame_id)
    cv2.imwrite(path, img)
    print('saved ' + os.path.relpath(path, PROJECT_DIR))
    print('press any key in the image window to continue')
    cv2.namedWindow('range_image', cv2.WINDOW_NORMAL)
    cv2.imshow('range_image', img)
    cv2.waitKey(0)


def main():
    parser = argparse.ArgumentParser(description='Inspect vehicles in the lidar point-cloud of Sequence 3')
    parser.add_argument('frames', type=int, nargs='*', default=[0], help='frame numbers, 0 to 198')
    parser.add_argument('--range', action='store_true', help='show the range image instead of the 3d viewer')
    args = parser.parse_args()

    datafile = WaymoDataFileReader(os.path.join(PROJECT_DIR, 'dataset', DATA_FILENAME))
    offsets = datafile.get_record_table()
    for frame_id in args.frames:
        if not 0 <= frame_id < len(offsets):
            parser.error('frame %d does not exist, the last one is %d' % (frame_id, len(offsets) - 1))

    viewer = None if args.range else VehicleViewer()
    for frame_id in args.frames:
        print('\nloading frame %d ...' % frame_id)
        datafile.seek(offsets[frame_id])
        frame = datafile.read_record()
        lidar_pcl = tools.pcl_from_range_image(frame, dataset_pb2.LaserName.TOP)
        vehicles = find_vehicles(frame, lidar_pcl)
        print_vehicles(frame_id, vehicles)

        if args.range:
            show_range(frame_id, frame, vehicles)
        elif not viewer.open(frame_id, lidar_pcl, vehicles):
            break


if __name__ == '__main__':
    main()
