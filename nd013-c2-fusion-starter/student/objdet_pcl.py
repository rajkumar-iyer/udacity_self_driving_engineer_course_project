# ---------------------------------------------------------------------
# Project "Track 3D-Objects Over Time"
# Copyright (C) 2020, Dr. Antje Muntzinger / Dr. Andreas Haja.
#
# Purpose of this file : Process the point-cloud and prepare it for object detection
#
# You should have received a copy of the Udacity license together with this program.
#
# https://www.udacity.com/course/self-driving-car-engineer-nanodegree--nd013
# ----------------------------------------------------------------------
#

# general package imports
import cv2
import numpy as np
import open3d as o3d
import torch

# add project directory to python path to enable relative imports
import os
import sys
PACKAGE_PARENT = '..'
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))

# waymo open dataset reader
from tools.waymo_reader.simple_waymo_open_dataset_reader import utils as waymo_utils
from tools.waymo_reader.simple_waymo_open_dataset_reader import dataset_pb2, label_pb2

# object detection tools and helper functions
import misc.objdet_tools as tools

# set to True to open the inspection windows inside bev_from_pcl (each one waits for a key press)
SHOW_BEV_DEBUG = False

# open3d window and point-cloud, kept between calls so that all frames share one window
pcl_viewer = {'vis': None, 'pcd': None, 'next_frame': False}


# key callback for the open3d window: continue with the next frame
def on_right_arrow(vis):
    pcl_viewer['next_frame'] = True
    return False


# visualize lidar point-cloud
def show_pcl(pcl):

    ####### ID_S1_EX2 START #######     
    #######
    print("student task ID_S1_EX2")

    # step 1 : initialize open3d with key callback and create window
    first_frame = pcl_viewer['vis'] is None
    if first_frame:
        pcl_viewer['vis'] = o3d.visualization.VisualizerWithKeyCallback()
        pcl_viewer['vis'].create_window(window_name='lidar point-cloud')
        pcl_viewer['vis'].register_key_callback(262, on_right_arrow)

        # step 2 : create instance of open3d point-cloud class
        pcl_viewer['pcd'] = o3d.geometry.PointCloud()

    vis, pcd = pcl_viewer['vis'], pcl_viewer['pcd']

    # step 3 : set points in pcd instance by converting the point-cloud into 3d vectors (using open3d function Vector3dVector)
    pcd.points = o3d.utility.Vector3dVector(pcl[:, :3]) # x, y, z only, without intensity

    # step 4 : for the first frame, add the pcd instance to visualization using add_geometry; for all other frames, use update_geometry instead
    if first_frame:
        vis.add_geometry(pcd)
    else:
        vis.update_geometry(pcd)
    
    # step 5 : visualize point cloud and keep window open until right-arrow is pressed (key-code 262)
    pcl_viewer['next_frame'] = False
    while not pcl_viewer['next_frame']:
        window_open = vis.poll_events()
        if not window_open:
            # window was closed by hand, so the next frame needs a new one
            vis.destroy_window()
            pcl_viewer['vis'] = None
            break
        vis.update_renderer()

    #######
    ####### ID_S1_EX2 END #######     
       

# visualize range image
def show_range_image(frame, lidar_name):

    ####### ID_S1_EX1 START #######     
    #######
    print("student task ID_S1_EX1")

    # step 1 : extract lidar data and range image for the roof-mounted lidar
    lidar = waymo_utils.get(frame.lasers, lidar_name)
    range_image, _, _ = waymo_utils.parse_range_image_and_camera_projection(lidar)
    
    # step 2 : extract the range and the intensity channel from the range image
    img_range = range_image[:, :, 0].copy()
    img_intensity = range_image[:, :, 1].copy()
    
    # step 3 : set values <0 to zero
    img_range[img_range < 0] = 0.0
    img_intensity[img_intensity < 0] = 0.0
    
    # step 4 : map the range channel onto an 8-bit scale and make sure that the full range of values is appropriately considered
    range_min, range_max = np.amin(img_range), np.amax(img_range)
    img_range = (img_range - range_min) / max(range_max - range_min, 1e-6) * 255
    
    # step 5 : map the intensity channel onto an 8-bit scale and normalize with the difference between the 1- and 99-percentile to mitigate the influence of outliers
    p1, p99 = np.percentile(img_intensity, (1, 99))
    img_intensity = np.clip((img_intensity - p1) / max(p99 - p1, 1e-6), 0, 1) # clip, since larger values would wrap around in uint8
    img_intensity = np.sqrt(img_intensity) * 255 # brighten dark values, since most vehicle surfaces reflect only weakly

    # crop to +/- 90 deg. around the forward-facing x-axis: columns span 360 deg. and the center column looks forward
    width = img_range.shape[1]
    col_start, col_end = width // 4, width - width // 4
    img_range = img_range[:, col_start:col_end]
    img_intensity = img_intensity[:, col_start:col_end]
    
    # step 6 : stack the range and intensity image vertically using np.vstack and convert the result to an unsigned 8-bit integer
    img_range_intensity = np.vstack((img_range, img_intensity)).astype(np.uint8)

    #######
    ####### ID_S1_EX1 END #######     
    
    return img_range_intensity


# create birds-eye view of lidar data
def bev_from_pcl(lidar_pcl, configs):

    # remove lidar points outside detection area and with too low reflectivity
    mask = np.where((lidar_pcl[:, 0] >= configs.lim_x[0]) & (lidar_pcl[:, 0] <= configs.lim_x[1]) &
                    (lidar_pcl[:, 1] >= configs.lim_y[0]) & (lidar_pcl[:, 1] <= configs.lim_y[1]) &
                    (lidar_pcl[:, 2] >= configs.lim_z[0]) & (lidar_pcl[:, 2] <= configs.lim_z[1]))
    lidar_pcl = lidar_pcl[mask]
    
    # shift level of ground plane to avoid flipping from 0 to 255 for neighboring pixels
    lidar_pcl[:, 2] = lidar_pcl[:, 2] - configs.lim_z[0]  

    # convert sensor coordinates to bev-map coordinates (center is bottom-middle)
    ####### ID_S2_EX1 START #######     
    #######
    print("student task ID_S2_EX1")

    ## step 1 :  compute bev-map discretization by dividing x-range by the bev-image height (see configs)
    discret_x = (configs.lim_x[1] - configs.lim_x[0]) / configs.bev_height # meters per pixel
    discret_y = (configs.lim_y[1] - configs.lim_y[0]) / configs.bev_width

    ## step 2 : create a copy of the lidar pcl and transform all metrix x-coordinates into bev-image coordinates    
    lidar_pcl_cpy = np.copy(lidar_pcl)
    lidar_pcl_cpy[:, 0] = np.floor((lidar_pcl_cpy[:, 0] - configs.lim_x[0]) / discret_x)

    # step 3 : perform the same operation as in step 2 for the y-coordinates but make sure that no negative bev-coordinates occur
    lidar_pcl_cpy[:, 1] = np.floor((lidar_pcl_cpy[:, 1] - configs.lim_y[0]) / discret_y) # subtracting the lower limit shifts [-25, 25] to [0, 50]

    # step 4 : visualize point-cloud using the function show_pcl from a previous task
    if SHOW_BEV_DEBUG:
        show_pcl(lidar_pcl_cpy)
    
    #######
    ####### ID_S2_EX1 END #######     
    
    
    # Compute intensity layer of the BEV map
    ####### ID_S2_EX2 START #######     
    #######
    print("student task ID_S2_EX2")

    ## step 1 : create a numpy array filled with zeros which has the same dimensions as the BEV map
    intensity_map = np.zeros((configs.bev_height + 1, configs.bev_width + 1)) # +1 for points exactly on the upper limit

    # step 2 : re-arrange elements in lidar_pcl_cpy by sorting first by x, then y, then -z (use numpy.lexsort)
    idx_sorted = np.lexsort((-lidar_pcl_cpy[:, 2], lidar_pcl_cpy[:, 1], lidar_pcl_cpy[:, 0])) # last key is the primary one
    lidar_pcl_cpy = lidar_pcl_cpy[idx_sorted]

    ## step 3 : extract all points with identical x and y such that only the top-most z-coordinate is kept (use numpy.unique)
    ##          also, store the number of points per x,y-cell in a variable named "counts" for use in the next task
    _, idx_top, counts = np.unique(lidar_pcl_cpy[:, 0:2], axis=0, return_index=True, return_counts=True)
    lidar_pcl_top = lidar_pcl_cpy[idx_top] # index of first occurrence = highest point, due to the sorting above

    ## step 4 : assign the intensity value of each unique entry in lidar_top_pcl to the intensity map 
    ##          make sure that the intensity is scaled in such a way that objects of interest (e.g. vehicles) are clearly visible    
    ##          also, make sure that the influence of outliers is mitigated by normalizing intensity on the difference between the max. and min. value within the point cloud
    rows, cols = np.int_(lidar_pcl_top[:, 0]), np.int_(lidar_pcl_top[:, 1])
    p1, p99 = np.percentile(lidar_pcl_top[:, 3], (1, 99)) # percentiles instead of min. and max., which are outliers themselves
    intensity_map[rows, cols] = np.clip((lidar_pcl_top[:, 3] - p1) / max(p99 - p1, 1e-6), 0, 1)

    ## step 5 : temporarily visualize the intensity map using OpenCV to make sure that vehicles separate well from the background
    if SHOW_BEV_DEBUG:
        cv2.imshow('intensity map', cv2.rotate((intensity_map * 255).astype(np.uint8), cv2.ROTATE_180))
        cv2.waitKey(0)

    #######
    ####### ID_S2_EX2 END ####### 


    # Compute height layer of the BEV map
    ####### ID_S2_EX3 START #######     
    #######
    print("student task ID_S2_EX3")

    ## step 1 : create a numpy array filled with zeros which has the same dimensions as the BEV map
    height_map = np.zeros((configs.bev_height + 1, configs.bev_width + 1))

    ## step 2 : assign the height value of each unique entry in lidar_top_pcl to the height map 
    ##          make sure that each entry is normalized on the difference between the upper and lower height defined in the config file
    ##          use the lidar_pcl_top data structure from the previous task to access the pixels of the height_map
    height_map[rows, cols] = lidar_pcl_top[:, 2] / float(configs.lim_z[1] - configs.lim_z[0]) # z was already shifted to start at 0

    ## step 3 : temporarily visualize the intensity map using OpenCV to make sure that vehicles separate well from the background
    if SHOW_BEV_DEBUG:
        cv2.imshow('height map', cv2.rotate((height_map * 255).astype(np.uint8), cv2.ROTATE_180))
        cv2.waitKey(0)

    #######
    ####### ID_S2_EX3 END #######       

    # Compute density layer of the BEV map
    density_map = np.zeros((configs.bev_height + 1, configs.bev_width + 1))
    _, _, counts = np.unique(lidar_pcl_cpy[:, 0:2], axis=0, return_index=True, return_counts=True)
    normalizedCounts = np.minimum(1.0, np.log(counts + 1) / np.log(64)) 
    density_map[np.int_(lidar_pcl_top[:, 0]), np.int_(lidar_pcl_top[:, 1])] = normalizedCounts
        
    # assemble 3-channel bev-map from individual maps
    bev_map = np.zeros((3, configs.bev_height, configs.bev_width))
    bev_map[2, :, :] = density_map[:configs.bev_height, :configs.bev_width]  # r_map
    bev_map[1, :, :] = height_map[:configs.bev_height, :configs.bev_width]  # g_map
    bev_map[0, :, :] = intensity_map[:configs.bev_height, :configs.bev_width]  # b_map

    # expand dimension of bev_map before converting into a tensor
    s1, s2, s3 = bev_map.shape
    bev_maps = np.zeros((1, s1, s2, s3))
    bev_maps[0] = bev_map

    bev_maps = torch.from_numpy(bev_maps)  # create tensor from birds-eye view
    input_bev_maps = bev_maps.to(configs.device, non_blocking=True).float()
    return input_bev_maps


