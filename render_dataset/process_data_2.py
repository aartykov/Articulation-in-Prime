import copy
import os
import pdb
import json
import numpy as np
import argparse
import open3d as o3d
from PIL import Image
import h5py
from glob import glob
from pytorch3d.ops import sample_farthest_points
import torch

def pc_camera_to_world(pc, extrinsic):
    R = extrinsic[:3, :3]
    T = extrinsic[:3, 3]
    pc = (R @ pc.T).T + T
    return pc


def view_point_clouds(point_cloud, rgbs=None,  joint_bases=None, joint_axises=None):
    axis_pcd = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(point_cloud)
    if rgbs is not None:
        cloud.colors = o3d.utility.Vector3dVector(rgbs)
    if joint_bases is not None and joint_axises is not None:
        lines_pcds = []
        for joint_base, joint_axis in zip(joint_bases, joint_axises):
            polygon_points = np.array([joint_base.tolist(), (joint_base + joint_axis*0.1).tolist()])
            lines = [[0, 1]]
            lines_pcd = o3d.geometry.LineSet()
            lines_pcd.lines = o3d.utility.Vector2iVector(lines)
            lines_pcd.colors = o3d.utility.Vector3dVector([np.array([1, 0, 0])])
            lines_pcd.points = o3d.utility.Vector3dVector(polygon_points)
            lines_pcds.append(lines_pcd)
        o3d.visualization.draw_geometries([cloud, *lines_pcds,axis_pcd])
    else:
        o3d.visualization.draw_geometries([cloud, axis_pcd])

def view_sem_labels(point_cloud, sem_masks):
    clouds = []
    for mask_id in np.unique(sem_masks):
        part_point_cloud = point_cloud[sem_masks == mask_id]
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(part_point_cloud)
        if mask_id == 0:
            cloud.paint_uniform_color([1, 0, 0])
        elif mask_id == 1:
            cloud.paint_uniform_color([0, 1, 0])
        elif mask_id == 2:
            cloud.paint_uniform_color([0, 0., 0.])
        clouds.append(cloud)
    o3d.visualization.draw_geometries([*clouds])


def view_part_labels(point_cloud, part_masks):
    clouds = []
    colors = np.random.randint(1, 255, size=(300, 3)) / 255.0
    for mask_id in np.unique(part_masks):
        part_point_cloud = point_cloud[part_masks == mask_id]
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(part_point_cloud)
        cloud.paint_uniform_color(colors[mask_id])
        clouds.append(cloud)
    o3d.visualization.draw_geometries([*clouds])


def get_point_cloud(files, object_mask_ids):
    rgb_image = files['rgb_image']
    depth_map = files['depth_map']
    mask_map = files["part_mask_map"]
    camera2world_matrix = files['camera2world_matrix']
    width, height = rgb_image.shape[1], rgb_image.shape[0]
    K = np.array(files['camera_intrinsic']).reshape(3, 3)
    y_coords, x_coords = np.indices((height, width))
    z_new = depth_map.astype(float)
    mask_ids = np.unique(mask_map)  # Background ID is 0.
    invalid_masks = []
    for mask_id in mask_ids:
        if mask_id not in object_mask_ids:
            invalid_masks.append(mask_id)
    valid_mask = np.ones_like(mask_map)
    for in_valid_mask in invalid_masks:
        valid_mask = valid_mask & (mask_map != in_valid_mask)
    valid_mask = valid_mask.astype(bool)
    x_coords = x_coords[valid_mask]
    y_coords = y_coords[valid_mask]
    z_new = z_new[valid_mask]
    x_new = (x_coords - K[0, 2]) * z_new / K[0, 0]
    y_new = (y_coords - K[1, 2]) * z_new / K[1, 1]
    point_cloud = np.stack((x_new, y_new, z_new), axis=-1)
    per_point_rgb = rgb_image[y_coords, x_coords] / 255.0
    camera_point_clouds = np.array(point_cloud)
    world_point_clouds = pc_camera_to_world(camera_point_clouds, camera2world_matrix)
    per_point_rgbs = np.array(per_point_rgb)
    return world_point_clouds, per_point_rgbs, mask_map[valid_mask], np.concatenate((y_coords[:, None], x_coords[:, None]), axis=-1)

def get_sem_and_instance_mask(articulations, anno_links, object_part_masks):
    merge_parts = {}
    sem_labels = {}
    joint_infos = {}
    for link_name, link_data in articulations.items():
        if link_data["name"] not in anno_links:
            if link_data["parent_link"] == "base":
                merge_parts[link_data["mask_id"]] = []
                sem_labels[link_data["mask_id"]] = 2
            else:
                parent_link_data = articulations[link_data["parent_link"]]
                if parent_link_data["name"] not in merge_parts:
                    merge_parts[parent_link_data["mask_id"]] = [link_data["mask_id"]]
                    sem_labels[parent_link_data["mask_id"]] = anno_links[parent_link_data["name"]]["joint_type"]
                    joint_infos[parent_link_data["mask_id"]] = {"joint_base": anno_links[parent_link_data["name"]]["joint_base"],
                                                                "joint_axis": anno_links[parent_link_data["name"]]["joint_axis"]}
                else:
                    merge_parts[parent_link_data["mask_id"]].append(link_data["mask_id"])
        else:
            merge_parts[link_data["mask_id"]] = []
            sem_labels[link_data["mask_id"]] = anno_links[link_name]["joint_type"]
            joint_infos[link_data["mask_id"]] = {"joint_base": anno_links[link_name]["joint_base"],
                                                 "joint_axis": anno_links[link_name]["joint_axis"]}

    part_ids = np.unique(object_part_masks)
    new_part_masks = copy.deepcopy(object_part_masks)
    sem_masks = np.zeros_like(object_part_masks)
    for part_id in part_ids:
        if part_id not in merge_parts:
            for parent_part_id, merged_part_ids in merge_parts.items():
                if part_id in merged_part_ids:
                    new_part_masks[object_part_masks == part_id] = parent_part_id
                    sem_masks[object_part_masks == part_id] = sem_labels[parent_part_id]
        else:
            new_part_masks[object_part_masks == part_id] = part_id
            sem_masks[object_part_masks == part_id] = sem_labels[part_id]
    print("Number of parts: ", np.unique(new_part_masks).shape[0])
    print("Number of joints: ", len(joint_infos) + 1)
    #assert np.unique(new_part_masks).shape[0] == len(joint_infos) + 1 # NOTE: This assertion may fail if some parts are fully occluded
    sort_instance_masks = np.zeros_like(new_part_masks)
    joint_bases = []
    joint_axises = []
    instance_id = 0
    for part_id in np.unique(new_part_masks):
        sort_instance_masks[new_part_masks == part_id] = instance_id
        if part_id in joint_infos:
            joint_bases.append(np.array(joint_infos[part_id]["joint_base"]))
            joint_axises.append(np.array(joint_infos[part_id]["joint_axis"]))
        instance_id += 1
    joint_bases = np.array(joint_bases)
    joint_axises = np.array(joint_axises)
    return sort_instance_masks, sem_masks, joint_bases, joint_axises # NOTE: sort_instance_masks intead of new_part_masks!!!


def calculate_scene_flow(frame_idx_curr, part_transforms_world, world_point_clouds, object_part_masks, fixed_link_mask_id):
    scene_flow = np.zeros_like(world_point_clouds) # (N, 3)
    for part_id in part_transforms_world.files: #np.unique(object_part_masks):
        if int(part_id) == fixed_link_mask_id:
            continue
        part_points_t0 = world_point_clouds[object_part_masks == int(part_id)]
        part_transforms_t0 = np.array(part_transforms_world[part_id][frame_idx_curr]).reshape(4, 4) # list of transformation matrices for each timestep
        part_transforms_t1 = np.array(part_transforms_world[part_id][frame_idx_curr + 1]).reshape(4, 4)
        part_transforms_t0_inv = np.linalg.inv(part_transforms_t0)
        part_points_homogeneous = np.concatenate((part_points_t0, np.ones((part_points_t0.shape[0], 1))), axis=-1) # (N_part, 4)
        T_rel = part_transforms_t1 @ part_transforms_t0_inv
        part_points_t1 = (T_rel @ part_points_homogeneous.T).T[:, :3] # (N_part, 3)
        scene_flow_part = part_points_t1 - part_points_t0 # (N_part, 3)
        
        scene_flow[object_part_masks == int(part_id)] = scene_flow_part

        # if part_id == 4 and frame_idx_curr == 4:
        #     import ipdb; ipdb.set_trace()
        
    return scene_flow


from scipy.spatial.transform import Rotation as R
def calculate_scene_flow_2(frame_idx, joint_data_gt, articulations, points, object_part_masks):
    scene_flow = np.zeros_like(points) # (N, 3)
    for link_name, link_data in articulations.items():
            if link_data['joint_type'] != 'fixed':
                joint_name = link_data['joint_name']
                joint_data = joint_data_gt[joint_name]
                part_id = link_data['mask_id']
                if joint_data['joint_type'] == 'revolute':
                    pivot = np.array(joint_data['pivot_world'])
                    axis = np.array(joint_data['axis_world'])
                    axis = axis / (np.linalg.norm(axis) + 1e-6)
                    rel_angle = joint_data['joint_states'][frame_idx] - joint_data['joint_states'][frame_idx-1]
                    axis_angle = axis * rel_angle
                    rot = R.from_rotvec(axis_angle)
                    rot_mat = rot.as_matrix()
                    scene_flow_all = (rot_mat @ (points - pivot).T).T + pivot[None, :] - points
                    scene_flow[object_part_masks == int(part_id)] = scene_flow_all[object_part_masks == int(part_id)]
                    # if frame_idx == 25:
                    #     import ipdb; ipdb.set_trace()
                else:
                    translation = axis * rel_angle
                    scene_flow_all = points + translation - points
                    scene_flow[object_part_masks == int(part_id)] = scene_flow_all[object_part_masks == int(part_id)]


    return scene_flow


def calculate_scene_flow_3(artic_cnt, frame_idx, part_art_order, joint_data_gt, articulations, points, object_part_masks):
    ARTIC_CNT = artic_cnt #50
    #tracks_length = 5
    N = points.shape[0]

    # 1. Pre-process: Create a mapping of joint_name to its articulation order
    # part_art_order looks like {'0': 'joint_A', '1': 'joint_B', ...}
    joint_to_order = {v: int(k) for k, v in part_art_order.items()}

    def get_joint_state(global_f_idx, joint_name):
        """Maps global frame index to the local 0-49 state for a specific joint"""
        order = joint_to_order[joint_name]  
        joint_states = joint_data_gt[joint_name].item()['joint_states']
        
        # If the global frame is before this part's turn: it's at the start (0)
        if global_f_idx < order * ARTIC_CNT:
            return joint_states[0]
        # If the global frame is after this part's turn: it's at the end (49)
        elif global_f_idx >= (order + 1) * ARTIC_CNT:
            return joint_states[ARTIC_CNT - 1]
        # Otherwise, it is currently articulating
        else:
            local_idx = global_f_idx % ARTIC_CNT
            return joint_states[local_idx]

    def get_warped_points(target_global_idx):
        """Warp the current points to a specific global past/future frame"""
        new_pts = points.copy()
        
        for link_name, link_data in articulations.items():
            joint_name = link_data['joint_name']
            if joint_name not in joint_to_order:
                continue
                
            part_id = int(link_data['mask_id'])
            mask = (object_part_masks == part_id)
            if not np.any(mask):
                continue
                
            joint_data = joint_data_gt[joint_name].item()
            
            # Calculate RELATIVE motion between frame_idx and target_global_idx
            state_now = get_joint_state(frame_idx, joint_name)
            state_target = get_joint_state(target_global_idx, joint_name)
            rel_delta = state_target - state_now
            
            if np.abs(rel_delta) < 1e-8:
                continue
                
            axis = np.array(joint_data['axis_world'])
            axis = axis / (np.linalg.norm(axis) + 1e-6)

            if joint_data['joint_type'] == 'revolute':
                pivot = np.array(joint_data['pivot_world'])
                rot_mat = R.from_rotvec(axis * rel_delta).as_matrix()
                new_pts[mask] = (rot_mat @ (points[mask] - pivot).T).T + pivot
            else:
                # Prismatic
                translation = axis * rel_delta
                new_pts[mask] = points[mask] + translation
                
        return new_pts

    # Initialize scene flow array
    #scene_flow = np.zeros((N, 3))

    flow = get_warped_points(frame_idx + 1) - points
    

    # # Calculate tracks
    # for i in range(tracks_length):
    #     # Forward: +1, +2, +3, +4, +5
    #     if frame_idx + (i + 1) < part_art_order.__len__() * ARTIC_CNT:  # Ensure we don't go beyond the last frame
    #         fwd_tracks[i] = get_warped_points(frame_idx + (i + 1))
    #         np.save(os.path.join(render_path, "point_tracks", f"{frame_idx:04d}_{frame_idx + (i + 1):04d}.npy"), fwd_tracks[i])

    #     # Backward: -1, -2, -3, -4, -5
    #     if frame_idx - (i + 1) >= 0:  # Ensure we don't go before the first frame
    #         bwd_tracks[i] = get_warped_points(frame_idx - (i + 1))
    #         np.save(os.path.join(render_path, "point_tracks", f"{frame_idx:04d}_{frame_idx - (i + 1):04d}.npy"), bwd_tracks[i])

    return flow



def calculate_point_tracks(frame_idx, part_art_order,  joint_data_gt, articulations, points, object_part_masks):
    ARTIC_CNT = 50
    tracks_length = 5

    # Detect the articulating part
    for k, v in part_art_order.items():
        order = int(k)
        if order * ARTIC_CNT <= frame_idx and frame_idx < (order + 1) * ARTIC_CNT:
            curr_artic_joint = v
            curr_order = order
            break

    # Calculate forward tracks starting from the frame_idx


    
    
    for link_name, link_data in articulations.items():
        joint_name = link_data['joint_name']
        if joint_name == curr_artic_joint:
            joint_data = joint_data_gt[joint_name].item()
            part_id = link_data['mask_id']    
            for track_frame_idx in range(frame_idx, frame_idx + tracks_length):
                if joint_data['joint_type'] == 'revolute':
                    pivot = np.array(joint_data['pivot_world'])
                    axis = np.array(joint_data['axis_world'])
                    axis = axis / (np.linalg.norm(axis) + 1e-6)

                    rel_angle = joint_data['joint_states'][track_frame_idx] - joint_data['joint_states'][frame_idx]
                    axis_angle = axis * rel_angle
                    rot = R.from_rotvec(axis_angle)
                    rot_mat = rot.as_matrix()
                    points_next = (rot_mat @ (points - pivot).T).T + pivot[None, :] 
                    points[object_part_masks == int(part_id)] = points_next[object_part_masks == int(part_id)]
                    # if frame_idx == 25:
                    #     import ipdb; ipdb.set_trace()
                else:
                    translation = axis * rel_angle
                    points_next = points + translation
                    points[object_part_masks == int(part_id)] = points_next[object_part_masks == int(part_id)]


    return scene_flow


def calculate_point_tracks(artic_cnt, render_path, frame_idx, part_art_order, joint_data_gt, articulations, points, object_part_masks):
    ARTIC_CNT = artic_cnt #50
    tracks_length = 5
    N = points.shape[0]

    # 1. Pre-process: Create a mapping of joint_name to its articulation order
    # part_art_order looks like {'0': 'joint_A', '1': 'joint_B', ...}
    joint_to_order = {v: int(k) for k, v in part_art_order.items()}

    def get_joint_state(global_f_idx, joint_name):
        """Maps global frame index to the local 0-49 state for a specific joint"""
        order = joint_to_order[joint_name]  
        joint_states = joint_data_gt[joint_name].item()['joint_states']
        
        # If the global frame is before this part's turn: it's at the start (0)
        if global_f_idx < order * ARTIC_CNT:
            return joint_states[0]
        # If the global frame is after this part's turn: it's at the end (49)
        elif global_f_idx >= (order + 1) * ARTIC_CNT:
            return joint_states[14]
        # Otherwise, it is currently articulating
        else:
            local_idx = global_f_idx % ARTIC_CNT
            return joint_states[local_idx]

    def get_warped_points(target_global_idx):
        """Warp the current points to a specific global past/future frame"""
        new_pts = points.copy()
        
        for link_name, link_data in articulations.items():
            joint_name = link_data['joint_name']
            if joint_name not in joint_to_order:
                continue
                
            part_id = int(link_data['mask_id'])
            mask = (object_part_masks == part_id)
            if not np.any(mask):
                continue
                
            joint_data = joint_data_gt[joint_name].item()
            
            # Calculate RELATIVE motion between frame_idx and target_global_idx
            state_now = get_joint_state(frame_idx, joint_name)
            state_target = get_joint_state(target_global_idx, joint_name)
            rel_delta = state_target - state_now
            
            if np.abs(rel_delta) < 1e-8:
                continue
                
            axis = np.array(joint_data['axis_world'])
            axis = axis / (np.linalg.norm(axis) + 1e-6)

            if joint_data['joint_type'] == 'revolute':
                pivot = np.array(joint_data['pivot_world'])
                rot_mat = R.from_rotvec(axis * rel_delta).as_matrix()
                new_pts[mask] = (rot_mat @ (points[mask] - pivot).T).T + pivot
            else:
                # Prismatic
                translation = axis * rel_delta
                new_pts[mask] = points[mask] + translation
                
        return new_pts

    # Initialize track arrays
    fwd_tracks = np.zeros((tracks_length, N, 3))
    bwd_tracks = np.zeros((tracks_length, N, 3))

    # Calculate tracks
    for i in range(tracks_length):
        # Forward: +1, +2, +3, +4, +5
        if frame_idx + (i + 1) < part_art_order.__len__() * ARTIC_CNT:  # Ensure we don't go beyond the last frame
            fwd_tracks[i] = get_warped_points(frame_idx + (i + 1))
            np.save(os.path.join(render_path, "point_tracks", f"{frame_idx:04d}_{frame_idx + (i + 1):04d}.npy"), fwd_tracks[i])

        # Backward: -1, -2, -3, -4, -5
        if frame_idx - (i + 1) >= 0:  # Ensure we don't go before the first frame
            bwd_tracks[i] = get_warped_points(frame_idx - (i + 1))
            np.save(os.path.join(render_path, "point_tracks", f"{frame_idx:04d}_{frame_idx - (i + 1):04d}.npy"), bwd_tracks[i])

    return fwd_tracks, bwd_tracks



def process_data(render_dir_path, cat):
    # Read the train/test split
    obj_ids = ['100757']
    # with open(ins_list_file, 'r') as f:
    #     for line in f:
    #         if line.split(" ")[1].split("\n")[0] == cat:
    #             obj_id = line.split(" ")[0]
    #             obj_ids.append(obj_id)
    
    #os.makedirs(save_path, exist_ok=True)

    for object_id in obj_ids:
        # anno_links = "{}/{}/target_part_info.json".format(urdf_path, object_id)
        # with open(anno_links, 'r') as f:
        #     anno_links = json.load(f)
        
        

        render_path = os.path.join(render_dir_path, f"{cat}_debug")

        # Loop over all states and views
        #for artic_state in range(20):
            #for view_id in range(5):
        #render_file_path = os.path.join(render_path, str(artic_state), str(view_id))
        #print("Processing: ", render_file_path)
        #render_data = np.load(render_file_path + '/render.npz', allow_pickle=True)
        intrinsics = np.load(render_path + '/intrinsic_matrix.npy')
        cam_poses = np.load(render_path + '/cam_poses.npy')
        with open(render_path + '/articulation.json', 'r') as f:
            articulations = json.load(f)
            object_mask_ids = []
            new_ids = np.arange(len(articulations.items()) - 1) + 1 
            new_link_ids = {}
            k = 0
            for link_name, link_data in articulations.items():
                object_mask_ids.append(link_data["mask_id"])
                
                if link_data['joint_type'] == 'fixed' or link_data['active'] == False:
                    fixed_link_mask_id = link_data["mask_id"]
                    new_link_ids[link_data["mask_id"]] = 0
                else:
                    new_link_ids[link_data["mask_id"]] = new_ids[k].item()
                    k += 1

        #part_transforms_world = np.load(render_path + '/part_transforms_world.npz', allow_pickle=True)

        joint_data_gt = np.load(render_path + '/joint_data_gt.npz', allow_pickle=True)

        with open(render_path + '/joint_articulation_order.json', 'r') as f:
            joint_art_order = json.load(f)
        
        # Augment joint states according to the joint articulation order
        joint_data_gt_augmented = {}
        for order, joint_name in joint_art_order.items():
            joint_data = joint_data_gt[joint_name].item()
            states_original = joint_data['joint_states']
            states_augmented = np.zeros((len(joint_art_order.keys()) * len(states_original)))
            states_augmented[int(order) * len(states_original):(int(order) + 1) * len(states_original)] = np.array(states_original)
            joint_data['joint_states'] = list(states_augmented)
            joint_data_gt_augmented[joint_name] = joint_data
            artic_cnt = len(states_original)


        #import ipdb; ipdb.set_trace()

        depth_paths = sorted(glob(os.path.join(render_path, 'depth', '*.h5')))
        rgb_paths = sorted(glob(os.path.join(render_path, 'rgb', '*.png')))
        mask_paths = sorted(glob(os.path.join(render_path, 'mask', '*.png')))
        render_data = {'camera_intrinsic': intrinsics}
        points_world = []
        grid_coords = []
        point_ids = []
        scene_flow_all = []
        part_ids_old = []
        per_point_rgb_all = []
        per_points_all = []
        masks = []
        coords_all = []
        for i in range(len(depth_paths)):
            rgb = np.array(Image.open(rgb_paths[i]))
            depth = np.array(h5py.File(depth_paths[i], 'r')['data'])
            mask = np.array(Image.open(mask_paths[i]))
            camera2world_matrix = cam_poses[i]

            mask[mask == 255] = 0
            coords = np.array(np.nonzero(mask)).T # (N, 2) --> (row, column) format
            
            render_data['rgb_image'] = rgb
            render_data['depth_map'] = depth
            render_data['part_mask_map'] = mask
            render_data['camera2world_matrix'] = camera2world_matrix
            
            world_point_clouds, per_point_rgbs, object_part_masks, _ = get_point_cloud(render_data,
                                                                                    object_mask_ids)
            
            
            
            # if i < len(depth_paths) - 1:
            #     scene_flow = calculate_scene_flow(i, part_transforms_world, world_point_clouds, object_part_masks, fixed_link_mask_id)
            # else:
            #     scene_flow = np.zeros_like(world_point_clouds)

            
            object_part_masks_old = copy.deepcopy(object_part_masks)

            # Reassign the part IDS according to new_link_ids
            for old_id, new_id in new_link_ids.items():
                object_part_masks[object_part_masks == old_id] = new_id
            
            
            # Sample foreground points
            points = torch.from_numpy(world_point_clouds).float().unsqueeze(0).to("cuda") # (1, N, 3)
            sampled_position, sampled_pt_idx = sample_farthest_points(points, K=4096)
            
            
            points_world.append(sampled_position.cpu().squeeze(0).numpy()) # (N_sub, 3)
            grid_coords.append(coords[sampled_pt_idx.cpu().squeeze(0).numpy()])  # (N_sub, 2)

            # per_point_rgb_all.append(per_point_rgbs) # (N_sub, 3)
            # per_points_all.append(world_point_clouds)
            # masks.append(mask > 0)
            # coords_all.append(coords)

            # Sample the part IDs
            part_ids = object_part_masks[sampled_pt_idx.cpu().squeeze(0).numpy()]
            point_ids.append(part_ids)  # (N_sub,)

            part_ids_old.append(object_part_masks_old[sampled_pt_idx.cpu().squeeze(0).numpy()]) # (N_sub,)

            # Sample the scene flow
            # if i > 0:
            #     scene_flow = calculate_scene_flow_2(i, joint_data_gt_augmented, articulations, points_world[i-1], part_ids_old[i-1])
                
                
            #     #scene_flow_sampled = scene_flow[sampled_pt_idx.cpu().squeeze(0).numpy()]  # (N_sub, 3)
            #     scene_flow_all.append(scene_flow)

            if i < len(depth_paths) - 1:
                scene_flow = calculate_scene_flow_3(artic_cnt, i, joint_art_order, joint_data_gt, articulations, points_world[i], part_ids_old[i])
                scene_flow_all.append(scene_flow)
            else:
                scene_flow_all.append(np.zeros_like(points_world[i]))
            

            # Calculate forward-backward point tracks and save them
            _, _ = calculate_point_tracks(artic_cnt, render_path, i, joint_art_order, joint_data_gt, articulations, points_world[i], part_ids_old[i])
                
        import ipdb; ipdb.set_trace()

        points_world = np.stack(points_world, axis=0)  # (T, N, 3)
        grid_coords = np.stack(grid_coords, axis=0)  # (T, N, 2)
        point_ids = np.stack(point_ids, axis=0)  # (T, N)
        scene_flow_all = np.stack(scene_flow_all, axis=0)  # (T, N, 3)
        #scene_flow_all = np.concatenate([scene_flow_all, np.zeros((1, points_world.shape[1], 3))], axis=0)  # (T, N, 3)


        np.save(f"{render_path}/grid_coords.npy", grid_coords)

        #NOTE: More robust min-max normalization
        pcd_min = np.percentile(points_world, 1, axis=(0,1))
        pcd_max = np.percentile(points_world, 99, axis=(0,1))
        center = (pcd_max + pcd_min) / 2
        scale = (pcd_max - pcd_min).max()
        points_world_normalized = (points_world - center) / (scale / 2)

        # Concatenate the point IDs to the point cloud data
        points_world_normalized = np.concatenate((points_world_normalized, point_ids[..., np.newaxis]), axis=-1)  # (T, N, 4)
        np.save(f"{render_path}/points_world_normalized.npy", points_world_normalized)

        scale_center = {'scale': scale, 'center': center}
        np.savez(f"{render_path}/scale_center.npz", **scale_center)

        
        # Save the scene flow
        scene_flow_all = scene_flow_all / (scale / 2) # Normalize the scene flow according to the point cloud normalization
        np.save(f"{render_path}/scene_flow.npy", scene_flow_all)


        # Rename joint IDs according to new_link_ids and normalize the joints
        joint_data_gt = np.load(render_path + '/joint_data_gt.npz', allow_pickle=True)
        joint_data_gt_renamed = {}
        for link_name, link_data in articulations.items():
            if link_data['joint_type'] != 'fixed':
                joint_name = link_data['joint_name']
                if joint_name in joint_data_gt.files:
                    mask_id_old = link_data['mask_id']
                    joint_data = joint_data_gt[joint_name].item()
                    # Normalize the pivot point
                    if joint_data['joint_type'] == 'revolute':
                        joint_data['pivot_world'] = ( (np.array(joint_data['pivot_world']) - center) / (scale / 2) ).tolist()

                    joint_data_gt_renamed[f"joint_{new_link_ids[mask_id_old]}"] = joint_data
                    
        np.savez(render_path + '/joint_data_gt_renamed.npz', **joint_data_gt_renamed)
            
        
        
        
        
        #new_part_masks, sem_masks, joint_bases, joint_axises = get_sem_and_instance_mask(articulations, anno_links, object_part_masks)
        
        # if view:
        #     view_point_clouds(world_point_clouds, per_point_rgbs, joint_bases, joint_axises)
        #     view_sem_labels(world_point_clouds, sem_masks)
        #     view_part_labels(world_point_clouds, new_part_masks)
        # np.savez(save_path + '/{}_{}_{}.npz'.format(object_id, artic_state, view_id),
        #         pcd_world=world_point_clouds,
        #         rgbs=per_point_rgbs,
        #         instance_mask=new_part_masks,
        #         function_mask=sem_masks,
        #         extrinsic=camera2world_matrix,
        #         joint_bases=joint_bases,
        #         joint_axises=joint_axises)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--urdf_path', default='/data/where2act_original_sapien_dataset/', help='name of the dataset we use')
    parser.add_argument('--render_dir_path', default='./data/rendered_data/', help='name of the dataset we use')
    #parser.add_argument('--save_path', default='./train_processed/', help='name of the dataset we use')
    parser.add_argument('--view_render', default=0, help='name of the dataset we use')
    parser.add_argument('--ins_list_file', default=0, help='name of the dataset we use')
    parser.add_argument('--cat', default='globe', help='name of the dataset we use')

    args = parser.parse_args()
    process_data(args.render_dir_path, args.cat)

