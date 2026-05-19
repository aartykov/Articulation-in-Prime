import math
import os
import pdb
import json
import numpy as np
import sapien.core as sapien
import argparse
from matplotlib import pyplot as plt
import copy
from PIL import Image
import h5py


def generate_pingpong_trajectory(radius, base_height, height_variation, num_frames, start_angle, end_angle, num_cycles=2, smooth_turnaround=True):
    """
    Generates XYZ camera positions that sweep back and forth between two angles multiple times.
    
    Args:
        radius (float): Distance from the origin.
        base_height (float): The average height of the camera.
        height_variation (float): How much the camera swoops up and down.
        num_frames (int): Total number of frames generated.
        start_angle (float): The starting azimuth angle in radians.
        end_angle (float): The ending azimuth angle in radians.
        num_cycles (float): How many full back-and-forth round trips the camera makes.
        smooth_turnaround (bool): If True, uses a sine wave for smooth ease-in/ease-out. 
                                  If False, uses constant speed (linear).
    """
    # Create a time array from 0 to the number of cycles
    t = np.linspace(0, num_cycles, num_frames)
    
    if smooth_turnaround:
        # Cosine wave interpolation
        # Smoothly oscillates between 0.0 and 1.0
        # We shift by pi so it starts exactly at 0.0
        fraction = 0.5 - 0.5 * np.cos(t * 2 * np.pi)
    else:
        # Triangle wave interpolation (Constant Speed)
        # Linearly bounces back and forth between 0.0 and 1.0
        fraction = 1.0 - 2.0 * np.abs((t % 1.0) - 0.5)

    #  Map the 0.0-1.0 fraction to our actual start and end angles
    theta = start_angle + fraction * (end_angle - start_angle)
    
    #  Calculate the XYZ positions
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    
    # Tie the Z height directly to the angle so it behaves consistently at the same spatial points
    z = base_height + height_variation * np.cos(theta)
    
    positions = np.column_stack((x, y, z))
        
    return positions


def generate_sapien_turntable_poses(radius, base_height, height_variation, num_frames, start_angle, end_angle):
    """
    Generates a sequence of 4x4 matrices for a smooth turntable orbit with changing height.
    Formatted specifically for SAPIEN (+X Forward, +Y Left, +Z Up).
    """
    poses_4x4 = []
    
    # 1. Generate angles for a continuous 360-degree loop
    #theta = np.linspace(0, 2 * np.pi, num_frames, endpoint=False)
    theta = np.linspace(start_angle, end_angle, num_frames)
    
    # 2. Calculate the XYZ positions
    # Circle in the XY plane, with smoothly oscillating Z (height)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    z = base_height + height_variation * np.cos(theta)
    
    positions = np.column_stack((x, y, z))
        
    return positions


def generate_spiral_trajectory(radius, start_angle, end_angle, start_height, end_height, num_steps, rotations=1):
    # theta now goes from 0 to (2 * pi * rotations)
    #theta = np.linspace(0, 2 * np.pi * rotations, num_steps)
    theta = np.linspace(start_angle, end_angle, num_steps)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    # Linearly interpolate height from start to end
    z = np.linspace(start_height, end_height, num_steps)
    
    return np.vstack([x, y, z]).T



def generate_circular_trajectory(radius, start_angle, end_angle, num_steps, height, noise_scale=0.05):
    theta = np.linspace(start_angle, end_angle, num_steps)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    z = np.ones(num_steps) * height  # Fixed height (adjust as needed)
    
    # Add small noise to simulate natural hand motion
    x += np.random.normal(0, noise_scale, num_steps)
    y += np.random.normal(0, noise_scale, num_steps)
    z += np.random.normal(0, noise_scale * 0.5, num_steps)  # Less vertical noise
    
    return np.vstack([x, y, z]).T


def generate_camera_poses(item, num_steps=11):
    if item == "drawer" or item == 'fridge' or item == 'table' or item == 'oven' or item == 'washer' or item == 'phone' or item == 'stapler' or item == 'camera' or item == 'bucket' or item == 'faucet' or item == 'CoffeMachine':
        radius_min, radius_max = 4.0, 6.0 #2.0, 3.0 
        r = 4.5 #np.random.uniform(radius_min, radius_max)
        height_min, height_max = 1.0, 3.0 #1.0, 2.5
        height = 2.0 #np.random.uniform(height_min, height_max)
        
        front_left_min = 90   # Left side of front
        front_left_max = 155   # 
        front_right_min = 90   # Right side of front  
        front_right_max = 155  #

        # Choose direction (left-to-right or right-to-left)
        direction = 1 #np.random.choice([-1, 1])

        if direction == 1:  # Left to right movement
            start_angle = np.random.uniform(np.deg2rad(front_left_min), np.deg2rad(front_left_max)) * direction
            rot_angle = np.deg2rad(110) #np.random.uniform(np.deg2rad(45), np.deg2rad(80)) * direction  # Move rightward
        else:  # Right to left movement
            start_angle = np.random.uniform(np.deg2rad(front_right_min), np.deg2rad(front_right_max)) * direction
            rot_angle = np.deg2rad(210) #np.random.uniform(np.deg2rad(45), np.deg2rad(80)) * direction  # Move leftward

        end_angle = start_angle + rot_angle
    
    elif item == 'laptop' or item == 'suitcase' or item == 'blade' or item == 'scissors' or item == 'eyeglasses' or item == 'usb' or item == 'display' or item == 'lighter' or item == 'fan' or item == 'bottle' or item == 'globe' or item == 'lamp':
        radius_min, radius_max = 3.5, 4.5 #3.0
        r = 5.5 #np.random.uniform(radius_min, radius_max)
        height_min, height_max = 1.0, 2.5 #1.5, 2.5
        height = 2.5 #np.random.uniform(height_min, height_max)
        direction = 1 #np.random.choice([-1, 1]) # direction of the cam motion
        start_angle = np.deg2rad(70) #np.random.uniform(np.deg2rad(90), np.deg2rad(155)) * direction
        rot_angle = np.random.uniform(np.deg2rad(70), np.deg2rad(270)) * direction #np.random.uniform(np.deg2rad(50), np.deg2rad(120)) * direction
        end_angle = start_angle + rot_angle #np.random.uniform(np.deg2rad(180), np.deg2rad(225))

    elif item == 'box':
        radius_min, radius_max = 4.0, 5.0 #3.0
        r = np.random.uniform(radius_min, radius_max)
        height_min, height_max = 2.0, 3.5 #1.5, 2.5
        height = np.random.uniform(height_min, height_max)
        direction = np.random.choice([-1, 1]) # direction of the cam motion
        start_angle = np.random.uniform(np.deg2rad(60), np.deg2rad(155)) * direction
        rot_angle = np.random.uniform(np.deg2rad(150), np.deg2rad(200)) * direction #np.random.uniform(np.deg2rad(50), np.deg2rad(120)) * direction
        end_angle = start_angle + rot_angle #np.random.uniform(np.deg2rad(180), np.deg2rad(225))


        
        

    # Generate camera trajectory
    cam_positions = generate_pingpong_trajectory(r, height, 2, num_steps, start_angle, end_angle, num_cycles=1, smooth_turnaround=True)
    #cam_positions = generate_sapien_turntable_poses(r, height, 2, num_steps, start_angle, end_angle)
    #cam_positions = generate_circular_trajectory(r, start_angle, end_angle, num_steps, height, noise_scale=0.05)
    #cam_positions = generate_spiral_trajectory(r, start_angle, end_angle, 2.0, 3.5, num_steps, rotations=1)    
    
    return cam_positions



def get_cam_pos_fix(theta, phi, distance):
    x = math.sin(math.pi / 180 * theta) * math.cos(math.pi / 180 * phi) * distance
    y = math.sin(math.pi / 180 * theta) * math.sin(math.pi / 180 * phi) * distance
    z = math.cos(math.pi / 180 * theta) * distance
    return np.array([x, y, z])

def get_camera_pos_mat(camera):
    # Converts OpenGL camera frame  →  OpenCV camera frame
    Rtilt = camera.get_model_matrix()
    Rtilt_rot = Rtilt[:3, :3] @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    Rtilt_trl = Rtilt[:3, 3]
    cam2_wolrd = np.eye(4)
    cam2_wolrd[:3, :3] = Rtilt_rot
    cam2_wolrd[:3, 3] = Rtilt_trl
    return cam2_wolrd

def set_robot_articulation(cat, robot, motion_amounts, joint_q_range=0.6, qpos=None):
    # # urdf load
    # loader = scene.create_urdf_loader()
    # loader.fix_root_link = True
    # robot = loader.load(urdf_file)
    # assert robot, "URDF not loaded."

    #import ipdb; ipdb.set_trace()
    
    joints = robot.get_joints()
    if np.any(qpos == None):
        qpos = []
        i = 0
        for joint in joints:
            if joint.get_parent_link() is None:
                continue
            joint_type = joint.type
            if joint_type == 'revolute' or joint_type == 'prismatic' or joint_type == 'continuous':
                joint_limits = joint.get_limits()[0]
                joint_range = joint_limits[1] - joint_limits[0]
                # Randomly sets joint position within joint_q_range (default 0.6)
                #joint_pos = np.random.uniform(joint_limits[0], joint_range*joint_q_range + joint_limits[0])
                joint_pos = motion_amounts[i]
                i += 1

                if cat == "stapler":
                    for j in joints: 
                        if j.name != joint.name and j.type == "revolute":
                            joints.remove(j)
                            qpos.append(joint_pos)
                            #import ipdb; ipdb.set_trace()
                    
                
                qpos.append(joint_pos)
        qpos = np.array(qpos)
        assert qpos.shape[0] == robot.get_qpos().shape[0], 'qpos shape not match.'
    
    
    robot.set_qpos(qpos=qpos)
    
    return robot, qpos


def set_joint_articulation(robot, joint_mv, motion_amount):
    # 1. Get the current state as a reference
    current_qpos = robot.get_qpos() 
    active_joint_idx = 0 

    joints = robot.get_joints()
    
    qpos = []
    for joint in joints:
        # IMPORTANT: Skip fixed joints and root links. 
        # They do not have entries in the qpos vector.
        if joint.type not in ['revolute', 'prismatic', 'continuous']:
            continue
        
        # If this is the joint we want to move
        if joint.name == joint_mv.name:
            # Assign the new target position
            qpos.append(motion_amount)
        
        # ELSE: Assign the last known position to keep it stationary
        else:
            # Check if we have a valid index in the current robot state
            if active_joint_idx < len(current_qpos):
                qpos.append(current_qpos[active_joint_idx])
            else:
                qpos.append(0.0)
                
        # Only increment the index for MOVABLE joints
        active_joint_idx += 1

    # Finally, apply the full vector
    qpos = np.array(qpos)
    assert qpos.shape[0] == robot.get_qpos().shape[0], 'qpos shape not match.'

    robot.set_qpos(qpos=qpos)

    return robot


def set_init_articulation(robot, motion_amount):
    # 1. Get the current state as a reference
    current_qpos = robot.get_qpos() 
    active_joint_idx = 0 

    joints = robot.get_joints()
    
    qpos = []
    for i, joint in enumerate(joints):
        # IMPORTANT: Skip fixed joints and root links. 
        # They do not have entries in the qpos vector.
        if joint.type not in ['revolute', 'prismatic', 'continuous']:
            continue
        
        qpos.append(motion_amount)
        

    # Finally, apply the full vector
    qpos = np.array(qpos)
    assert qpos.shape[0] == robot.get_qpos().shape[0], 'qpos shape not match.'

    robot.set_qpos(qpos=qpos)

    return robot


def set_scene(camera_mount_actor, cam_pos, width=800, height=800):
    # sim = sapien.Engine()
    # renderer = sapien.SapienRenderer()
    # sim.set_renderer(renderer)
    # renderer = sapien.SapienRenderer()
    # sim.set_renderer(renderer)
    # scene_config = sapien.SceneConfig()
    # scene = sim.create_scene(scene_config)
    # scene.set_timestep(1 / 240.0)

    # scene.set_ambient_light([0.5, 0.5, 0.5])
    # # scene.add_directional_light([0, 1, -1], [0.5, 0.5, 0.5], shadow=True)
    # scene.add_point_light([1, 2, 2], [1, 1, 1], shadow=True)
    # scene.add_point_light([1, -2, 2], [1, 1, 1], shadow=True)
    # scene.add_point_light([-1, 0, 1], [1, 1, 1], shadow=True)
    
    # # urdf load
    # loader = scene.create_urdf_loader()
    # loader.fix_root_link = True
    # robot = loader.load(urdf_file)
    # assert robot, "URDF not loaded."
    # joints = robot.get_joints()
    # qpos = []
    # for joint in joints:
    #     if joint.get_parent_link() is None:
    #         continue
    #     joint_type = joint.type
    #     if joint_type == 'revolute' or joint_type == 'prismatic' or joint_type == 'continuous':
    #         joint_limits = joint.get_limits()[0]
    #         joint_range = joint_limits[1] - joint_limits[0]
    #         # Randomly sets joint position within joint_q_range (default 0.6)
    #         qpos.append(np.random.uniform(joint_limits[0], joint_range*joint_q_range + joint_limits[0]))
    # qpos = np.array(qpos)
    # assert qpos.shape[0] == robot.get_qpos().shape[0], 'qpos shape not match.'
    # robot.set_qpos(qpos=qpos)
    # camera_mount_actor = scene.create_actor_builder().build_kinematic()
    # camera = scene.add_mounted_camera(
    #     name="camera",
    #     actor=camera_mount_actor,
    #     pose=sapien.Pose(),  # relative to the mounted actor
    #     width=width,
    #     height=height,
    #     fovx=np.deg2rad(35.0),
    #     fovy=np.deg2rad(35.0),
    #     near=0.1,
    #     far=100.0,
    # )
    forward = -cam_pos / np.linalg.norm(cam_pos)
    left = np.cross([0, 0, 1], forward)
    left = left / np.linalg.norm(left)
    up = np.cross(forward, left)
    mat44 = np.eye(4)
    mat44[:3, :3] = np.stack([forward, left, up], axis=1)
    mat44[:3, 3] = cam_pos
    camera_mount_actor.set_pose(sapien.Pose(mat44))
    # scene.step()
    # scene.update_render()
    # camera.take_picture()
    return mat44

def get_seg_mask(camera):
    seg_labels = camera.get_uint32_texture("Segmentation")  # [H, W, 4]
    part_mask_image = seg_labels[..., 1].astype(np.uint8)  # actor-level
    return part_mask_image

def get_link_name_and_mask_id(cabinet, moving_joints=None):
    moving_joints_names = [joint.name for joint in moving_joints]

    articulation_information = {}
    for link, joint in zip(cabinet.get_links(), cabinet.get_joints()):
        if len(link.get_visual_bodies()) == 0:
            continue
        
        if joint.name in moving_joints_names:
            active = True
        else:
            active = False


        # check_mesh_bbox(base_part_mesh)
        articulation_information[link.get_name()] = {"name": link.get_name(),
                                                     "mask_id": link.get_id(),
                                                     "joint_type": joint.type,
                                                     "joint_name": joint.name,
                                                     "parent_link": joint.get_parent_link().get_name(),
                                                     "active" : active
                                                     }
    return articulation_information

def change_image_background(object_mask_ids, mask_map, rgb_image):
    mask_ids = np.unique(mask_map)
    invalid_masks = []
    for mask_id in mask_ids:
        if mask_id not in object_mask_ids:
            invalid_masks.append(mask_id)
    valid_mask = np.ones_like(mask_map)
    for in_valid_mask in invalid_masks:
        valid_mask = valid_mask & (mask_map != in_valid_mask)
    valid_mask = valid_mask.astype(bool)
    no_background_image = copy.deepcopy(rgb_image)
    no_background_image[~valid_mask] = np.array([216, 206, 189], dtype=np.uint8)
    return no_background_image


def get_gt_joint_data(mv_joint):
    # Get the global pose of the child link
    #child_link_pose = mv_joint.get_child_link().get_pose()
    #parent_link_pose = mv_joint.get_parent_link().get_pose()

    # The joint's pose relative to the child link
    #joint_local_pose = mv_joint.get_pose_in_child()
    #joint_local_pose = mv_joint.get_pose_in_parent()

    # Transform the local joint origin to world space
    #joint_world_pose = parent_link_pose.transform(joint_local_pose)

    #joint_world_pose = mv_joint.get_global_pose()
    joint_world_pose = mv_joint.get_parent_link().pose * mv_joint.get_pose_in_parent()
    
    if mv_joint.type == 'revolute':
        pivot_world = joint_world_pose.p
    else:
        pivot_world = None

    # The axis of rotation/translation in world coordinates
    # SAPIEN joints always operate on their LOCAL X-AXIS [1, 0, 0]
    # We extract the first column of the rotation matrix to get the X-direction
    axis_world = joint_world_pose.to_transformation_matrix()[:3, 0] #[:3, :3] @ np.array([1, 0, 0])  #[:3, 0]

    joint_data = dict()
    joint_data["joint_type"] = mv_joint.type
    joint_data["pivot_world"] = pivot_world.tolist() if pivot_world is not None else None
    joint_data["axis_world"] = axis_world.tolist()
    
    return joint_data


def get_joint_state(robot, mv_joint):
    qpos = robot.get_qpos()

    offset = 0
    for joint in robot.get_joints():
        dof = joint.get_dof()
        
        if joint is mv_joint:
            joint_state = qpos[offset: offset + dof]
            break
        
        offset += dof
    
    return joint_state[0]


def render_data(args, urdf_path, cat, save_path):
    # Read the train/test split
    obj_ids = ['10905']
    # with open(ins_list_file, 'r') as f:
    #     for line in f:
    #         if line.split(" ")[1].split("\n")[0] == cat:
    #             obj_id = line.split(" ")[0]
    #             obj_ids.append(obj_id)

    
    
    
    #import ipdb; ipdb.set_trace()
    
    for object_id in obj_ids:
        print("Processing object {}".format(object_id))

        # Create the scene
        sim = sapien.Engine()
        renderer = sapien.SapienRenderer()
        sim.set_renderer(renderer)
        renderer = sapien.SapienRenderer()
        sim.set_renderer(renderer)
        scene_config = sapien.SceneConfig()
        scene = sim.create_scene(scene_config)
        scene.set_timestep(1 / 240.0)

        scene.set_ambient_light([0.5, 0.5, 0.5])
        # scene.add_directional_light([0, 1, -1], [0.5, 0.5, 0.5], shadow=True)
        scene.add_point_light([1, 2, 2], [1, 1, 1], shadow=True)
        scene.add_point_light([1, -2, 2], [1, 1, 1], shadow=True)
        scene.add_point_light([-1, 0, 1], [1, 1, 1], shadow=True)


        # Create camera object
        camera_mount_actor = scene.create_actor_builder().build_kinematic()
        camera = scene.add_mounted_camera(
            name="camera",
            actor=camera_mount_actor,
            pose=sapien.Pose(),  # relative to the mounted actor
            width=int(args.width),
            height=int(args.height),
            fovx=np.deg2rad(35.0),
            fovy=np.deg2rad(35.0),
            near=0.1,
            far=100.0,
        )

        #import ipdb; ipdb.set_trace()

        # urdf load
        urdf_file = "{}/{}/mobility.urdf".format(urdf_path, object_id)
        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        robot = loader.load(urdf_file)
        assert robot, "URDF not loaded."


        # Set Articulation Amounts
        moving_joints = [joint for joint in robot.get_joints() if joint.type in ['revolute', 'prismatic', 'continuous']]
        #import ipdb; ipdb.set_trace()
        #moving_joints = [moving_joints[0]]
        num_moving_joints = len(moving_joints)
        min_angles = [float(x)/180 * np.pi for x in args.min_angles.split(',')]
        # Set varying number of articulation limits
        max_angles = []
        for i in range(len(min_angles)):
            if int(args.max_limits.split(',')[i]) == 0:
                max_angles.append(0)
            else:
                max_angles.append(np.random.randint(int(args.min_limits.split(',')[i]), int(args.max_limits.split(',')[i])) / 180 * np.pi)
        max_angles = [-90 / 180 * np.pi]#, 90 / 180 * np.pi, 40 / 180 * np.pi, 40 / 180 * np.pi]
        ARTIC_CNT = 25
        num_joints = num_moving_joints 
        print(num_joints)
        steeringAngleArray = np.tile(np.linspace(0, 1, ARTIC_CNT).reshape(-1, 1), (1, num_joints)) * (np.array([max_angles]).reshape(-1) - np.array([min_angles]).reshape(-1)) + np.array([min_angles]).reshape(-1)

        if False:
            steeringAngleArray = -1 * steeringAngleArray
        
        
        # Generate camera poses
        cam_poses = generate_camera_poses(cat, num_steps=ARTIC_CNT * len(moving_joints))


        # Set the initial articulation state for some objects (e.g. box)
        if cat == 'box':
            robot = set_init_articulation(robot, motion_amount=np.deg2rad(-45))
            scene.step()
        elif cat == 'usb':
            robot = set_init_articulation(robot, motion_amount=np.deg2rad(-80))
            scene.step()
        # elif cat == 'bucket':
        #     robot = set_init_articulation(robot, motion_amount=np.deg2rad(-80))
        #     scene.step()
        # elif cat == 'phone':
        #     robot = set_init_articulation(robot, motion_amount=-0.7)
        #     scene.step()
        

        
        render_path = os.path.join(save_path, f"{cat}_{object_id}")
        rgb_path = os.path.join(render_path, 'rgb')
        depth_path = os.path.join(render_path, 'depth')
        mask_path = os.path.join(render_path, 'mask')
        os.makedirs(render_path, exist_ok=True)
        os.makedirs(rgb_path, exist_ok=True)
        os.makedirs(depth_path, exist_ok=True)
        os.makedirs(mask_path, exist_ok=True)

        poses = []
        render_cnt = 0
        joint_data_gt = dict()
        joint_art_queue = dict() # joint articulation queue
        #part_transforms_world = dict() # store the world transform of each part for all articulation states and scene flow calculation
        part_transforms_world = {joint.get_child_link().get_name(): [] for joint in moving_joints}
        for j, mv_joint in enumerate(moving_joints):
            joint_art_queue[j] = mv_joint.name
            #print('Before Motion: ', moving_joints[0].get_parent_link().pose)
            #import ipdb; ipdb.set_trace()
            part_transforms = []
            joint_states = []
            for artic_state_id in range(ARTIC_CNT):
                #for render_view_id in range(5):
                #phi = np.random.uniform(150, 210)  # yaw
                #theta = np.random.uniform(50, 80)  # pitch
                #distance = np.random.uniform(4.5, 5.0)
                cam_pos = cam_poses[render_cnt] #get_cam_pos_fix(theta, phi, distance)
                #import ipdb; ipdb.set_trace()
                mat44 = set_scene(camera_mount_actor, cam_pos, 512, 512)
                # Articulate the robot
                #print("Processing articulation state {} and view {}".format(artic_state_id, render_view_id))
                motion_amount = steeringAngleArray[artic_state_id, j]
                #print('Joint name: ', mv_joint.name)
                robot = set_joint_articulation(robot, mv_joint, motion_amount)

                # Render an image
                scene.step()
                scene.update_render()
                camera.take_picture()
                
                #import ipdb; ipdb.set_trace()

                intrinsic_matrix = camera.get_intrinsic_matrix()
                #result = {"camera_intrinsic": intrinsic_matrix}
                rgba = camera.get_float_texture('Color')
                rgb = rgba[:, :, :3]
                #result["rgb_image"] = rgb_img
                # Each pixel is (x, y, z, render_depth) in camera space (OpenGL/Blender)
                # The first 3 channels represent the 3D position of each pixel in the OpenGL camera space, 
                # and the last channel stores the z-buffer value commonly used in rendering. 
                position = camera.get_float_texture('Position')
                depth_map = -position[..., 2]
                #import ipdb; ipdb.set_trace()
                camera2world_matrix = get_camera_pos_mat(camera)
                #result["depth_map"] = depth_map
                #result["camera2world_matrix"] = camera2world_matrix
                part_mask_image = get_seg_mask(camera)
                print("Unique part ids in the segmentation map: ", np.unique(part_mask_image))
                #result["part_mask_map"] = part_mask_image.astype(np.uint8)
                #view_save_path = os.path.join(artic_path, str(render_view_id))
                #print('Saving to {}'.format(save_path))
                #os.makedirs(view_save_path, exist_ok=True)
                #np.savez(view_save_path + '/' + 'render.npz', **result)
                """
                articulation_information = get_link_name_and_mask_id(robot)
                with open(render_path + '/' + 'articulation.json', 'w') as f:
                    json.dump(articulation_information, f)
                """
                # Save RGB, depth, and mask images
                white = np.ones_like(rgb)
                mask_fg = (part_mask_image > 0)[..., None]
                rgb_white_bg = rgb * mask_fg + white * (1 - mask_fg)
                rgb_img = (rgb_white_bg * 255).clip(0, 255).astype("uint8")
                Image.fromarray(rgb_img).save(os.path.join(rgb_path, '{:04d}.png'.format(render_cnt)))
                hf = h5py.File(os.path.join(depth_path, f"{render_cnt:04d}.h5"), 'w')
                hf.create_dataset('data', data=depth_map)
                hf.close()

                # Save depth as png for visualization (optional)
                depth_mm = depth_map * 1000.0
                depth_uint16 = depth_mm.astype(np.uint16)
                Image.fromarray(depth_uint16).save(os.path.join(depth_path, '{:04d}.png'.format(render_cnt)))

                # Set the background to white for better visualization of the mask
                part_mask_image[part_mask_image == 0] = 255
                Image.fromarray(part_mask_image.astype(np.uint8)).save(os.path.join(mask_path, '{:04d}.png'.format(render_cnt)))
                poses.append(camera2world_matrix) # c2w in OpenCV format

                render_cnt += 1


                # Retrieve state of the joint in world space
                child_link_pose = mv_joint.get_child_link().get_pose()
                # if mv_joint.type == 'revolute':
                #     joint_states.append(child_link_pose.q)
                # else:
                #     joint_states.append(child_link_pose.p)
                
                #joint_states.append(motion_amount)
                joint_state = get_joint_state(robot, mv_joint)
                joint_states.append(joint_state)


                # if render_cnt == 15:
                #     import ipdb; ipdb.set_trace()
                
                
                #part_transforms.append(child_link_pose.to_transformation_matrix().tolist())
                # Record the world transform of each part for this articulation state
                for joint in moving_joints:
                    clink_pose = joint.get_child_link().get_pose()
                    part_transforms_world[joint.get_child_link().get_name()].append(clink_pose.to_transformation_matrix().tolist())
            
            
            
            #part_transforms_world[mv_joint.get_child_link().get_name()] = part_transforms
            
            
            # Store the ground truth joint data for this joint
            joint_data = get_gt_joint_data(mv_joint)
            joint_data_gt[mv_joint.name] = joint_data

            
            #print('After Motion: ', moving_joints[0].get_parent_link().pose)
            #import ipdb; ipdb.set_trace()


            joint_data_gt[mv_joint.name]['joint_states'] = joint_states

        
        #import ipdb; ipdb.set_trace()
        
    
        
        # Save the gt joint data
        np.savez(os.path.join(render_path, 'joint_data_gt.npz'), **joint_data_gt)
        
                
        poses = np.stack(poses, axis=0) # [num_views, 4, 4]
        np.save(os.path.join(render_path, 'cam_poses.npy'), poses)

        # Calculate and save intrinsic matrix
        np.save(os.path.join(render_path, 'intrinsic_matrix.npy'), intrinsic_matrix)

        # Save articulation information (link names and their corresponding mask ids)
        articulation_information = get_link_name_and_mask_id(robot, moving_joints)
        with open(render_path + '/' + 'articulation.json', 'w') as f:
            json.dump(articulation_information, f)

        # Save joint articulation order
        with open(os.path.join(render_path, 'joint_articulation_order.json'), 'w') as f:
            json.dump(joint_art_queue, f)

        # Save part transforms in world space
        fixed_joint = [joint for joint in robot.get_joints() if joint.type == 'fixed'][0]
        part_transforms_static_link = [fixed_joint.get_child_link().get_pose().to_transformation_matrix().tolist() for i in range(len(cam_poses))]
        part_transforms_world[fixed_joint.get_child_link().get_name()] = part_transforms_static_link
        # Change keys to mask_ids
        part_transforms_world_new = {}
        for link_name, info in part_transforms_world.items():
            mask_id = str(articulation_information[link_name]['mask_id'])
            part_transforms_world_new[mask_id] = info

        #np.savez(os.path.join(render_path, 'part_transforms_world.npz'), **part_transforms_world_new)


        
        # Remove robot from the scene
        scene.remove_articulation(robot)

        # Clean up scene
        del scene
        del scene_config

        # Clean up renderer
        sim.set_renderer(None)   # detach renderer first
        del renderer

        # Clean up engine
        del sim

        

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--urdf_path', default='/home/aartykov/articulated-pose/dataset/sapien/', help='name of the dataset we use')
    parser.add_argument('--save_path', default='./data/rendered_data/nips_data/', help='name of the dataset we use')
    parser.add_argument('--cat', default='fridge', help='name of the dataset we use')
    #parser.add_argument('--render_view_id', default=1, help='name of the dataset we use')
    #parser.add_argument('--view_render', default=0, help='name of the dataset we use')
    parser.add_argument('--height', default='512', help='name of the dataset we use')
    parser.add_argument('--width', default='512', help='name of the dataset we use')
    #parser.add_argument('--ins_list_file', default='train', help='name of the dataset we use')
    parser.add_argument('--min_limits', default='30', help='min articulation amounts')
    parser.add_argument('--max_limits', default='50', help='max articulation amounts')
    parser.add_argument('--min_angles', default='0', help='min articulation angles')
    #parser.add_argument('--num_moving_parts', default=1, help='number of moving parts to articulate')
    args = parser.parse_args()
    render_data(args, args.urdf_path, args.cat, args.save_path)







