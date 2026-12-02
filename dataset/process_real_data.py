import copy
import os
import json
import numpy as np
import argparse
import open3d as o3d
from PIL import Image
import h5py
from glob import glob
from pytorch3d.ops import sample_farthest_points
import torch
from pathlib import Path


def sort_key(path):
    return int(Path(path).name.split('.')[0].split('_')[-1])


def main(data_path, num_points=2048):
    # Load pointmap (T, H, W, 3)
    pointmap = np.load(os.path.join(data_path, "pointmap.npy"))

    # Load object masks
    masks = sorted(glob(os.path.join(data_path, "masks", "*.png")), key=sort_key)

    point_cloud = []
    num_pst = []
    masked_points = []
    grid_coords = []
    for i, m in enumerate(masks):
        # Remove the background
        mask = (np.array(Image.open(m)) / 255.0).astype(np.bool_) # (H, W)
        masked_pcd = pointmap[i, mask][..., :3]  # (N, 3)
        coords = np.array(np.nonzero(mask)).T  # (N, 2) --> (row, column) format
        num_pst.append(masked_pcd.shape[0])
        masked_points.append(masked_pcd)

        # Subsample the point cloud
        points = torch.from_numpy(masked_pcd).float().unsqueeze(0).to("cuda") # (1, N, 3)
        sampled_position, sampled_pt_idx = sample_farthest_points(points, K=num_points)
        
        point_cloud.append(sampled_position.cpu().squeeze(0).numpy()) # (N_sub, 3)
        grid_coords.append(coords[sampled_pt_idx.cpu().numpy()].squeeze(0))  # (N_sub, 2)

        
    point_cloud = np.stack(point_cloud, axis=0) # (T, N_sub, 3)
    grid_coords = np.stack(grid_coords, axis=0)  # (T, N_sub, 2)

    # Save pixel coords of the sampled points
    np.save(os.path.join(data_path, "grid_coords.npy"), grid_coords)

    # Save cam parameters
    camera_paths = sorted(glob(os.path.join(data_path, "camera", "*.npz")), key=sort_key)
    cam_poses = np.stack([np.load(p)['pose'] for p in camera_paths]) # (T, 4, 4)
    intrinsics = np.load(camera_paths[0])['intrinsics'] # (3, 3)
    np.save(os.path.join(data_path, "cam_poses.npy"), cam_poses)
    np.save(os.path.join(data_path, "intrinsic_matrix.npy"), intrinsics)

    # Normalize the point cloud sequence
    pcd_min = np.percentile(point_cloud, 1, axis=(0,1))
    pcd_max = np.percentile(point_cloud, 99, axis=(0,1))
    center = (pcd_max + pcd_min) / 2
    scale = (pcd_max - pcd_min).max()
    norm_pcd = (point_cloud - center) / (scale / 2)

    np.save(os.path.join(data_path, "points_world_normalized.npy"), norm_pcd)

    scale_center = {'scale': scale, 'center': center}
    np.savez(os.path.join(data_path, "scale_center.npz"), **scale_center)





if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='./data', help='real-world data path')
    parser.add_argument('--num_points', default='2048', type=int, help='num of points to sample')
    
    args = parser.parse_args()
    main(args.data_path, args.num_points)
