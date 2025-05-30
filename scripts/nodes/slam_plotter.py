
#!/usr/bin/env python
import rosbag
import numpy as np
import matplotlib.pyplot as plt
from sensor_msgs.msg import PointCloud2
import sensor_msgs.point_cloud2 as pc2
from geometry_msgs.msg import PoseStamped
import os
import open3d as o3d

# ========= CONFIG =========
bag_path = "/home/chibuzo/rosbags/slam_run.bag"
out_dir = "/home/chibuzo/rosbags/slam_plot_output"
os.makedirs(out_dir, exist_ok=True)

# ========= Containers =========
slam_xy = []
dr_xy = []
slam_pose_x, slam_pose_y = [], []
dr_pose_x, dr_pose_y = [], []
slam_times = []
aligned_scans = []
current_scans = []
state_log = []

stitched_points = []


# ========= Helpers =========
def extract_pose(msg):
    return msg.pose.pose.position.x, msg.pose.pose.position.y

def extract_xy_from_pc2(pc_msg):
    points = []
    for point in pc2.read_points(pc_msg, field_names=["x", "y"], skip_nans=True):
        x, y = point
        points.append((x, y))
    return np.array(points)

# ========= Read Bag =========
bag = rosbag.Bag(bag_path)

for topic, msg, t in bag.read_messages():
    time_sec = t.to_sec()

    if topic == "/slam/trajectory": # SLAM pose
        x, y = extract_pose(msg)
        slam_xy.append((time_sec, x, y))
        slam_pose_x.append(x)
        slam_pose_y.append(y)
        slam_times.append(time_sec)

    elif topic == "/dr/trajectory":  # DR pose
        x, y = extract_pose(msg)
        dr_xy.append((time_sec, x, y))
        dr_pose_x.append(x)
        dr_pose_y.append(y)

    elif topic == "/slam/scan_curr":
        current_scans.append(extract_xy_from_pc2(msg))

    # elif topic == "/slam/scan_icp_aligned":
    #     aligned_scans.append(extract_xy_from_pc2(msg))

    elif topic == "/slam/state_log":
        state_log.append(msg.data)
    
    # elif topic == "/slam/scan_icp_aligned":
    #     aligned_pc = extract_xy_from_pc2(msg)
    #     if aligned_pc.shape[0] > 0:
    #         stitched_points.append(aligned_pc)

    elif topic == "/slam/scan_icp_aligned":
        aligned_pc = extract_xy_from_pc2(msg)
        if aligned_pc.shape[0] > 0:
            aligned_scans.append(aligned_pc)
            # stitched_points.append(aligned_pc)

        if aligned_pc.shape[0] > 50:
            stitched_points.append(aligned_pc)




bag.close()

# ========= Interpolate DR to SLAM times =========
if slam_xy and dr_xy:
    dr_times, dr_xs, dr_ys = zip(*dr_xy)
    dr_interp_x = np.interp(slam_times, dr_times, dr_xs)
    dr_interp_y = np.interp(slam_times, dr_times, dr_ys)

    # ========= Compute SLAM error =========
    slam_xs = np.array([x for _, x, _ in slam_xy])
    slam_ys = np.array([y for _, _, y in slam_xy])
    slam_error = np.sqrt((slam_xs - dr_interp_x)**2 + (slam_ys - dr_interp_y)**2)

    # ========= Save SLAM error =========
    np.savetxt(os.path.join(out_dir, "slam_error.csv"),
               np.column_stack([slam_times, slam_error]),
               delimiter=",", header="time,error", comments="")

    # ========= Plot SLAM error =========
    plt.figure(dpi=200)
    plt.plot(slam_times, slam_error, label="SLAM vs DR Error", color="purple")
    plt.xlabel("Time [s]")
    plt.ylabel("Error [m]")
    plt.title("SLAM Position Error Over Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "slam_error_plot.png"))
    plt.close()

# ========= Save trajectories =========
np.savetxt(os.path.join(out_dir, "slam_pose.csv"),
           np.column_stack([slam_pose_x, slam_pose_y]),
           delimiter=",", header="x,y", comments="")
np.savetxt(os.path.join(out_dir, "dr_pose.csv"),
           np.column_stack([dr_pose_x, dr_pose_y]),
           delimiter=",", header="x,y", comments="")

# ========= Overlay Trajectory Plot =========
plt.figure()
plt.plot(dr_pose_x, dr_pose_y, label="Dead Reckoning", color="orange")
plt.plot(slam_pose_x, slam_pose_y, label="EKF SLAM", color="blue")
plt.xlabel("X [m]")
plt.ylabel("Y [m]")
plt.title("Overlay: SLAM vs Dead Reckoning")
plt.legend()
plt.axis("equal")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "slam_vs_dr_overlay.png"))
plt.close()

# ========= Individual Trajectories =========
plt.figure()
plt.plot(slam_pose_x, slam_pose_y, label="EKF SLAM", color="blue")
plt.xlabel("X [m]")
plt.ylabel("Y [m]")
plt.title("SLAM Trajectory")
plt.axis("equal")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "slam_path.png"))
plt.close()

plt.figure()
plt.plot(dr_pose_x, dr_pose_y, label="Dead Reckoning", color="orange")
plt.xlabel("X [m]")
plt.ylabel("Y [m]")
plt.title("Dead Reckoning Trajectory")
plt.axis("equal")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "dr_path.png"))
plt.close()

# ========= Plot ICP scan alignment =========
for i, (ref_pc, aligned_pc) in enumerate(zip(current_scans, aligned_scans)):
    if ref_pc.shape[0] == 0 or aligned_pc.shape[0] == 0:
        continue
    plt.figure(dpi=200)
    plt.scatter(ref_pc[:, 0], ref_pc[:, 1], s=1, label="Before ICP", color="gray")
    plt.scatter(aligned_pc[:, 0], aligned_pc[:, 1], s=1, label="After ICP", color="red")
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.title(f"ICP Alignment #{i}")
    plt.axis("equal")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"icp_scan_{i:03d}.png"))
    plt.close()

# ========= Plot State Log ±3σ Bounds =========
state_log = np.array(state_log)
if state_log.shape[0] > 0:
    x_vals = state_log[:, 0]
    y_vals = state_log[:, 1]
    yaw_vals = state_log[:, 2]
    sigma_x = 3 * np.sqrt(state_log[:, 3])
    sigma_y = 3 * np.sqrt(state_log[:, 4])
    sigma_yaw = 3 * np.sqrt(state_log[:, 5])
    time = np.arange(len(x_vals))

    for vals, sigma, label in zip([x_vals, y_vals, yaw_vals], [sigma_x, sigma_y, sigma_yaw], ["x", "y", "yaw"]):
        plt.figure(dpi=200)
        plt.plot(time, vals, label=f"{label} estimate", color="blue")
        plt.fill_between(time, vals - sigma, vals + sigma, alpha=0.3, color="green", label="±3σ bound")
        plt.xlabel("Timestep")
        plt.ylabel(label)
        plt.title(f"{label.upper()} with ±3σ bounds")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"state_{label}.png"))
        plt.close()

# ========= Stacked Histogram Summary =========
fig, axs = plt.subplots(4, 1, figsize=(3, 8))
labels = ["x", "y", "yaw"]
errors = [x_vals, y_vals, yaw_vals]
sigmas = [sigma_x, sigma_y, sigma_yaw]

for i in range(3):
    axs[i].hist(errors[i] - np.mean(errors[i]), bins=20, color='blue', alpha=0.8)
    axs[i].axvline(0, color='black', linestyle='dashed')
    axs[i].text(0.01, axs[i].get_ylim()[1]*0.8, f"Mean: {np.mean(errors[i]):.2f}", fontsize=9)
    axs[i].set_title(f"{labels[i]} error histogram", fontsize=10)
    axs[i].set_xlim(-0.2, 0.2)

axs[3].axis('off')  # Optional 4th plot slot

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "error_histograms_stacked.png"))
plt.close()


# ========== Stitched Map ==========
if len(stitched_points) > 0:
    # full_map = np.vstack(stitched_points)
    

    # Stack all points
    full_map = np.vstack(stitched_points)

    # Convert to Open3D PointCloud
    pc = o3d.geometry.PointCloud()
    # pc.points = o3d.utility.Vector3dVector(full_map)
    full_map_3d = np.hstack([full_map, np.zeros((full_map.shape[0], 1))])
    pc.points = o3d.utility.Vector3dVector(full_map_3d)


    # Apply voxel downsampling
    # Step 1: Voxel downsampling
    pc_down = pc.voxel_down_sample(voxel_size=0.03)

    # Step 2: Statistical outlier removal
    pc_clean, ind = pc_down.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    # Step 3: Convert back to NumPy
    full_map_filtered = np.asarray(pc_clean.points)

    np.savetxt(os.path.join(out_dir, "stitched_map.csv"), full_map_filtered, delimiter=",", header="x,y", comments="")

    plt.figure(dpi=200)
    plt.scatter(full_map_filtered[:, 0], full_map_filtered[:, 1], s=1, color="black", label="Map Points")
    plt.plot(slam_pose_x, slam_pose_y, color="blue", linewidth=1, label="SLAM Trajectory")
    plt.legend()

    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.title("Global Stitched Scan Map with Trajectory")

    plt.axis("equal")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "global_map.png"))
    plt.close()
