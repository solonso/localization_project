import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, MultiPoint
from shapely.plotting import plot_polygon

def pointcloud_to_polygon(points_np):
    """
    Converts 2D numpy point cloud (N, 2) to a shapely Polygon using convex hull.
    """
    multipoint = MultiPoint(points_np)
    polygon = multipoint.convex_hull  # This will return a Polygon or LineString
    if not isinstance(polygon, Polygon):
        polygon = polygon.buffer(1e-3)  # Convert LineString to small area polygon if degenerate
    return polygon

def plot_pointcloud_with_polygon(points_np, polygon, save_path="pointcloud_polygon.png"):
    """
    Plots the 2D point cloud and its polygon (convex hull).
    """
    fig, ax = plt.subplots()
    ax.set_aspect("equal")
    ax.plot(points_np[:, 0], points_np[:, 1], 'bo', label="Point Cloud")
    
    x, y = polygon.exterior.xy
    ax.plot(x, y, 'r-', linewidth=2, label="Convex Hull Polygon")
    
    ax.legend()
    plt.title("2D Point Cloud and Convex Hull Polygon")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Plot saved to {save_path}")

# Example usage
if __name__ == "__main__":
    # Generate random 2D points
    np.random.seed(0)
    points = np.random.rand(30, 2) * 10  # 30 points in 2D within [0,10)

    polygon = pointcloud_to_polygon(points)
    plot_pointcloud_with_polygon(points, polygon)
