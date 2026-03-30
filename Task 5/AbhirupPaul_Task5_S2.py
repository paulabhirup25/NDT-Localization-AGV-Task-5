# subtask2_ndt_optimization.py
# Task: Generate NDT Density Map and optimize pose using Newton's Optimization
# STANDALONE VERSION - No dependencies on subtask1

import numpy as np
import cv2
import math
from scipy import optimize
from scipy.ndimage import gaussian_filter
from dataclasses import dataclass
from typing import List, Tuple
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

@dataclass
class OdomData:
    timestamp: float
    x: float
    y: float
    theta: float
    raw_line: str

@dataclass
class LaserScan:
    timestamp: float
    angles: np.ndarray
    ranges: np.ndarray
    # Removed 'line' field to match initialization

class DatasetParser:
    """Parse the robot dataset file"""
    
    def __init__(self, filename: str = 'dataset.txt'):
        self.filename = filename
        
    def parse_dataset(self) -> Tuple[List[OdomData], List[LaserScan]]:
        """Parse odometry and laser scan data from file"""
        odom_data = []
        laser_scans = []
        
        with open(self.filename, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                # Parse ODOM lines
                if line.startswith('ODOM'):
                    parts = line.split()
                    if len(parts) >= 9:
                        try:
                            x = float(parts[1])
                            y = float(parts[2])
                            theta = float(parts[3])
                            timestamp = float(parts[7])
                            odom_data.append(OdomData(timestamp, x, y, theta, line))
                        except (ValueError, IndexError) as e:
                            continue
                
                # Parse FLASER lines (laser scans)
                elif line.startswith('FLASER'):
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            num_beams = int(parts[1])
                            ranges = np.array([float(x) for x in parts[2:2+num_beams]])
                            
                            # Extract timestamp from line if available
                            timestamp = 0.0
                            for part in parts:
                                if '_' in part:
                                    try:
                                        timestamp = float(part.split('_')[-1])
                                        break
                                    except:
                                        pass
                            
                            # Create angles for 180 degree scan (-90 to +90 degrees)
                            angles = np.linspace(-np.pi/2, np.pi/2, num_beams)
                            laser_scans.append(LaserScan(timestamp, angles, ranges))
                        except (ValueError, IndexError) as e:
                            continue
        
        return odom_data, laser_scans

class NDTMap:
    """Normal Distributions Transform Map"""
    
    def __init__(self, cell_size: float = 1.0, min_points: int = 3):
        self.cell_size = cell_size
        self.min_points = min_points
        self.cells = {}  # Dict: (cell_x, cell_y) -> {mean, cov, count}
        self.map_bounds = None
    
    def build_from_points(self, points: np.ndarray):
        """Build NDT map from point cloud"""
        if len(points) == 0:
            return
        
        # Calculate map bounds
        self.map_bounds = {
            'min_x': np.min(points[:, 0]),
            'max_x': np.max(points[:, 0]),
            'min_y': np.min(points[:, 1]),
            'max_y': np.max(points[:, 1])
        }
        
        # Assign points to cells
        for x, y in points:
            cell_x = int(x / self.cell_size)
            cell_y = int(y / self.cell_size)
            cell_key = (cell_x, cell_y)
            
            if cell_key not in self.cells:
                self.cells[cell_key] = {
                    'points': [],
                    'mean': np.array([0.0, 0.0]),
                    'cov': np.eye(2),
                    'count': 0
                }
            
            self.cells[cell_key]['points'].append([x, y])
            self.cells[cell_key]['count'] += 1
        
        # Calculate mean and covariance for each cell
        for cell_key, cell_data in self.cells.items():
            if cell_data['count'] >= self.min_points:
                points_array = np.array(cell_data['points'])
                cell_data['mean'] = np.mean(points_array, axis=0)
                
                # Calculate covariance
                if len(points_array) > 1:
                    cov = np.cov(points_array.T)
                    # Ensure positive definiteness
                    cov = cov + 0.01 * np.eye(2)
                    cell_data['cov'] = cov
                else:
                    cell_data['cov'] = 0.1 * np.eye(2)
    
    def get_probability(self, x: float, y: float) -> float:
        """Get probability density at point (x, y)"""
        cell_x = int(x / self.cell_size)
        cell_y = int(y / self.cell_size)
        cell_key = (cell_x, cell_y)
        
        if cell_key not in self.cells:
            return 0.01  # Small probability for empty cells
        
        cell_data = self.cells[cell_key]
        
        if cell_data['count'] < self.min_points:
            return 0.01
        
        # Calculate Mahalanobis distance
        point = np.array([x, y])
        diff = point - cell_data['mean']
        
        try:
            cov_inv = np.linalg.inv(cell_data['cov'])
            mahal_dist = diff @ cov_inv @ diff
            prob = np.exp(-0.5 * mahal_dist)
            return prob
        except:
            return 0.01
    
    def visualize_ndt_map(self, title: str = "NDT Map"):
        """Visualize the NDT map"""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Draw cell ellipses
        for cell_key, cell_data in self.cells.items():
            if cell_data['count'] >= self.min_points:
                mean = cell_data['mean']
                cov = cell_data['cov']
                
                # Calculate ellipse parameters
                eigenvalues, eigenvectors = np.linalg.eigh(cov)
                angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
                
                # Draw ellipse
                ellipse = Ellipse(mean, 
                                 2 * np.sqrt(eigenvalues[0]) * 2,
                                 2 * np.sqrt(eigenvalues[1]) * 2,
                                 angle=angle,
                                 alpha=0.3,
                                 color='green')
                ax.add_patch(ellipse)
                
                # Draw mean point
                ax.plot(mean[0], mean[1], 'r.', markersize=5)
        
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        plt.savefig('subtask2_ndt_map.png', dpi=150, bbox_inches='tight')
        plt.show()

class NDTOptimizer:
    """Optimize pose using NDT and Newton's Method"""
    
    def __init__(self, ndt_map: NDTMap, max_iterations: int = 50, 
                 tolerance: float = 1e-6):
        self.ndt_map = ndt_map
        self.max_iterations = max_iterations
        self.tolerance = tolerance
    
    def transform_scan(self, scan: LaserScan, pose: Tuple[float, float, float]) -> np.ndarray:
        """Transform laser scan points to world coordinates"""
        x, y, theta = pose
        points = []
        
        for angle, r in zip(scan.angles, scan.ranges):
            if 0 < r < 50:  # Filter outliers
                # Point in robot frame
                px_robot = r * np.cos(angle)
                py_robot = r * np.sin(angle)
                
                # Transform to world frame
                px_world = x + px_robot * np.cos(theta) - py_robot * np.sin(theta)
                py_world = y + px_robot * np.sin(theta) + py_robot * np.cos(theta)
                
                points.append([px_world, py_world])
        
        return np.array(points) if points else np.array([]).reshape(0, 2)
    
    def score_function(self, pose: Tuple[float, float, float], 
                       scan: LaserScan) -> float:
        """
        Calculate NDT score (negative log-likelihood)
        Lower score = better match
        """
        points = self.transform_scan(scan, pose)
        
        if len(points) == 0:
            return 1e10
        
        score = 0.0
        for px, py in points:
            prob = self.ndt_map.get_probability(px, py)
            score -= np.log(prob + 1e-10)
        
        return score
    
    def score_gradient(self, pose: Tuple[float, float, float], 
                       scan: LaserScan) -> np.ndarray:
        """Calculate gradient of score function"""
        x, y, theta = pose
        points = self.transform_scan(scan, pose)
        
        if len(points) == 0:
            return np.array([0.0, 0.0, 0.0])
        
        grad = np.array([0.0, 0.0, 0.0])
        epsilon = 1e-5
        
        # Numerical gradient
        for i in range(3):
            pose_plus = list(pose)
            pose_plus[i] += epsilon
            score_plus = self.score_function(tuple(pose_plus), scan)
            
            pose_minus = list(pose)
            pose_minus[i] -= epsilon
            score_minus = self.score_function(tuple(pose_minus), scan)
            
            grad[i] = (score_plus - score_minus) / (2 * epsilon)
        
        return grad
    
    def optimize_pose_newton(self, initial_pose: Tuple[float, float, float],
                             scan: LaserScan) -> Tuple[float, float, float]:
        """
        Optimize pose using Newton's Method
        Modified gradient descent with Hessian approximation
        """
        pose = np.array(initial_pose, dtype=float)
        
        for iteration in range(self.max_iterations):
            # Calculate score and gradient
            score = self.score_function(tuple(pose), scan)
            gradient = self.score_gradient(tuple(pose), scan)
            
            # Check convergence
            if np.linalg.norm(gradient) < self.tolerance:
                break
            
            # Approximate Hessian (diagonal for simplicity)
            hessian_diag = np.array([1.0, 1.0, 0.1])  # Different scales for x, y, theta
            
            # Newton step
            step = -gradient / hessian_diag
            
            # Line search
            step_size = 1.0
            new_pose = pose + step_size * step
            new_score = self.score_function(tuple(new_pose), scan)
            
            # Reduce step size if score doesn't improve
            while new_score > score and step_size > 1e-6:
                step_size *= 0.5
                new_pose = pose + step_size * step
                new_score = self.score_function(tuple(new_pose), scan)
            
            pose = new_pose
            
            # Normalize angle
            while pose[2] > np.pi:
                pose[2] -= 2 * np.pi
            while pose[2] < -np.pi:
                pose[2] += 2 * np.pi
        
        return tuple(pose)

class NDTLocalizer:
    """Complete NDT Localization System"""
    
    def __init__(self, cell_size: float = 1.0):
        self.ndt_map = NDTMap(cell_size=cell_size)
        self.optimizer = NDTOptimizer(self.ndt_map)
        self.corrected_poses = []
    
    def build_map_from_scans(self, laser_scans: List[LaserScan],
                             odom_data: List[OdomData]) -> None:
        """Build NDT map from all laser scans"""
        all_points = []
        
        for i, scan in enumerate(laser_scans):
            if i < len(odom_data):
                pose = (odom_data[i].x, odom_data[i].y, odom_data[i].theta)
                points = self.optimizer.transform_scan(scan, pose)
                all_points.append(points)
        
        if all_points:
            all_points = np.vstack(all_points)
            self.ndt_map.build_from_points(all_points)
            print(f"  ✓ NDT Map built with {len(self.ndt_map.cells)} cells")
    
    def localize(self, odom_data: List[OdomData],
                 laser_scans: List[LaserScan]) -> List[Tuple[float, float, float]]:
        """Perform NDT localization on all poses"""
        if not odom_data or not laser_scans:
            return []
        
        self.corrected_poses = []
        
        # Start with first pose
        current_pose = (odom_data[0].x, odom_data[0].y, odom_data[0].theta)
        self.corrected_poses.append(current_pose)
        
        scan_idx = 0
        
        for i in range(1, len(odom_data)):
            prev_odom = odom_data[i-1]
            curr_odom = odom_data[i]
            
            # Predict pose from odometry
            delta_x = curr_odom.x - prev_odom.x
            delta_y = curr_odom.y - prev_odom.y
            delta_theta = curr_odom.theta - prev_odom.theta
            
            # Normalize angle
            while delta_theta > np.pi:
                delta_theta -= 2 * np.pi
            while delta_theta < -np.pi:
                delta_theta += 2 * np.pi
            
            predicted_pose = (
                current_pose[0] + delta_x,
                current_pose[1] + delta_y,
                current_pose[2] + delta_theta
            )
            
            # Find corresponding laser scan
            while scan_idx < len(laser_scans) - 1 and \
                  laser_scans[scan_idx].timestamp < curr_odom.timestamp:
                scan_idx += 1
            
            # Optimize pose using NDT
            if scan_idx < len(laser_scans):
                optimized_pose = self.optimizer.optimize_pose_newton(
                    predicted_pose, laser_scans[scan_idx]
                )
                current_pose = optimized_pose
            else:
                current_pose = predicted_pose
            
            self.corrected_poses.append(current_pose)
        
        return self.corrected_poses
    
    def save_corrected_data(self, odom_data: List[OdomData],
                           output_file: str = 'corrected_odometry_subtask2.txt'):
        """Save NDT-corrected odometry data"""
        with open(output_file, 'w') as f:
            for i, (odom, pose) in enumerate(zip(odom_data, self.corrected_poses)):
                f.write(f"ODOM {pose[0]:.6f} {pose[1]:.6f} {pose[2]:.6f} "
                       f"0.000000 0.000000 0.000000 {odom.timestamp:.6f} "
                       f"nohost {odom.raw_line.split()[-1] if len(odom.raw_line.split()) > 8 else '0.000000'}\n")
        print(f"  ✓ Corrected data saved to: {output_file}")
    
    def visualize_results(self, odom_data: List[OdomData]):
        """Visualize NDT localization results"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Plot 1: Trajectory comparison
        ax1 = axes[0, 0]
        original_x = [o.x for o in odom_data]
        original_y = [o.y for o in odom_data]
        corrected_x = [p[0] for p in self.corrected_poses]
        corrected_y = [p[1] for p in self.corrected_poses]
        
        ax1.plot(original_x, original_y, 'r--', label='Original Odometry', alpha=0.5)
        ax1.plot(corrected_x, corrected_y, 'g-', label='NDT Corrected', linewidth=2)
        ax1.scatter([original_x[0]], [original_y[0]], c='blue', s=100, 
                   label='Start', zorder=5)
        ax1.scatter([original_x[-1]], [original_y[-1]], c='red', s=100, 
                   label='End', zorder=5)
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_title('Trajectory Comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')
        
        # Plot 2: Position error over time
        ax2 = axes[0, 1]
        position_errors = []
        for i in range(len(odom_data)):
            dx = odom_data[i].x - self.corrected_poses[i][0]
            dy = odom_data[i].y - self.corrected_poses[i][1]
            position_errors.append(np.sqrt(dx**2 + dy**2))
        
        ax2.plot(range(len(position_errors)), position_errors, 'b-', linewidth=2)
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Position Error (m)')
        ax2.set_title('Position Error Over Time')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Orientation error over time
        ax3 = axes[1, 0]
        orientation_errors = []
        for i in range(len(odom_data)):
            error = odom_data[i].theta - self.corrected_poses[i][2]
            while error > np.pi:
                error -= 2 * np.pi
            while error < -np.pi:
                error += 2 * np.pi
            orientation_errors.append(np.degrees(abs(error)))
        
        ax3.plot(range(len(orientation_errors)), orientation_errors, 'm-', linewidth=2)
        ax3.set_xlabel('Time Step')
        ax3.set_ylabel('Orientation Error (deg)')
        ax3.set_title('Orientation Error Over Time')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('subtask2_localization_results.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        # Visualize NDT map
        self.ndt_map.visualize_ndt_map("NDT Density Map - Subtask 2")

def main():
    print("\n" + "=" * 60)
    print("SUBTASK 2: NDT Density Map and Pose Optimization")
    print("=" * 60 + "\n")
    
    # Initialize components
    parser = DatasetParser('dataset.txt')
    ndt_localizer = NDTLocalizer(cell_size=1.0)
    
    # Parse dataset
    print("Parsing dataset.txt...")
    odom_data, laser_scans = parser.parse_dataset()
    print(f"  ✓ Loaded {len(odom_data)} odometry readings")
    print(f"  ✓ Loaded {len(laser_scans)} laser scans\n")
    
    # Print starting point
    if odom_data:
        print("=" * 60)
        print("STARTING POINT OF THE ROBOT")
        print("=" * 60)
        print(f"  X (meters):     {odom_data[0].x:.6f}")
        print(f"  Y (meters):     {odom_data[0].y:.6f}")
        print(f"  Theta (rad):    {odom_data[0].theta:.6f}")
        print(f"  Theta (deg):    {np.degrees(odom_data[0].theta):.2f}")
        print(f"  Timestamp:      {odom_data[0].timestamp:.2f}")
        print("=" * 60 + "\n")
    
    # Build NDT map
    print("Building NDT Density Map...")
    ndt_localizer.build_map_from_scans(laser_scans, odom_data)
    print(f"  ✓ Map bounds: {ndt_localizer.ndt_map.map_bounds}\n")
    
    # Perform NDT localization with optimization
    print("Performing NDT Pose Optimization (Newton's Method)...")
    corrected_poses = ndt_localizer.localize(odom_data, laser_scans)
    print(f"  ✓ Optimized {len(corrected_poses)} poses\n")
    
    # Save corrected data
    print("Saving corrected odometry data...")
    ndt_localizer.save_corrected_data(odom_data)
    
    # Visualize results
    print("Generating visualizations...")
    ndt_localizer.visualize_results(odom_data)
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUBTASK 2 SUMMARY")
    print("=" * 60)
    if corrected_poses:
        print(f"  Starting Position: ({odom_data[0].x:.4f}, {odom_data[0].y:.4f})")
        print(f"  Final Position:    ({corrected_poses[-1][0]:.4f}, {corrected_poses[-1][1]:.4f})")
        print(f"  Total Poses:       {len(corrected_poses)}")
        print(f"  NDT Cells:         {len(ndt_localizer.ndt_map.cells)}")
        print(f"  Cell Size:         {ndt_localizer.ndt_map.cell_size}m")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()