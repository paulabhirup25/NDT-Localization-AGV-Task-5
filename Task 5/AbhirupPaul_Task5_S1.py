# subtask1_parse_and_localize.py
# Task: Parse dataset and localize agent on map

import numpy as np
import cv2
import math
from dataclasses import dataclass
from typing import List, Tuple
import matplotlib.pyplot as plt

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
    raw_line: str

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
                            laser_scans.append(LaserScan(timestamp, angles, ranges, line))
                        except (ValueError, IndexError) as e:
                            continue
        
        return odom_data, laser_scans
    
    def print_starting_point(self, odom_data: List[OdomData]):
        """Print the starting position of the robot"""
        if odom_data:
            print("=" * 60)
            print("STARTING POINT OF THE ROBOT")
            print("=" * 60)
            print(f"  X (meters):     {odom_data[0].x:.6f}")
            print(f"  Y (meters):     {odom_data[0].y:.6f}")
            print(f"  Theta (rad):    {odom_data[0].theta:.6f}")
            print(f"  Theta (deg):    {np.degrees(odom_data[0].theta):.2f}")
            print(f"  Timestamp:      {odom_data[0].timestamp:.2f}")
            print("=" * 60)
            return (odom_data[0].x, odom_data[0].y, odom_data[0].theta)
        return None

class MapProcessor:
    """Process the map image for localization"""
    
    def __init__(self, map_image_path: str = 'map.png'):
        self.map_image_path = map_image_path
        self.binary_map = None
        self.map_origin = None
        self.resolution = 1.0  # meters per pixel (adjust based on your map)
    
    def load_and_process_map(self) -> np.ndarray:
        """Load map and replace green pixels with white (as instructed)"""
        try:
            map_img = cv2.imread(self.map_image_path)
            if map_img is None:
                print("Warning: Map image not found. Creating placeholder map.")
                return self._create_placeholder_map()
            
            # Replace green pixels with white
            # Green in BGR is approximately (0, 255, 0)
            lower_green = np.array([0, 200, 0])
            upper_green = np.array([100, 255, 100])
            mask = cv2.inRange(map_img, lower_green, upper_green)
            map_img[mask > 0] = [255, 255, 255]
            
            # Convert to grayscale
            gray = cv2.cvtColor(map_img, cv2.COLOR_BGR2GRAY)
            
            # Create binary map (obstacles = 1, free space = 0)
            _, binary_map = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            binary_map[binary_map > 0] = 1
            
            self.binary_map = binary_map
            return binary_map
            
        except Exception as e:
            print(f"Error loading map: {e}")
            return self._create_placeholder_map()
    
    def _create_placeholder_map(self) -> np.ndarray:
        """Create a placeholder map if image not available"""
        # Create a simple grid map based on data bounds
        map_size = 1000
        binary_map = np.zeros((map_size, map_size))
        
        # Add some walls (placeholder)
        binary_map[100:150, :] = 1
        binary_map[:, 100:150] = 1
        binary_map[850:900, :] = 1
        binary_map[:, 850:900] = 1
        binary_map[450:550, 450:550] = 1  # Center obstacle
        
        self.binary_map = binary_map
        return binary_map
    
    def get_map_coordinates(self, world_x: float, world_y: float) -> Tuple[int, int]:
        """Convert world coordinates to map pixel coordinates"""
        if self.binary_map is None:
            return (0, 0)
        
        # Adjust based on your map's coordinate system
        map_x = int((world_x + 50) / self.resolution)
        map_y = int((world_y + 50) / self.resolution)
        
        # Clamp to map bounds
        map_x = max(0, min(map_x, self.binary_map.shape[1] - 1))
        map_y = max(0, min(map_y, self.binary_map.shape[0] - 1))
        
        return (map_x, map_y)

class SimpleLocalizer:
    """Simple localization using odometry and laser scans"""
    
    def __init__(self):
        self.current_pose = None
        self.corrected_poses = []
    
    def localize(self, odom_data: List[OdomData], 
                 laser_scans: List[LaserScan],
                 map_processor: MapProcessor) -> List[Tuple[float, float, float]]:
        """
        Perform basic localization
        Returns corrected poses for each odometry reading
        """
        if not odom_data:
            return []
        
        # Start with first odometry pose
        self.current_pose = (odom_data[0].x, odom_data[0].y, odom_data[0].theta)
        self.corrected_poses = [self.current_pose]
        
        scan_idx = 0
        
        for i in range(1, len(odom_data)):
            prev_odom = odom_data[i-1]
            curr_odom = odom_data[i]
            
            # Calculate odometry motion
            delta_x = curr_odom.x - prev_odom.x
            delta_y = curr_odom.y - prev_odom.y
            delta_theta = curr_odom.theta - prev_odom.theta
            
            # Normalize angle
            while delta_theta > np.pi:
                delta_theta -= 2 * np.pi
            while delta_theta < -np.pi:
                delta_theta += 2 * np.pi
            
            # Predict new pose from odometry
            predicted_pose = (
                self.current_pose[0] + delta_x,
                self.current_pose[1] + delta_y,
                self.current_pose[2] + delta_theta
            )
            
            # Find corresponding laser scan
            while scan_idx < len(laser_scans) - 1 and \
                  laser_scans[scan_idx].timestamp < curr_odom.timestamp:
                scan_idx += 1
            
            # For Subtask 1, we use odometry as baseline
            # (Subtask 2 will add NDT correction)
            self.current_pose = predicted_pose
            self.corrected_poses.append(self.current_pose)
        
        return self.corrected_poses
    
    def save_corrected_data(self, odom_data: List[OdomData], 
                           output_file: str = 'corrected_odometry_subtask1.txt'):
        """Save corrected odometry data to file"""
        with open(output_file, 'w') as f:
            for i, (odom, pose) in enumerate(zip(odom_data, self.corrected_poses)):
                f.write(f"ODOM {pose[0]:.6f} {pose[1]:.6f} {pose[2]:.6f} "
                       f"0.000000 0.000000 0.000000 {odom.timestamp:.6f} "
                       f"nohost {odom.raw_line.split()[-1] if len(odom.raw_line.split()) > 8 else '0.000000'}\n")
        print(f"Corrected data saved to: {output_file}")
    
    def visualize_trajectory(self, odom_data: List[OdomData], 
                            map_processor: MapProcessor = None):
        """Visualize original vs corrected trajectory"""
        plt.figure(figsize=(12, 10))
        
        # Plot map if available
        if map_processor and map_processor.binary_map is not None:
            plt.imshow(map_processor.binary_map, cmap='gray', alpha=0.3, 
                      extent=[-50, 50, -50, 50])
        
        # Original odometry
        original_x = [o.x for o in odom_data]
        original_y = [o.y for o in odom_data]
        
        # Corrected poses
        corrected_x = [p[0] for p in self.corrected_poses]
        corrected_y = [p[1] for p in self.corrected_poses]
        
        plt.plot(original_x, original_y, 'r--', label='Original Odometry', 
                alpha=0.5, linewidth=2)
        plt.plot(corrected_x, corrected_y, 'g-', label='Corrected Trajectory', 
                linewidth=2)
        
        # Mark start and end points
        plt.scatter([original_x[0]], [original_y[0]], c='blue', s=150, 
                   label=f'Start: ({original_x[0]:.2f}, {original_y[0]:.2f})', 
                   zorder=5, marker='o')
        plt.scatter([original_x[-1]], [original_y[-1]], c='red', s=150, 
                   label=f'End: ({original_x[-1]:.2f}, {original_y[-1]:.2f})', 
                   zorder=5, marker='x')
        
        plt.xlabel('X (meters)')
        plt.ylabel('Y (meters)')
        plt.title('Subtask 1: Robot Localization Trajectory')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.savefig('subtask1_trajectory.png', dpi=150, bbox_inches='tight')
        plt.show()

def main():
    print("\n" + "=" * 60)
    print("SUBTASK 1: Parse Dataset and Localize Agent")
    print("=" * 60 + "\n")
    
    # Initialize components
    parser = DatasetParser('dataset.txt')
    map_processor = MapProcessor('map.png')
    localizer = SimpleLocalizer()
    
    # Parse dataset
    print("Parsing dataset.txt...")
    odom_data, laser_scans = parser.parse_dataset()
    print(f"  ✓ Loaded {len(odom_data)} odometry readings")
    print(f"  ✓ Loaded {len(laser_scans)} laser scans\n")
    
    # Print starting point
    starting_point = parser.print_starting_point(odom_data)
    
    # Load and process map
    print("\nLoading and processing map...")
    binary_map = map_processor.load_and_process_map()
    print(f"  ✓ Map shape: {binary_map.shape}")
    print(f"  ✓ Resolution: {map_processor.resolution} m/pixel\n")
    
    # Perform localization
    print("Performing localization...")
    corrected_poses = localizer.localize(odom_data, laser_scans, map_processor)
    print(f"  ✓ Corrected {len(corrected_poses)} poses\n")
    
    # Save corrected data
    localizer.save_corrected_data(odom_data)
    
    # Visualize
    print("Generating visualization...")
    localizer.visualize_trajectory(odom_data, map_processor)
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUBTASK 1 SUMMARY")
    print("=" * 60)
    if corrected_poses:
        print(f"  Starting Position: ({odom_data[0].x:.4f}, {odom_data[0].y:.4f})")
        print(f"  Final Position:    ({corrected_poses[-1][0]:.4f}, {corrected_poses[-1][1]:.4f})")
        print(f"  Total Poses:       {len(corrected_poses)}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()