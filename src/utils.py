import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# --- MediaPipe Skeleton Definitions ---
# This defines the "bones" to be drawn for visualization.
# These are the connections for the MediaPipe Holistic (33 keypoints) solution.
MEDIAPIPE_SKELETON_CONNECTIONS = []

# --- Keypoint Indices ---
# For the normalization function
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12


def normalize_skeleton(sequence):
    """
    Applies rigorous skeleton normalization to a sequence to make it
    invariant to position, orientation, and size, as described in
    the project proposal.

    The sequence is (T, V, C) where:
    - T = number of frames
    - V = 33 (number of keypoints)
    - C = 4 (x, y, z, visibility)

    Normalization Steps:
    1. Position Invariance: Center the skeleton at the mid-hip point (origin)
       in every frame.
    2. Orientation Invariance: Rotate the skeleton in the XZ plane (ground plane)
       so the hip vector (left_hip to right_hip) is parallel to the X-axis
       in the first frame.
    3. Size Invariance: Scale the skeleton based on a fixed metric (torso length)
       from the first frame.
    """
    
    # Make a deep copy to avoid modifying the original data
    norm_seq = np.copy(sequence)
    
    # --- 1. Position Invariance (Centering) ---
    # Calculate mid-hip for every frame (T, 3)
    mid_hip_frames = (norm_seq[:, LEFT_HIP, :3] + norm_seq[:, RIGHT_HIP, :3]) / 2.0
    
    # Broadcast mid_hip_frames from (T, 3) to (T, 1, 3)
    # This allows subtraction from (T, 33, 3)
    origin = mid_hip_frames[:, np.newaxis, :]
    
    # Subtract the origin from all keypoints in all frames
    norm_seq[:, :, :3] -= origin
    
    # --- 2. Orientation Invariance (Rotating) ---
    # Get the hip vector from the *first frame* of the centered sequence
    left_hip_0 = norm_seq[0, LEFT_HIP, :3]
    right_hip_0 = norm_seq[0, RIGHT_HIP, :3]
    hip_vector = right_hip_0 - left_hip_0

    
    # Calculate angle on the XZ (ground) plane
    # We use (x, z) coordinates for this
    theta = np.arctan2(hip_vector[2], hip_vector[0]) # angle(z, x)
    
    # Rotation angle is -theta to align with X-axis
    c, s = np.cos(-theta), np.sin(-theta)
    
    # 2D Rotation matrix for the XZ plane
    # [x'] = [x*c - z*s]
    # [z'] = [x*s + z*c]
    
    # Get all x and z coordinates (T, 33)
    x_coords = norm_seq[:, :, 0].copy()
    z_coords = norm_seq[:, :, 2].copy()
    
    norm_seq[:, :, 0] = x_coords * c - z_coords * s
    norm_seq[:, :, 2] = x_coords * s + z_coords * c
    
    # --- 3. Size Invariance (Scaling) ---
    # Use torso length (mid-hip to mid-shoulder) of the first frame
    # Note: mid-hip is now at (0,0,0)
    mid_shoulder_0 = (norm_seq[0, LEFT_SHOULDER, :3] +
                  norm_seq[0, RIGHT_SHOULDER, :3]) / 2.0
    
    # Euclidean distance from origin (0,0,0) to mid-shoulder
    torso_length = np.linalg.norm(mid_shoulder_0)
    
    # Avoid division by zero if torso_length is 0
    if torso_length > 1e-6:
        norm_seq[:, :, :3] /= torso_length
    else:
        # This is a fallback in case of corrupted data
        print("Warning: Zero torso length detected in a sequence.")
        
    return norm_seq


def plot_skeleton_frame(frame, connections=None, ax=None):
    """
    Plots a single 3D skeleton frame (33, 4) using matplotlib.
    This is essential for debugging and EDA.
    
    Args:
        frame (np.array): A (33, 4) numpy array of (x, y, z, vis).
        connections (list, optional): A list of tuples defining the
                                      skeleton "bones". Uses
                                      MEDIAPIPE_SKELETON_CONNECTIONS if None.
        ax (matplotlib.axes.Axes, optional): A 3D axes to plot on. 
                                             If None, a new figure is created.
    """
    if ax is None:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        
    if connections is None:
        connections = MEDIAPIPE_SKELETON_CONNECTIONS
        
    # Get coordinates
    # We plot (x, z, y) to make Y the vertical axis
    x = frame[:, 0]
    y = frame[:, 1] # This is vertical height
    z = frame[:, 2] # This is depth
    
    # Plot the joints (nodes)
    ax.scatter(x, z, y, c='blue', s=10) # s=size
    
    # Plot the bones (edges)
    for (p1_idx, p2_idx) in connections:
        p1 = frame[p1_idx]
        p2 = frame[p2_idx]
        
        # Plot (x, z, y)
        ax.plot(
            [p1, p2], # X values
            [p1[1], p2[1]], # Z values (Depth)
            [p1[2], p2[2]], # Y values (Height)
            'r-' # 'r-' = red line
        )
        
    # --- Set up axes for better visualization ---
    
    # Set axis labels
    ax.set_xlabel('X (Width)')
    ax.set_ylabel('Z (Depth)')
    ax.set_zlabel('Y (Height)')
    
    # --- Create equal aspect ratio ---
    # This is crucial for 3D plots to not look skewed
    all_coords = frame[:, :3]
    max_range = np.array([
        all_coords[:, 0].max() - all_coords[:, 0].min(),
        all_coords[:, 1].max() - all_coords[:, 1].min(),
        all_coords[:, 2].max() - all_coords[:, 2].min()
    ]).max() / 2.0

    mid_x = (all_coords[:, 0].max() + all_coords[:, 0].min()) * 0.5
    mid_y = (all_coords[:, 1].max() + all_coords[:, 1].min()) * 0.5
    mid_z = (all_coords[:, 2].max() + all_coords[:, 2].min()) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_z - max_range, mid_z + max_range) # Y-axis is Z-coord
    ax.set_zlim(mid_y - max_range, mid_y + max_range) # Z-axis is Y-coord
    
    # Invert Z-axis (depth) to have the person face "out"
    ax.invert_yaxis()


# --- This makes the script testable ---
if __name__ == "__main__":
    """
    To run this test:
    1. Make sure you are in the root of your project directory.
    2. Run: python src/utils.py
    
    This will generate a random skeleton, normalize it, and plot it.
    """
    
    print("Testing utility functions...")
    
    # 1. Create a dummy sequence (T, V, C)
    # T=50 frames, V=33 keypoints, C=4 features
    test_sequence = np.random.rand(50, 33, 4)
    # Make it "un-normalized": shift it in space
    test_sequence[:, :, :3] += np.array([2.0, 1.0, -3.0])
    
    print(f"Original sequence shape: {test_sequence.shape}")
    print(f"Original 'x' mean: {test_sequence[:, :, 0].mean():.2f}")

    # 2. Test normalization
    norm_sequence = normalize_skeleton(test_sequence)
    
    print(f"Normalized sequence shape: {norm_sequence.shape}")
    # The mean of normalized data should be very close to 0
    print(f"Normalized 'x' mean: {norm_sequence[:, :, 0].mean():.2f}")
    
    # 3. Test plotting
    print("Plotting first normalized frame... (Close plot to exit)")
    
    # Get the first frame
    first_frame = norm_sequence[0]
    
    # Create plot
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    plot_skeleton_frame(first_frame, ax=ax)
    
    plt.title("Test Plot of Normalized Skeleton")
    plt.show()

    print("Test complete.")