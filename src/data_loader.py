import os
import numpy as np
from tqdm import tqdm


RAW_DATA_DIR = 'data/raw'

PROCESSED_DATA_DIR = 'data/processed'

# Classes and their integer labels
# 0 = Valid (correct squat)
# 1 = Invalid (incorrect squat)
CLASSES_MAP = {
    'Valid': 0,
    'Invalid': 1
}

# --- Main Processing Function ---

def process_raw_data():
    """
    Loads raw numpy frame data from the directory structure, processes it into sequences, 
    and saves the final dataset to the 'data/processed' directory.
    """
    print(f"Starting data processing from: {RAW_DATA_DIR}")
    
    # Create the output directory if it doesn't exist
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    # These lists will hold all sequences and their corresponding labels
    X_data = []
    y_labels = []

    try:
        # Loop 1: Iterate over 'Valid' and 'Invalid' folders
        for class_name, label in CLASSES_MAP.items():
            class_dir = os.path.join(RAW_DATA_DIR, class_name)
            
            if not os.path.isdir(class_dir):
                print(f"Warning: Class directory not found: {class_dir}. Skipping.")
                continue
            
            print(f"\nProcessing class: {class_name} (Label: {label})")
            
            # Get a sorted list of video folders (e.g., '0', '1', '2'...)
            video_folders = sorted(
                [d for d in os.listdir(class_dir) if os.path.isdir(os.path.join(class_dir, d))],
                key=int # Sort numerically
            )

            # Loop 2: Iterate over each video folder (e.g., '0', '1', '2'...)
            for video_folder_name in tqdm(video_folders, desc=f"Loading {class_name} videos"):
                video_dir = os.path.join(class_dir, video_folder_name)
                
                # This list will hold all frames for a single video
                video_frames = []
                
                # Get all.npy files in the video folder
                frame_files = [f for f in os.listdir(video_dir) if f.endswith('.npy')]
                
                # Sort frames numerically (e.g., '0.npy', '1.npy',... '10.npy')
                # Take the part *before* the '.' and convert that to an int.
                frame_files.sort(key=lambda f: int(f.split('.')[0]))
                
                # Loop 3: Load each frame.npy file
                for frame_file in frame_files:
                    frame_path = os.path.join(video_dir, frame_file)
                    try:
                        frame_data = np.load(frame_path)
                        # The data from MediaPipe has shape (33, 4) [1]
                        video_frames.append(frame_data)
                    except Exception as e:
                        print(f"Error loading frame {frame_path}: {e}")
                
                if not video_frames:
                    print(f"Warning: No frames found in {video_dir}. Skipping.")
                    continue

                # Stack all frames into a single sequence (num_frames, 33, 4)
                video_sequence = np.stack(video_frames, axis=0)
                
                # Add the complete video sequence and its label to our lists
                X_data.append(video_sequence)
                y_labels.append(label)

    except FileNotFoundError:
        print(f"Error: Raw data directory not found at '{RAW_DATA_DIR}'.")
        print("Please make sure your 'Valid' and 'Invalid' folders are inside 'data/raw/'.")
        return
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return

    # --- Save Processed Data ---
    
    if not X_data:
        print("Error: No data was processed. Output files will not be created.")
        return

    # Define output file paths
    X_save_path = os.path.join(PROCESSED_DATA_DIR, 'processed_data.npy')
    y_save_path = os.path.join(PROCESSED_DATA_DIR, 'processed_labels.npy')

    print(f"\nProcessing complete. Found {len(X_data)} total sequences.")

    try:
        # Save X_data (list of arrays) as a numpy file.
        # Use dtype=object because the sequences have different lengths.
        # This is expected and will be handled by padding in the notebook.
        np.save(X_save_path, np.array(X_data, dtype=object), allow_pickle=True)
        print(f"Successfully saved data sequences to: {X_save_path}")

        # Save y_labels as a standard numpy array
        np.save(y_save_path, np.array(y_labels, dtype=int))
        print(f"Successfully saved labels to: {y_save_path}")

    except Exception as e:
        print(f"Error saving processed data: {e}")


# --- This makes the script runnable from the command line ---
if __name__ == "__main__":
    """
    To run this script:
    1. Make sure you are in the root of your project directory.
    2. Make sure your data is in 'data/raw/Valid/' and 'data/raw/Invalid/'.
    3. Run: python src/data_loader.py
    """
    process_raw_data()