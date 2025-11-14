import pickle
import os
import shutil

def extract_test_scene_images(pickle_path, target_dir):
    # Load the pickle file
    with open(pickle_path, 'rb') as f:
        data = pickle.load(f)
    
    # Extract image paths
    image_paths = data['image_paths']
    
    # Filter scene images
    scene_image_paths = [path for path in image_paths if "Total_crop" in path]
    
    print(f"Total test images: {len(image_paths)}")
    print(f"Scene images in test set: {len(scene_image_paths)}")
    
    # Create the target directory if it doesn't exist
    os.makedirs(target_dir, exist_ok=True)
    
    # Copy scene images to the target directory
    copied_count = 0
    failed_count = 0
    
    # New base path for source images
    base_source_path = "/home/miruware/storage3/ieoo0321/PoliceLab_Data/Total_crop"
    
    for img_path in scene_image_paths:
        # Create full source path using the new base directory
        filename = os.path.basename(img_path)
        full_source_path = os.path.join(base_source_path, filename)
        target_path = os.path.join(target_dir, filename)
        
        try:
            # Copy the file if it exists
            if os.path.exists(full_source_path):
                shutil.copy2(full_source_path, target_path)
                copied_count += 1
                if copied_count % 50 == 0:
                    print(f"Copied {copied_count} images...")
            else:
                failed_count += 1
                if failed_count <= 5:
                    print(f"Warning: Could not find source image: {full_source_path}")
                elif failed_count == 6:
                    print("Too many errors, suppressing further messages...")
        except Exception as e:
            print(f"Error copying {img_path}: {e}")
    
    print(f"\nSummary: Successfully copied {copied_count} test scene images to {target_dir}")
    print(f"Failed to copy {failed_count} images")
    
    return scene_image_paths

if __name__ == "__main__":
    # Path to the test pickle file
    pickle_path = "./data/GLDv2-clean-test-base.pkl"
    
    # Path to the target directory for scene images
    target_dir = "./testdata_c"
    
    extract_test_scene_images(pickle_path, target_dir)