import pickle
import numpy as np
import os
from collections import defaultdict

def split_pickle_dataset(pickle_path, output_dir):
    """
    Split pickle dataset maintaining original structure
    - First scene image of each class goes to train
    - Remaining scene images are split 8:1:1 randomly
    - Maintains exact original order and structure
    """
    
    # Load original pickle file
    with open(pickle_path, 'rb') as f:
        data = pickle.load(f)
    
    # Extract data
    image_paths = data['image_paths']
    file_ids = data['file_ids']
    labels = data['labels']
    total_class = data['total_class']
    
    print(f"Total images: {len(image_paths)}")
    print(f"Total classes: {total_class}")
    
    # Find scene and registration image indices
    scene_indices = [i for i, path in enumerate(image_paths) if "Total_crop" in path]
    registration_indices = [i for i, path in enumerate(image_paths) if "registration" in path]
    
    print(f"Scene images: {len(scene_indices)}")
    print(f"Registration images: {len(registration_indices)}")
    
    # Group scene images by class (label)
    class_to_scenes = defaultdict(list)
    for i in scene_indices:
        label = labels[i]
        class_to_scenes[label].append(i)
    
    # Set seed for reproducibility
    np.random.seed(42)
    
    # Get first scene image for each class (goes to train)
    first_scene_indices = []
    for class_label in sorted(class_to_scenes.keys()):
        scenes = class_to_scenes[class_label]
        if scenes:  # Check if class has scene images
            # Sort scenes to ensure deterministic selection
            sorted_scenes = sorted(scenes)
            first_scene_indices.append(sorted_scenes[0])
    
    print(f"First scenes (going to train): {len(first_scene_indices)}")
    
    # Get remaining scene images
    remaining_scenes = [idx for idx in scene_indices if idx not in first_scene_indices]
    print(f"Remaining scenes to split: {len(remaining_scenes)}")
    
    # Shuffle remaining scenes for random split
    np.random.shuffle(remaining_scenes)
    
    # Split remaining scenes 8:1:1
    total_remaining = len(remaining_scenes)
    val_count = round(0.1 * total_remaining)
    test_count = round(0.1 * total_remaining)
    train_count = total_remaining - val_count - test_count
    
    # Create scene assignment sets
    train_scene_set = set(first_scene_indices + remaining_scenes[:train_count])
    val_scene_set = set(remaining_scenes[train_count:train_count + val_count])
    test_scene_set = set(remaining_scenes[train_count + val_count:])
    
    print(f"Train scenes: {len(train_scene_set)}")
    print(f"Val scenes: {len(val_scene_set)}")
    print(f"Test scenes: {len(test_scene_set)}")
    
    # Verify no overlap between sets
    assert len(train_scene_set.intersection(val_scene_set)) == 0
    assert len(train_scene_set.intersection(test_scene_set)) == 0
    assert len(val_scene_set.intersection(test_scene_set)) == 0
    print("Overlap check passed!")
    
    # Create datasets by going through original order and filtering
    def create_dataset_maintaining_order(scene_set_to_include):
        dataset_indices = []
        
        for i in range(len(image_paths)):
            path = image_paths[i]
            
            if "Total_crop" in path:  # Scene image
                if i in scene_set_to_include:
                    dataset_indices.append(i)
            else:  # Registration image
                # Include registration image if its class has any scene image in this set
                reg_label = labels[i]
                class_scenes = class_to_scenes[reg_label]
                if any(scene_idx in scene_set_to_include for scene_idx in class_scenes):
                    dataset_indices.append(i)
        
        return dataset_indices
    
    train_indices = create_dataset_maintaining_order(train_scene_set)
    val_indices = create_dataset_maintaining_order(val_scene_set)
    test_indices = create_dataset_maintaining_order(test_scene_set)
    
    # Create dataset dictionaries
    train_data = {
        'total_class': total_class,
        'image_paths': [image_paths[i] for i in train_indices],
        'file_ids': [file_ids[i] for i in train_indices],
        'labels': [labels[i] for i in train_indices]
    }
    
    val_data = {
        'total_class': total_class,
        'image_paths': [image_paths[i] for i in val_indices],
        'file_ids': [file_ids[i] for i in val_indices],
        'labels': [labels[i] for i in val_indices]
    }
    
    test_data = {
        'total_class': total_class,
        'image_paths': [image_paths[i] for i in test_indices],
        'file_ids': [file_ids[i] for i in test_indices],
        'labels': [labels[i] for i in test_indices]
    }
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save datasets
    train_path = os.path.join(output_dir, 'GLDv2-clean-train-split.pkl')
    val_path = os.path.join(output_dir, 'GLDv2-clean-val-split.pkl')
    test_path = os.path.join(output_dir, 'GLDv2-clean-test-split.pkl')
    
    with open(train_path, 'wb') as f:
        pickle.dump(train_data, f)
    
    with open(val_path, 'wb') as f:
        pickle.dump(val_data, f)
    
    with open(test_path, 'wb') as f:
        pickle.dump(test_data, f)
    
    # Print final statistics
    print("\n=== Dataset Split Complete ===")
    print(f"Train dataset: {len(train_data['image_paths'])} total images")
    print(f"Val dataset: {len(val_data['image_paths'])} total images")
    print(f"Test dataset: {len(test_data['image_paths'])} total images")
    
    # Count scene vs registration in each set
    train_scenes = sum(1 for path in train_data['image_paths'] if "Total_crop" in path)
    train_regs = sum(1 for path in train_data['image_paths'] if "registration" in path)
    val_scenes = sum(1 for path in val_data['image_paths'] if "Total_crop" in path)
    val_regs = sum(1 for path in val_data['image_paths'] if "registration" in path)
    test_scenes = sum(1 for path in test_data['image_paths'] if "Total_crop" in path)
    test_regs = sum(1 for path in test_data['image_paths'] if "registration" in path)
    
    print(f"\nDetailed breakdown:")
    print(f"Train: {train_scenes} scenes + {train_regs} registrations")
    print(f"Val: {val_scenes} scenes + {val_regs} registrations")
    print(f"Test: {test_scenes} scenes + {test_regs} registrations")
    
    # Count unique classes in each set
    train_classes = len(set([labels[i] for i in train_indices if "Total_crop" in image_paths[i]]))
    val_classes = len(set([labels[i] for i in val_indices if "Total_crop" in image_paths[i]]))
    test_classes = len(set([labels[i] for i in test_indices if "Total_crop" in image_paths[i]]))
    
    print(f"\nUnique classes:")
    print(f"Train: {train_classes} classes")
    print(f"Val: {val_classes} classes")
    print(f"Test: {test_classes} classes")
    
    # Verify structure by showing first few items of each set
    print(f"\nTrain set structure (first 10 items):")
    for i in range(min(10, len(train_data['image_paths']))):
        path = train_data['image_paths'][i]
        img_type = "S" if "Total_crop" in path else "R"
        label = train_data['labels'][i]
        print(f"  {i+1:2d}. {img_type} | L{label}")
    
    print(f"\nVal set structure (first 10 items):")
    for i in range(min(10, len(val_data['image_paths']))):
        path = val_data['image_paths'][i]
        img_type = "S" if "Total_crop" in path else "R"
        label = val_data['labels'][i]
        print(f"  {i+1:2d}. {img_type} | L{label}")
    
    print(f"\nFiles saved:")
    print(f"Train: {train_path}")
    print(f"Val: {val_path}")
    print(f"Test: {test_path}")

if __name__ == "__main__":
    # Set your paths
    pickle_file_path = "./data/GLDv2-clean-train-split_0.pkl"  # Your original pickle file
    output_directory = "./data"  # Output directory
    
    split_pickle_dataset(pickle_file_path, output_directory)