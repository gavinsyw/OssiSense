import cv2
import numpy as np
from pathlib import Path
import re
import argparse
import shutil

def check_and_cleanup_gt_images(data_path):
    """
    Check if GT images with the same prefix but different frequencies are identical.
    If they are, keep only one file per prefix and delete the others.
    """
    data_path = Path(data_path)
    
    # Check GT_Real and GT_Imaginary folders
    gt_folders = ["GT_Real", "GT_Imaginary"]
    redundant_found = False
    files_removed = 0
    
    for gt_folder in gt_folders:
        folder_path = data_path / gt_folder
        if not folder_path.exists():
            print(f"Warning: {folder_path} does not exist!")
            continue
        
        print(f"Processing {gt_folder}...")
        
        # Get all experiment folders
        exp_folders = [x for x in folder_path.glob('*') if x.is_dir()]
        
        for exp_folder in exp_folders:
            # Get all PNG files in this experiment folder
            png_files = list(exp_folder.glob('*.png'))
            
            # Group by prefix
            files_by_prefix = {}
            for file in png_files:
                prefix = re.sub(r'_freq\d+\.png$', '', file.name)
                if prefix not in files_by_prefix:
                    files_by_prefix[prefix] = []
                files_by_prefix[prefix].append(file)
            
            # Check if files with the same prefix are identical
            for prefix, files in files_by_prefix.items():
                if len(files) <= 1:
                    continue
                
                # Read the first image as reference
                first_img = cv2.imread(str(files[0]), cv2.IMREAD_GRAYSCALE)
                all_identical = True
                
                # Compare with all other images
                for file in files[1:]:
                    img = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
                    if not np.array_equal(first_img, img):
                        all_identical = False
                        print(f"Warning: Images with prefix {prefix} in {exp_folder} are not identical!")
                        break
                
                if all_identical:
                    redundant_found = True
                    # Keep only the first file (with the lowest frequency number)
                    files.sort(key=lambda x: int(re.search(r'freq(\d+)\.png$', x.name).group(1)))
                    keep_file = files[0]
                    
                    # Rename the file to remove the _freq1 suffix
                    new_filename = f"{prefix}.png"
                    new_filepath = keep_file.parent / new_filename
                    keep_file.rename(new_filepath)
                    
                    # Remove other files
                    for file in files[1:]:
                        print(f"Removing redundant file: {file}")
                        file.unlink()  # Use unlink() to delete the file
                        files_removed += 1
    
    if redundant_found:
        print(f"Cleanup complete. Removed {files_removed} redundant GT images.")
    else:
        print("No identical GT images found. No files were removed.")
        
    return redundant_found, files_removed

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean up redundant GT images")
    parser.add_argument("--data_path", required=True, help="Path to the dataset folder")
    parser.add_argument("--backup", action="store_true", help="Create backup of GT folders before cleanup")
    args = parser.parse_args()
    
    data_path = Path(args.data_path)
    
    # Create backup if requested
    if args.backup:
        print("Creating backup of GT folders...")
        for folder in ["GT_Real", "GT_Imaginary"]:
            src = data_path / folder
            if src.exists():
                dst = data_path / f"{folder}_backup"
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
                print(f"Created backup: {dst}")
    
    # Check and remove redundant files
    redundant_found, files_removed = check_and_cleanup_gt_images(data_path) 