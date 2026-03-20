"""
Split data files into sub-folders based on the prefix ending with '+' or '-'.

Usage:
    python split_data.py <folder_path>                              # Split files into sub-folders
    python split_data.py <folder_path> --undo                       # Undo the split (flatten back)
    python split_data.py <folder_path> --generate-test <output>     # Generate test data structure
    
The folder should contain these subfolders:
    - GT_Real
    - GT_Imaginary
    - Recovered_Real
    - Recovered_Imaginary

Modes:
    Default mode:
        Files will be organized into sub-sub-folders based on the prefix that ends with
        '+' or '-' (e.g., "c1+_file.mat" -> "GT_Real/c1+/", "c12-_file.mat" -> "GT_Real/c12-/").
    
    Generate test mode (--generate-test):
        Creates a new folder structure where files are organized by prefix (without +/-).
        Each prefix becomes a sub-folder containing the four standard subfolders.
        Example: "s1+_file.mat" and "s1-_file.mat" -> "output/s1/GT_Real/"
        
        Output structure:
            output/
                s1/
                    GT_Real/
                    GT_Imaginary/
                    Recovered_Real/
                    Recovered_Imaginary/
                c2/
                    ...
"""

import os
import shutil
import argparse
from pathlib import Path


def extract_prefix(filename: str) -> str:
    """
    Extract the prefix from a filename that ends with '+' or '-'.
    
    Args:
        filename: The filename to extract prefix from.
        
    Returns:
        The prefix including the '+' or '-' character, or None if not found.
    """
    # Find the first occurrence of '+' or '-'
    plus_idx = filename.find('+')
    minus_idx = filename.find('-')
    
    # Get the earliest valid index
    if plus_idx == -1 and minus_idx == -1:
        return None
    elif plus_idx == -1:
        idx = minus_idx
    elif minus_idx == -1:
        idx = plus_idx
    else:
        idx = min(plus_idx, minus_idx)
    
    # Return prefix including the '+' or '-'
    return filename[:idx + 1]


def split_files_by_prefix(folder_path: str) -> None:
    """
    Split files in subfolders into sub-sub-folders based on filename prefix.
    The prefix is determined by the characters up to and including '+' or '-'.
    
    Args:
        folder_path: Path to the main folder containing the subfolders.
    """
    folder_path = Path(folder_path)
    
    # Define the expected subfolders
    subfolders = ["GT_Real", "GT_Imaginary", "Recovered_Real", "Recovered_Imaginary"]
    
    for subfolder_name in subfolders:
        subfolder_path = folder_path / subfolder_name
        
        if not subfolder_path.exists():
            print(f"Warning: Subfolder '{subfolder_name}' does not exist, skipping...")
            continue
        
        print(f"Processing subfolder: {subfolder_name}")
        
        # Get all files in the subfolder (not directories)
        files = [f for f in subfolder_path.iterdir() if f.is_file()]
        
        if not files:
            print(f"  No files found in '{subfolder_name}'")
            continue
        
        # Group files by their prefix (ending with '+' or '-')
        prefix_groups = {}
        skipped_files = []
        for file_path in files:
            filename = file_path.name
            prefix = extract_prefix(filename)
            
            if prefix is None:
                skipped_files.append(filename)
                continue
            
            if prefix not in prefix_groups:
                prefix_groups[prefix] = []
            prefix_groups[prefix].append(file_path)
        
        if skipped_files:
            print(f"  Warning: {len(skipped_files)} files without '+' or '-' prefix were skipped")
        
        # Create sub-sub-folders and move files
        for prefix, file_list in prefix_groups.items():
            # Create the sub-sub-folder
            sub_subfolder_path = subfolder_path / prefix
            sub_subfolder_path.mkdir(exist_ok=True)
            
            # Move files to the sub-sub-folder
            for file_path in file_list:
                dest_path = sub_subfolder_path / file_path.name
                shutil.move(str(file_path), str(dest_path))
            
            print(f"  Moved {len(file_list)} files to '{prefix}/'")
        
        print(f"  Created {len(prefix_groups)} sub-folders in '{subfolder_name}'")
    
    print("\nDone!")


def extract_prefix_base(filename: str) -> str:
    """
    Extract the base prefix from a filename (characters before '+' or '-').
    
    Args:
        filename: The filename to extract prefix from.
        
    Returns:
        The prefix excluding the '+' or '-' character, or None if not found.
    """
    # Find the first occurrence of '+' or '-'
    plus_idx = filename.find('+')
    minus_idx = filename.find('-')
    
    # Get the earliest valid index
    if plus_idx == -1 and minus_idx == -1:
        return None
    elif plus_idx == -1:
        idx = minus_idx
    elif minus_idx == -1:
        idx = plus_idx
    else:
        idx = min(plus_idx, minus_idx)
    
    # Return prefix excluding the '+' or '-'
    return filename[:idx]


def generate_test_structure(source_folder: str, output_folder: str) -> None:
    """
    Generate test data structure by reorganizing files from source folder.
    
    Files are organized into sub-folders based on the prefix before '+' or '-',
    with each sub-folder containing the four standard subfolders.
    
    Source structure:
        source_folder/
            GT_Real/
                s1+_file1.mat, s1-_file2.mat, c2+_file3.mat, ...
            GT_Imaginary/
                ...
            Recovered_Real/
                ...
            Recovered_Imaginary/
                ...
    
    Output structure:
        output_folder/
            s1/
                GT_Real/
                    s1+_file1.mat, s1-_file2.mat
                GT_Imaginary/
                    ...
                Recovered_Real/
                    ...
                Recovered_Imaginary/
                    ...
            c2/
                GT_Real/
                    c2+_file3.mat
                ...
    
    Args:
        source_folder: Path to the source folder containing the four subfolders.
        output_folder: Path to the output folder where the new structure will be created.
    """
    source_path = Path(source_folder)
    output_path = Path(output_folder)
    
    # Define the expected subfolders
    subfolders = ["GT_Real", "GT_Imaginary", "Recovered_Real", "Recovered_Imaginary"]
    
    # First pass: collect all unique prefixes from all subfolders
    all_prefixes = set()
    for subfolder_name in subfolders:
        subfolder_path = source_path / subfolder_name
        if not subfolder_path.exists():
            continue
        
        for file_path in subfolder_path.iterdir():
            if file_path.is_file():
                prefix = extract_prefix_base(file_path.name)
                if prefix:
                    all_prefixes.add(prefix)
    
    if not all_prefixes:
        print("No files with '+' or '-' prefix found in source folder.")
        return
    
    print(f"Found {len(all_prefixes)} unique prefixes: {sorted(all_prefixes)}")
    
    # Create output directory structure
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create sub-folders for each prefix with the four subfolders
    for prefix in all_prefixes:
        prefix_folder = output_path / prefix
        prefix_folder.mkdir(exist_ok=True)
        for subfolder_name in subfolders:
            (prefix_folder / subfolder_name).mkdir(exist_ok=True)
    
    # Second pass: copy files to appropriate locations
    total_copied = 0
    for subfolder_name in subfolders:
        subfolder_path = source_path / subfolder_name
        
        if not subfolder_path.exists():
            print(f"Warning: Subfolder '{subfolder_name}' does not exist, skipping...")
            continue
        
        print(f"Processing subfolder: {subfolder_name}")
        
        files_copied = 0
        skipped_files = []
        
        for file_path in subfolder_path.iterdir():
            if not file_path.is_file():
                continue
            
            prefix = extract_prefix_base(file_path.name)
            if prefix is None:
                skipped_files.append(file_path.name)
                continue
            
            # Copy file to the appropriate location
            dest_path = output_path / prefix / subfolder_name / file_path.name
            shutil.copy2(str(file_path), str(dest_path))
            files_copied += 1
        
        if skipped_files:
            print(f"  Warning: {len(skipped_files)} files without '+' or '-' prefix were skipped")
        
        print(f"  Copied {files_copied} files")
        total_copied += files_copied
    
    print(f"\nDone! Copied {total_copied} files into {len(all_prefixes)} prefix folders.")


def undo_split(folder_path: str, remove_empty_dirs: bool = True) -> None:
    """
    Undo the split operation by moving files from sub-sub-folders back to the parent subfolder.
    
    Args:
        folder_path: Path to the main folder containing the subfolders.
        remove_empty_dirs: Whether to remove empty sub-sub-folders after moving files (default: True).
    """
    folder_path = Path(folder_path)
    
    # Define the expected subfolders
    subfolders = ["GT_Real", "GT_Imaginary", "Recovered_Real", "Recovered_Imaginary"]
    
    for subfolder_name in subfolders:
        subfolder_path = folder_path / subfolder_name
        
        if not subfolder_path.exists():
            print(f"Warning: Subfolder '{subfolder_name}' does not exist, skipping...")
            continue
        
        print(f"Processing subfolder: {subfolder_name}")
        
        # Get all sub-sub-folders (directories only)
        sub_subfolders = [d for d in subfolder_path.iterdir() if d.is_dir()]
        
        if not sub_subfolders:
            print(f"  No sub-folders found in '{subfolder_name}'")
            continue
        
        total_files_moved = 0
        dirs_removed = 0
        
        for sub_subfolder in sub_subfolders:
            # Get all files in the sub-sub-folder
            files = [f for f in sub_subfolder.iterdir() if f.is_file()]
            
            # Move files back to the parent subfolder
            for file_path in files:
                dest_path = subfolder_path / file_path.name
                shutil.move(str(file_path), str(dest_path))
                total_files_moved += 1
            
            # Remove empty sub-sub-folder if requested
            if remove_empty_dirs:
                # Check if directory is now empty (no files or subdirs)
                remaining = list(sub_subfolder.iterdir())
                if not remaining:
                    sub_subfolder.rmdir()
                    dirs_removed += 1
        
        print(f"  Moved {total_files_moved} files back to '{subfolder_name}'")
        if remove_empty_dirs:
            print(f"  Removed {dirs_removed} empty sub-folders")
    
    print("\nUndo complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Split data files into sub-folders based on prefix ending with '+' or '-'."
    )
    parser.add_argument(
        "folder_path",
        type=str,
        help="Path to the folder containing GT_Real, GT_Imaginary, Recovered_Real, Recovered_Imaginary subfolders."
    )
    parser.add_argument(
        "--undo",
        action="store_true",
        help="Undo the split operation (move files from sub-sub-folders back to parent)."
    )
    parser.add_argument(
        "--keep-dirs",
        action="store_true",
        help="When undoing, keep the empty sub-sub-folders instead of removing them."
    )
    parser.add_argument(
        "--generate-test",
        type=str,
        metavar="OUTPUT_FOLDER",
        help="Generate test data structure by copying files into prefix-based sub-folders. "
             "Each prefix folder will contain GT_Real, GT_Imaginary, Recovered_Real, Recovered_Imaginary."
    )
    
    args = parser.parse_args()
    
    # Validate folder path
    if not os.path.isdir(args.folder_path):
        print(f"Error: '{args.folder_path}' is not a valid directory.")
        return 1
    
    if args.generate_test:
        generate_test_structure(args.folder_path, args.generate_test)
    elif args.undo:
        undo_split(args.folder_path, remove_empty_dirs=not args.keep_dirs)
    else:
        split_files_by_prefix(args.folder_path)
    return 0


if __name__ == "__main__":
    exit(main())

