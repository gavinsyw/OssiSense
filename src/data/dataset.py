import cv2
import torch
from torch.utils.data import Dataset
import tqdm
import numpy as np
from pathlib import Path
import re
import random
import torchvision.transforms.functional as TF
from torchvision import transforms


class CTImageDataset(Dataset):
    def __init__(self, source_data_path, folders, img_size=(61, 61), augment_freq=None, pretrain=False, 
                 augment=False, rotate_angle=180, flip_prob=0):
        super().__init__()
        self.data_path = Path(source_data_path)
        # sort the folders
        folders.sort()
        self.folders = folders
        self.img_size = img_size
        self.augment_freq = augment_freq
        self.pretrain = pretrain
        
        # Image augmentation parameters
        self.augment = augment
        self.rotate_angle = rotate_angle
        self.flip_prob = flip_prob
        
        if augment_freq and not pretrain:
            print(f"Augmenting frequency: {augment_freq}")
        if pretrain:
            print("Using pretrain dataset format")
        if augment:
            print(f"Using spatial augmentation: rotation (±{rotate_angle}°), flip probability: {flip_prob}")
            
        self._load_data()
    
    def load_png_from_folders(self):
        """Load all PNG files from the specified folders"""
        gt_amp_list = []
        gt_phase_list = []
        
        for folder in self.folders:
            gt_real_dir, gt_imag_dir = self._get_gt_dirs(folder)
            # Get GT images
            gt_amp_list += list(gt_real_dir.rglob('*.png'))
            gt_phase_list += list(gt_imag_dir.rglob('*.png'))
        
        return gt_amp_list, gt_phase_list

    def _get_gt_dirs(self, folder):
        prefix_gt_real = self.data_path / folder / 'GT_Real'
        prefix_gt_imag = self.data_path / folder / 'GT_Imaginary'
        if prefix_gt_real.exists() and prefix_gt_imag.exists():
            return prefix_gt_real, prefix_gt_imag

        raise FileNotFoundError(
            f"Cannot find GT folders for '{folder}' under '{self.data_path}'. "
            "Expected root/<folder>/GT_Real and root/<folder>/GT_Imaginary."
        )

    def _get_recovered_dirs(self, folder):
        prefix_rec_real = self.data_path / folder / 'Recovered_Real'
        prefix_rec_imag = self.data_path / folder / 'Recovered_Imaginary'
        if prefix_rec_real.exists() and prefix_rec_imag.exists():
            return prefix_rec_real, prefix_rec_imag

        raise FileNotFoundError(
            f"Cannot find recovered folders for '{folder}' under '{self.data_path}'. "
            "Expected root/<folder>/Recovered_Real and root/<folder>/Recovered_Imaginary."
        )

    def _infer_folder_from_gt_file(self, gt_file_path):
        return gt_file_path.parent.parent.name

    def _resolve_pretrain_recovered_pair(self, recovered_amp_dir, recovered_phase_dir, gt_amp_file, gt_phase_file):
        # First try strict pretrain naming: exact same filename as GT.
        exact_amp = recovered_amp_dir / gt_amp_file.name
        exact_phase = recovered_phase_dir / gt_phase_file.name
        if exact_amp.exists() and exact_phase.exists():
            return exact_amp, exact_phase

        # Fallback: accept multi-frequency naming and pick the smallest common freq.
        base_amp = gt_amp_file.stem
        base_phase = gt_phase_file.stem
        amp_candidates = list(recovered_amp_dir.glob(f"{base_amp}_freq*.png"))
        phase_candidates = list(recovered_phase_dir.glob(f"{base_phase}_freq*.png"))

        if not amp_candidates or not phase_candidates:
            return None, None

        amp_by_freq = {}
        phase_by_freq = {}
        for p in amp_candidates:
            m = re.search(r"_freq(\d+)\.png$", p.name)
            if m:
                amp_by_freq[int(m.group(1))] = p
        for p in phase_candidates:
            m = re.search(r"_freq(\d+)\.png$", p.name)
            if m:
                phase_by_freq[int(m.group(1))] = p

        common_freqs = sorted(set(amp_by_freq.keys()).intersection(phase_by_freq.keys()))
        if not common_freqs:
            return None, None

        freq = common_freqs[0]
        return amp_by_freq[freq], phase_by_freq[freq]
    
    def _load_data(self):
        if self.pretrain:
            self._load_pretrain_data()
        else:
            self._load_multi_freq_data()
    
    def _load_pretrain_data(self):
        """Load data for pretrain dataset with exact-name or _freqN recovered files."""
        gt_amp_list, gt_phase_list = self.load_png_from_folders()
        
        # Create mappings for GT images by prefix
        gt_amp_by_prefix = {}
        gt_phase_by_prefix = {}
        
        # Group GT images by prefix
        for gt_amp_file in gt_amp_list:
            prefix = gt_amp_file.name.split('.')[0]
            gt_amp_by_prefix[prefix] = gt_amp_file
            
        for gt_phase_file in gt_phase_list:
            prefix = gt_phase_file.name.split('.')[0]
            gt_phase_by_prefix[prefix] = gt_phase_file
        
        # Find common prefixes between amplitude and phase GT images
        common_prefixes = set(gt_amp_by_prefix.keys()).intersection(set(gt_phase_by_prefix.keys()))
        print(f"Found {len(common_prefixes)} common prefixes between GT amplitude and phase images")
        
        self.gt_data = []
        self.recovered_data = []
        self.prefixes = []
        
        # Process each prefix
        for prefix in tqdm.tqdm(common_prefixes):
            gt_amp_file = gt_amp_by_prefix[prefix]
            gt_phase_file = gt_phase_by_prefix[prefix]
            
            # For pretrain dataset, support exact recovered names and _freqN naming.
            folder = self._infer_folder_from_gt_file(gt_amp_file)
            recovered_amp_dir, recovered_phase_dir = self._get_recovered_dirs(folder)
            recovered_amp_file, recovered_phase_file = self._resolve_pretrain_recovered_pair(
                recovered_amp_dir, recovered_phase_dir, gt_amp_file, gt_phase_file
            )
            
            # Skip if recovered files don't exist
            if recovered_amp_file is None or recovered_phase_file is None:
                continue
                
            # Load GT images
            gt_amp_img = cv2.imread(str(gt_amp_file), cv2.IMREAD_GRAYSCALE)
            gt_phase_img = cv2.imread(str(gt_phase_file), cv2.IMREAD_GRAYSCALE)
            
            # Load recovered images
            recovered_amp_img = cv2.imread(str(recovered_amp_file), cv2.IMREAD_GRAYSCALE)
            recovered_phase_img = cv2.imread(str(recovered_phase_file), cv2.IMREAD_GRAYSCALE)
            
            # Skip if any image couldn't be loaded
            if gt_amp_img is None or gt_phase_img is None or recovered_amp_img is None or recovered_phase_img is None:
                continue
                
            # Resize images
            gt_amp_img = cv2.resize(gt_amp_img, self.img_size, interpolation=cv2.INTER_AREA)
            gt_phase_img = cv2.resize(gt_phase_img, self.img_size, interpolation=cv2.INTER_AREA)
            recovered_amp_img = cv2.resize(recovered_amp_img, self.img_size, interpolation=cv2.INTER_AREA)
            recovered_phase_img = cv2.resize(recovered_phase_img, self.img_size, interpolation=cv2.INTER_AREA)
            
            # Normalize images
            gt_amp_img = gt_amp_img / np.max(gt_amp_img) if np.max(gt_amp_img) > 0 else gt_amp_img
            gt_phase_img = gt_phase_img / np.max(gt_phase_img) if np.max(gt_phase_img) > 0 else gt_phase_img
            recovered_amp_img = recovered_amp_img / np.max(recovered_amp_img) if np.max(recovered_amp_img) > 0 else recovered_amp_img
            recovered_phase_img = recovered_phase_img / np.max(recovered_phase_img) if np.max(recovered_phase_img) > 0 else recovered_phase_img
            
            # Convert to tensors
            gt_amp_tensor = torch.from_numpy(gt_amp_img).float()
            gt_phase_tensor = torch.from_numpy(gt_phase_img).float()
            recovered_amp_tensor = torch.from_numpy(recovered_amp_img).float()
            recovered_phase_tensor = torch.from_numpy(recovered_phase_img).float()
            
            # Stack tensors
            gt_tensor = torch.stack([gt_amp_tensor, gt_phase_tensor], dim=0)
            recovered_tensor = torch.stack([recovered_amp_tensor, recovered_phase_tensor], dim=0)
            
            self.gt_data.append(gt_tensor)
            self.recovered_data.append(recovered_tensor)
            self.prefixes.append(prefix)

        if not self.gt_data:
            raise ValueError(
                f"No valid pretrain samples found under '{self.data_path}'. "
                "Expected folders: GT_Real, GT_Imaginary, Recovered_Real, Recovered_Imaginary, "
                "with either matching filenames or matching '<gt_name>_freqN.png' pairs "
                "in the same experiment subfolder."
            )

        self.gt_data = torch.stack(self.gt_data, dim=0)
        self.recovered_data = torch.stack(self.recovered_data, dim=0)
        
        # Add a dummy frequency dimension to maintain compatibility with multi-frequency dataset
        self.recovered_data = self.recovered_data.unsqueeze(1)
        
        print(f"GT data shape: {self.gt_data.shape} | Recovered data shape: {self.recovered_data.shape}")
    
    def _load_multi_freq_data(self):
        """Load data for multi-frequency dataset (original implementation)"""
        gt_amp_list, gt_phase_list = self.load_png_from_folders()
        
        # Create mappings for GT images by prefix
        gt_amp_by_prefix = {}
        gt_phase_by_prefix = {}
        
        # Group GT images by prefix
        for gt_amp_file in gt_amp_list:
            prefix = gt_amp_file.name.split('.')[0]
            gt_amp_by_prefix[prefix] = gt_amp_file
            
        for gt_phase_file in gt_phase_list:
            prefix = gt_phase_file.name.split('.')[0]
            gt_phase_by_prefix[prefix] = gt_phase_file
        
        # Find common prefixes between amplitude and phase GT images
        common_prefixes = set(gt_amp_by_prefix.keys()).intersection(set(gt_phase_by_prefix.keys()))
        print(f"Found {len(common_prefixes)} common prefixes between GT amplitude and phase images")
        
        self.gt_data = []
        self.recovered_data = []
        self.prefixes = []
        
        # Process each prefix
        for prefix in tqdm.tqdm(common_prefixes):
            gt_amp_file = gt_amp_by_prefix[prefix]
            gt_phase_file = gt_phase_by_prefix[prefix]
            
            # Get corresponding recovered images for this prefix
            folder = self._infer_folder_from_gt_file(gt_amp_file)
            recovered_amp_path, recovered_phase_path = self._get_recovered_dirs(folder)

            # Find all frequency variations for this prefix
            recovered_amp_files = list(recovered_amp_path.glob(f"{prefix}_freq*.png"))
            recovered_phase_files = list(recovered_phase_path.glob(f"{prefix}_freq*.png"))

            # Sort by frequency number
            recovered_amp_files.sort(key=lambda x: int(re.search(r'_freq(\d+)\.png$', x.name).group(1)))
            recovered_phase_files.sort(key=lambda x: int(re.search(r'_freq(\d+)\.png$', x.name).group(1)))
            
            # Skip if no recovered files found
            if not recovered_amp_files or not recovered_phase_files or len(recovered_amp_files) != len(recovered_phase_files):
                continue
            
            # Load GT images
            gt_amp_img = cv2.imread(str(gt_amp_file), cv2.IMREAD_GRAYSCALE)
            gt_phase_img = cv2.imread(str(gt_phase_file), cv2.IMREAD_GRAYSCALE)
            
            # Resize GT images
            gt_amp_img = cv2.resize(gt_amp_img, self.img_size, interpolation=cv2.INTER_AREA)
            gt_phase_img = cv2.resize(gt_phase_img, self.img_size, interpolation=cv2.INTER_AREA)
            
            # Normalize GT images
            gt_amp_img = gt_amp_img / np.max(gt_amp_img) if np.max(gt_amp_img) > 0 else gt_amp_img
            gt_phase_img = gt_phase_img / np.max(gt_phase_img) if np.max(gt_phase_img) > 0 else gt_phase_img
            
            # Convert GT to tensor
            gt_amp_tensor = torch.from_numpy(gt_amp_img).float()
            gt_phase_tensor = torch.from_numpy(gt_phase_img).float()
            
            # Stack GT amplitude and phase
            gt_tensor = torch.stack([gt_amp_tensor, gt_phase_tensor], dim=0)
            
            # Process recovered images for all frequencies
            recovered_tensors = []
            
            for amp_file, phase_file in zip(recovered_amp_files, recovered_phase_files):
                # Load recovered images
                amp_img = cv2.imread(str(amp_file), cv2.IMREAD_GRAYSCALE)
                phase_img = cv2.imread(str(phase_file), cv2.IMREAD_GRAYSCALE)
                
                # Resize recovered images
                amp_img = cv2.resize(amp_img, self.img_size, interpolation=cv2.INTER_AREA)
                phase_img = cv2.resize(phase_img, self.img_size, interpolation=cv2.INTER_AREA)
                
                # Normalize recovered images
                amp_img = amp_img / np.max(amp_img) if np.max(amp_img) > 0 else amp_img
                phase_img = phase_img / np.max(phase_img) if np.max(phase_img) > 0 else phase_img
                
                # # Add small Gaussian noise for regularization
                # amp_img = amp_img + np.random.normal(0, 0.001, amp_img.shape)
                # phase_img = phase_img + np.random.normal(0, 0.001, phase_img.shape)
                
                # Convert to tensor
                amp_tensor = torch.from_numpy(amp_img).float()
                phase_tensor = torch.from_numpy(phase_img).float()
                
                # Stack amplitude and phase for this frequency
                freq_tensor = torch.stack([amp_tensor, phase_tensor], dim=0)
                recovered_tensors.append(freq_tensor)
            
            # Stack all frequencies
            recovered_tensor = torch.stack(recovered_tensors, dim=0)
            
            self.gt_data.append(gt_tensor)
            self.recovered_data.append(recovered_tensor)
            self.prefixes.append(prefix)

        if not self.gt_data:
            raise ValueError(
                f"No valid multi-frequency samples found under '{self.data_path}'. "
                "Expected folders: GT_Real, GT_Imaginary, Recovered_Real, Recovered_Imaginary, "
                "with matching GT prefixes and recovered files named '<prefix>_freqN.png'."
            )

        self.gt_data = torch.stack(self.gt_data, dim=0)
        self.recovered_data = torch.stack(self.recovered_data, dim=0)
        
        # recovered_mean = torch.mean(self.recovered_data, dim=0, keepdim=True)
        # recovered_std = torch.std(self.recovered_data, dim=0, keepdim=True)
        # self.recovered_data = (self.recovered_data - recovered_mean) / recovered_std
        
        # # replicate the gt data to match the recovered data
        # self.gt_data = self.gt_data.unsqueeze(1).repeat(1, self.recovered_data.shape[1], 1, 1, 1)
        # print(self.gt_data.shape, self.recovered_data.shape)
        # self.recovered_data = torch.reshape(self.recovered_data, (self.recovered_data.shape[0]*self.recovered_data.shape[1], 2, *self.img_size))
        # self.gt_data = torch.reshape(self.gt_data, (self.gt_data.shape[0]*self.gt_data.shape[1], 2, *self.img_size))
        
        print(f"GT data shape: {self.gt_data.shape} | Recovered data shape: {self.recovered_data.shape}")
    
    def _get_prefix_from_recovered(self, filename):
        """Extract the prefix from a recovered image filename by removing the _freqN.png part"""
        return re.sub(r'_freq\d+\.png$', '', filename)
    
    def _create_prefix_mapping(self, file_list):
        """Create a mapping from file prefixes to file paths"""
        prefix_map = {}
        for file_path in file_list:
            prefix = file_path.name.split('.')[0]
            prefix_map[prefix] = file_path
        return prefix_map
        
    def _apply_augmentation(self, data, gt):
        """Apply the same spatial augmentations to both input and target tensors using torchvision
        
        Args:
            data: Input tensor of shape [freq, channel, H, W] or [channel, H, W]
            gt: Target tensor of shape [channel, H, W]
            
        Returns:
            Augmented data and ground truth tensors with same shapes
        """
        # Generate random parameters once to ensure consistency
        # Random rotation angle
        angle = random.uniform(-self.rotate_angle, self.rotate_angle)
        
        # Random flips
        h_flip = random.random() < self.flip_prob
        v_flip = random.random() < self.flip_prob
        
        # Apply transformations to GT
        augmented_gt = gt.clone()
        
        # Apply rotation to GT
        if angle != 0:
            augmented_gt = TF.rotate(augmented_gt, angle)
        
        # Apply flips to GT
        if h_flip:
            augmented_gt = TF.hflip(augmented_gt)
        if v_flip:
            augmented_gt = TF.vflip(augmented_gt)
        
        # Handle multi-frequency data
        if data.dim() == 4:  # [freq, channel, H, W]
            augmented_data = data.clone()
            
            # Apply transformations to each frequency
            for i in range(data.shape[0]):
                freq_data = augmented_data[i]
                
                # Apply rotation
                if angle != 0:
                    freq_data = TF.rotate(freq_data, angle)
                
                # Apply flips
                if h_flip:
                    freq_data = TF.hflip(freq_data)
                if v_flip:
                    freq_data = TF.vflip(freq_data)
                
                augmented_data[i] = freq_data
                
            return augmented_data, augmented_gt
        else:
            # Single tensor case [channel, H, W]
            augmented_data = data.clone()
            
            # Apply rotation
            if angle != 0:
                augmented_data = TF.rotate(augmented_data, angle)
            
            # Apply flips
            if h_flip:
                augmented_data = TF.hflip(augmented_data)
            if v_flip:
                augmented_data = TF.vflip(augmented_data)
            
            return augmented_data, augmented_gt
        
    def __len__(self):
        return self.gt_data.shape[0]
        
    def __getitem__(self, idx):
        data, gt = self.recovered_data[idx], self.gt_data[idx]
        
        # Apply frequency augmentation if specified
        if self.augment_freq and not self.pretrain and data.shape[0] > 1:
            freq_idx = torch.randperm(data.shape[0])[:self.augment_freq]
            data = data[freq_idx, :, :, :]
        
        # Apply spatial augmentations if enabled
        if self.augment:
            data, gt = self._apply_augmentation(data, gt)
            
        return data, gt