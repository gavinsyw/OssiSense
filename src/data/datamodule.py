import pytorch_lightning as pl
from torch.utils.data import DataLoader
from .dataset import CTImageDataset
from pathlib import Path

class CTImageDataModule(pl.LightningDataModule):
    def __init__(self, data_config, batch_size, num_workers, leave_out_folders=None, pretrain=False, test_folders=None):
        super().__init__()
        self.data_path = Path(data_config.data_path)
        self.img_size = (data_config.img_width, data_config.img_height)

        if not pretrain:
            self.augment_freq = data_config.augment_freq
        else:
            self.augment_freq = None
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pretrain = pretrain
        
        if leave_out_folders is not None:
            self.train_folders, self.val_folders = self.divide_data([leave_out_folders])
            self.val_path = self.data_path
        elif test_folders is not None:
            self.test_folders = test_folders
        else:
            self.train_folders = self._discover_folders(self.data_path)
            self.val_path = Path(data_config.val_data_path)
            self.val_folders = self._discover_folders(self.val_path)
        
        
    def divide_data(self, leave_out_folders):
        # Discover folders from the current prefix-first layout:
        # root/<folder>/GT_Real, GT_Imaginary, Recovered_Real, Recovered_Imaginary
        all_folders = self._discover_folders(self.data_path)
        print(f"Found {len(all_folders)} folders")
        
        # separate leave_out_folders for testing and validation
        train_folders = [folder for folder in all_folders if folder not in leave_out_folders]
        val_folders = leave_out_folders
        return train_folders, val_folders

    def _discover_folders(self, base_path: Path):
        prefix_folders = []
        for x in base_path.glob("*"):
            if not x.is_dir():
                continue
            if (
                (x / "GT_Real").is_dir()
                and (x / "GT_Imaginary").is_dir()
                and (x / "Recovered_Real").is_dir()
                and (x / "Recovered_Imaginary").is_dir()
            ):
                prefix_folders.append(x.name)
        return sorted(prefix_folders)


    def setup(self, stage=None):
        print("Current stage: ", stage)
        if stage == 'fit' or stage is None:
            print("Setting up validation dataset")
            self.val_dataset = CTImageDataset(
                source_data_path=self.val_path,
                folders=self.val_folders,
                img_size=self.img_size,
                pretrain=self.pretrain,
            )
            print("Setting up training dataset")
            self.train_dataset = CTImageDataset(
                source_data_path=self.data_path,
                folders=self.train_folders,
                img_size=self.img_size,
                augment_freq=self.augment_freq,
                pretrain=self.pretrain,
                augment=False
            )
            

            
        if stage == 'test' or stage == 'predict':
            print("Setting up testing dataset")
            self.test_dataset = CTImageDataset(
                source_data_path=self.data_path,
                folders=self.test_folders,
                img_size=self.img_size,
                pretrain=self.pretrain,
            )

            
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            pin_memory=True,
            drop_last=False,
            persistent_workers=True,
        )
        
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            drop_last=False,
            persistent_workers=True,
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            drop_last=False,
            persistent_workers=True,
        )
    
    def predict_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            drop_last=False,
            persistent_workers=True,
        )