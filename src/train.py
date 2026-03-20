import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from data.datamodule import CTImageDataModule
from models.lightning_model import LitModel
from config.config_utils import load_config
import torch
import argparse
from pathlib import Path


def discover_prefix_folders(data_path: Path):
    folders = []
    for folder in sorted(data_path.glob("*")):
        if not folder.is_dir():
            continue
        required = [
            folder / "GT_Real",
            folder / "GT_Imaginary",
            folder / "Recovered_Real",
            folder / "Recovered_Imaginary",
        ]
        if all(p.is_dir() for p in required):
            folders.append(folder.name)
    return folders


def train(config, leave_out_folder=None, checkpoint_path=None, pretrain=False):
    pl.seed_everything(config.training.seed, workers=True)
    # Initialize data module
    data_module = CTImageDataModule(
        data_config=config.data,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        leave_out_folders=leave_out_folder,
        pretrain=pretrain
    )

    model = LitModel(config)
    if checkpoint_path:
        # Load checkpoint with weights_only=False to handle custom classes
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
    
    # Initialize trainer
    exp_name_raw = (
        f"{config.data.data_path}_exp_{leave_out_folder}_augment7"
        if leave_out_folder
        else f"{config.data.data_path}_test"
    )
    # Avoid path separators in experiment/checkpoint names.
    exp_name = exp_name_raw.replace("/", "_").replace("\\", "_")
    print(f"Experiment name: {exp_name}")
    loss_checkpoint_callback = ModelCheckpoint(
        dirpath='checkpoints',
        filename= exp_name + '-loss-{epoch:02d}-{val_loss:.3f}',
        save_top_k=2,  # Save top k models
        monitor='val_loss',
        mode='min',
        save_last=False  # Additionally save the last model
    )
    
    wandb_logger = WandbLogger(
        project="CT-Image-Reconstruction",
        name=exp_name,
        log_model=True,  # logs model checkpoints
        save_dir="./logs",  # local directory for logs
        offline=False,  # set True for offline logging
        # notes="",
        config=config  # log hyperparameters
    )

    trainer = pl.Trainer(
        max_epochs=config.training.max_epochs,
        accelerator='auto',
        devices='auto',
        logger=wandb_logger,
        callbacks=[loss_checkpoint_callback],
    )
    
    trainer.fit(model, data_module)
    # wandb_logger.finish()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, help='Path to checkpoint file')
    parser.add_argument('--finetune', action='store_true', help='Whether to finetune the model')
    parser.add_argument('--pretrain', action='store_true', help='Whether to use pretrain dataset')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--single-folder', type=str, help='Train using only this folder as validation')
    parser.add_argument('--all-folders', action='store_true', help='Train separate models for each folder as validation')
    
    args = parser.parse_args()
    
    if args.finetune:   
        config = load_config('configs', env='finetune')
    elif args.pretrain:
        config = load_config('configs', env='pretrain')
    else:
        if not args.config:
            config = load_config('configs')
        else:
            config = load_config('configs', env=args.config)
    
    # Find all experiment folders if needed
    if args.all_folders:
        data_path = Path(config.data.data_path)
        all_folders = discover_prefix_folders(data_path)
        print(f"Found {len(all_folders)} folders for cross-validation")
        
        # Train a separate model for each folder as validation
        for folder in all_folders:
            print(f"\n=== Training with {folder} as validation ===")
            train(config, leave_out_folder=folder, checkpoint_path=args.checkpoint, pretrain=args.pretrain)
    elif args.single_folder:
        # Train with a specific folder as validation
        print(f"Training with {args.single_folder} as validation folder")
        train(config, leave_out_folder=args.single_folder, checkpoint_path=args.checkpoint, pretrain=args.pretrain)
    else:
        # Regular training
        train(config, checkpoint_path=args.checkpoint, pretrain=args.pretrain)
    
if __name__ == '__main__':
    main()