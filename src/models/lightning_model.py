import pytorch_lightning as pl
import torch
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from .network import UNet 
from .loss import WeightedL1L2Loss
from .metrics import ImageQualityMetrics
from pytorch_lightning.loggers import WandbLogger
import wandb

class LitModel(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        
        self.model = UNet(
            **self.config.network
        )
        self.criterion = WeightedL1L2Loss(alpha=self.config.loss.alpha)
        self.metrics = ImageQualityMetrics(data_range=1.0)
        # self.image_log_num = 10
        if self.config.freeze.encoder:
            self.model.freeze_encoder()
        if self.config.freeze.decoder:
            self.model.freeze_decoder()
        if self.config.freeze.bridge:
            self.model.freeze_bridge()
        if self.config.freeze.final:
            self.model.freeze_final()
    def forward(self, x):
        return self.model(x)
        
    def training_step(self, batch, batch_idx):
        x = batch[0]
        y = batch[1]
        y_hat = self(x)
        loss, loss_components = self.criterion(y_hat, y)

        quality_metrics = self.metrics(y_hat, y)
        
        self.log('train_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log('train_ssim', quality_metrics['ssim'], on_step=False, on_epoch=True, prog_bar=True)

        log_dict = {}
        if self.current_epoch % 10 == 0:
            # Log up to 5 examples, but not more than batch size
            num_examples = min(5, y.shape[0])
            # Make sure both y and y_hat have at least 2 channels
            if y.shape[1] >= 2 and y_hat.shape[1] >= 2:
                for i in range(num_examples):
                    # log rgb images (y has shape [batch, channels, H, W])
                    log_dict[f"train_example{i+1}"] = [
                        wandb.Image(self.rgb_visualize(y[i, 0], y[i, 1])), 
                        wandb.Image(self.rgb_visualize(y_hat[i, 0], y_hat[i, 1]))
                    ]
        if log_dict:
            wandb.log(log_dict)
        return loss
        
    def validation_step(self, batch, batch_idx):
        x = batch[0]
        y = batch[1]
        y_hat = self(x)
        # print(x.shape, y.shape, y_hat.shape)
        # Calculate loss
        loss, loss_components = self.criterion(y_hat, y)
        
        # Calculate image quality metrics
        quality_metrics = self.metrics(y_hat, y)
        
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_ssim', quality_metrics['ssim'], on_step=False, on_epoch=True, prog_bar=True)
        
        # Log sample images every few epochs
        log_dict = {}
        if self.current_epoch % 10 == 0:
            # Log up to 16 examples, but not more than batch size
            num_examples = min(16, y.shape[0])
            # Make sure both y and y_hat have at least 2 channels
            if y.shape[1] >= 2 and y_hat.shape[1] >= 2:
                for i in range(num_examples):
                    # log rgb images (y has shape [batch, channels, H, W])
                    log_dict[f"val_example{i+1}"] = [
                        wandb.Image(self.rgb_visualize(y[i, 0], y[i, 1])), 
                        wandb.Image(self.rgb_visualize(y_hat[i, 0], y_hat[i, 1]))
                    ]
        if log_dict:
            wandb.log(log_dict)
        
        return loss
    
    def test_step(self, batch, batch_idx):
        x = batch[0]
        y = batch[1]
        y_hat = self(x)
        
        # Calculate loss
        loss, loss_components = self.criterion(y_hat, y)
        
        # Calculate image quality metrics
        quality_metrics = self.metrics(y_hat, y)
        
        # Log loss components
        self.log('test_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        for name, value in loss_components.items():
            self.log(f'test_{name}', value)
            
        # Log image quality metrics
        for name, value in quality_metrics.items():
            self.log(f'test_{name}', value, on_step=False, on_epoch=True)
            
        # # Show key metrics on progress bar
        # self.log('test_psnr', quality_metrics['psnr'], on_step=False, on_epoch=True, prog_bar=True)
        # self.log('test_ssim', quality_metrics['ssim'], on_step=False, on_epoch=True, prog_bar=True)
        # self.log('test_rmse', quality_metrics['rmse'], on_step=False, on_epoch=True, prog_bar=True)
        
        return {'loss': loss, 'psnr': quality_metrics['psnr'], 'ssim': quality_metrics['ssim'], 'rmse': quality_metrics['rmse'], 'pred': y_hat, 'gt': y}
    
    def predict_step(self, batch, batch_idx):
        x = batch[0] 
        y = batch[1]
        y_hat = self(x)
        
        # Calculate metrics for the prediction
        quality_metrics = self.metrics(y_hat, y)
        
        return {'prediction': y_hat, 'ground_truth': y, 'metrics': quality_metrics}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
        
        # scheduler = CosineAnnealingWarmRestarts(
        #     optimizer,
        #     T_0=self.config.scheduler.T_max,
        #     T_mult=1,
        #     eta_min=self.config.scheduler.min_lr
        # )
        
        return {
            "optimizer": optimizer,
            # "lr_scheduler": {
            #     "scheduler": scheduler,
            #     "interval": 'epoch',
            #     "frequency": 1
            # }
        }

    def rgb_visualize(self, y_amplitude, y_phase):
        # Convert amplitude and phase to RGB
        y_rgb = torch.zeros(3, y_amplitude.shape[0], y_amplitude.shape[1], device=y_amplitude.device)
        y_rgb[0, :, :] = y_amplitude
        y_rgb[1, :, :] = y_amplitude
        y_rgb[2, :, :] = y_phase
        return y_rgb