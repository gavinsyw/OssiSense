import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Tuple, Union, List
from pytorch_msssim import ssim as pytorch_ssim

class ImageQualityMetrics(nn.Module):
    """
    Module containing various image quality metrics for super-resolution evaluation.
    Implements SSIM (Structural Similarity Index), PSNR (Peak Signal-to-Noise Ratio),
    and RMSE (Root Mean Square Error).
    """
    def __init__(self, data_range: float = 1.0):
        """
        Initialize the metrics module.
        
        Args:
            data_range: The range of the data. For example, 1.0 for float images in [0, 1],
                        255 for uint8 images in [0, 255].
        """
        super(ImageQualityMetrics, self).__init__()
        self.data_range = data_range
        
    def ssim(self, 
             y_pred: torch.Tensor, 
             y_true: torch.Tensor, 
             window_size: int = 11,
             channel_weights: List[float] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Calculate the Structural Similarity Index (SSIM) between prediction and ground truth.
        
        Args:
            y_pred: Predicted tensor of shape [B, C, H, W]
            y_true: Ground truth tensor of shape [B, C, H, W]
            window_size: Size of the gaussian filter window
            channel_weights: Optional weights for each channel when computing the average
            
        Returns:
            Tuple containing:
                - Mean SSIM value across all channels
                - Dictionary with per-channel SSIM values
        """
        batch_size, num_channels = y_pred.shape[0], y_pred.shape[1]
        
        # Default to equal channel weights if none provided
        if channel_weights is None:
            channel_weights = [1.0/num_channels] * num_channels
        
        # Compute SSIM per channel
        ssim_values = {}
        total_ssim = 0.0
        
        for c in range(num_channels):
            channel_ssim = pytorch_ssim(
                y_pred[:, c:c+1, :, :],
                y_true[:, c:c+1, :, :],
                data_range=self.data_range,
                size_average=True, # Average over all pixels and batches
                win_size=window_size
            )
            ssim_values[f'ssim_ch{c}'] = channel_ssim
            total_ssim += channel_weights[c] * channel_ssim
            
        mean_ssim = total_ssim
        ssim_values['ssim'] = mean_ssim
        
        return mean_ssim, ssim_values
        
    def psnr(self, 
             y_pred: torch.Tensor, 
             y_true: torch.Tensor,
             channel_weights: List[float] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Calculate the Peak Signal-to-Noise Ratio (PSNR) between prediction and ground truth.
        
        Args:
            y_pred: Predicted tensor of shape [B, C, H, W]
            y_true: Ground truth tensor of shape [B, C, H, W]
            channel_weights: Optional weights for each channel when computing the average
            
        Returns:
            Tuple containing:
                - Mean PSNR value across all channels
                - Dictionary with per-channel PSNR values
        """
        batch_size, num_channels = y_pred.shape[0], y_pred.shape[1]
        
        # Default to equal channel weights if none provided
        if channel_weights is None:
            channel_weights = [1.0/num_channels] * num_channels
            
        psnr_values = {}
        total_psnr = 0.0
        
        for c in range(num_channels):
            mse = F.mse_loss(y_pred[:, c:c+1, :, :], y_true[:, c:c+1, :, :])
            # Handle case where MSE is 0 (perfect prediction)
            if mse == 0:
                channel_psnr = torch.tensor(float('inf')).to(y_pred.device)
            else:
                channel_psnr = 20 * torch.log10(self.data_range / torch.sqrt(mse))
            
            psnr_values[f'psnr_ch{c}'] = channel_psnr
            total_psnr += channel_weights[c] * channel_psnr
            
        mean_psnr = total_psnr
        psnr_values['psnr'] = mean_psnr
        
        return mean_psnr, psnr_values
            
    def rmse(self, 
             y_pred: torch.Tensor, 
             y_true: torch.Tensor,
             channel_weights: List[float] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Calculate the Root Mean Square Error (RMSE) between prediction and ground truth.
        
        Args:
            y_pred: Predicted tensor of shape [B, C, H, W]
            y_true: Ground truth tensor of shape [B, C, H, W]
            channel_weights: Optional weights for each channel when computing the average
            
        Returns:
            Tuple containing:
                - Mean RMSE value across all channels
                - Dictionary with per-channel RMSE values
        """
        batch_size, num_channels = y_pred.shape[0], y_pred.shape[1]
        
        # Default to equal channel weights if none provided
        if channel_weights is None:
            channel_weights = [1.0/num_channels] * num_channels
            
        rmse_values = {}
        total_rmse = 0.0
        
        for c in range(num_channels):
            mse = F.mse_loss(y_pred[:, c:c+1, :, :], y_true[:, c:c+1, :, :])
            channel_rmse = torch.sqrt(mse)
            
            rmse_values[f'rmse_ch{c}'] = channel_rmse
            total_rmse += channel_weights[c] * channel_rmse
            
        mean_rmse = total_rmse
        rmse_values['rmse'] = mean_rmse
        
        return mean_rmse, rmse_values
            
    def forward(self, 
                y_pred: torch.Tensor, 
                y_true: torch.Tensor,
                channel_weights: List[float] = None) -> Dict[str, torch.Tensor]:
        """
        Calculate all metrics at once.
        
        Args:
            y_pred: Predicted tensor of shape [B, C, H, W]
            y_true: Ground truth tensor of shape [B, C, H, W]
            channel_weights: Optional weights for each channel when computing the average
            
        Returns:
            Dictionary containing all computed metrics
        """
        _, ssim_values = self.ssim(y_pred, y_true, channel_weights=channel_weights)
        _, psnr_values = self.psnr(y_pred, y_true, channel_weights=channel_weights)
        _, rmse_values = self.rmse(y_pred, y_true, channel_weights=channel_weights)
        
        # Combine all metrics into a single dictionary
        metrics = {}
        metrics.update(ssim_values)
        metrics.update(psnr_values)
        metrics.update(rmse_values)
        
        return metrics 