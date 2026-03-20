import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim

class WeightedL1L2Loss(nn.Module):
    def __init__(self, alpha=0.5):
        super(WeightedL1L2Loss, self).__init__()
        self.alpha = alpha
    
    def gradient_difference_loss(self, y_hat, y):
        # Compute gradients
        dy_hat = torch.abs(y_hat[:, :, 1:, :] - y_hat[:, :, :-1, :])
        dx_hat = torch.abs(y_hat[:, :, :, 1:] - y_hat[:, :, :, :-1])
        
        dy = torch.abs(y[:, :, 1:, :] - y[:, :, :-1, :])
        dx = torch.abs(y[:, :, :, 1:] - y[:, :, :, :-1])
        
        # Compute the L1 difference between gradients
        gdl_x = F.l1_loss(dx_hat, dx)
        gdl_y = F.l1_loss(dy_hat, dy)
        
        return gdl_x + gdl_y
    
    def forward(self, y_hat, y):
        # L1 loss
        l1_loss = F.l1_loss(y_hat, y)
        
        # Gradient difference loss
        gdl_loss = self.gradient_difference_loss(y_hat, y)
        
        # SSIM loss (1 - SSIM for minimization)
        ssim_ch1 = ssim(y_hat[:, 0:1, :, :], y[:, 0:1, :, :], data_range=1.0)
        ssim_ch2 = ssim(y_hat[:, 1:2, :, :], y[:, 1:2, :, :], data_range=1.0)
        ssim_loss = 1 - (ssim_ch1 + ssim_ch2) / 2
        
        # Combine losses with weights
        # Using alpha for L1, (1-alpha)/2 for each of GDL and SSIM
        total_loss = self.alpha * l1_loss + 0*gdl_loss + (1 - self.alpha) * ssim_loss
        
        # Return total loss and components for logging
        return total_loss, {'l1_loss': l1_loss, 'gdl_loss': gdl_loss, 'ssim_loss': ssim_loss}

    # def gradient_smoothness_loss(self, y_hat):
    #     dy = torch.abs(y_hat[:, :, 1:, :] - y_hat[:, :, :-1, :])
    #     dx = torch.abs(y_hat[:, :, :, 1:] - y_hat[:, :, :, :-1])
    #     return torch.mean(dx) + torch.mean(dy)

    # def region_consistency_loss(self, y_hat, window_size=5):
    #     batch_size, channels, height, width = y_hat.shape
    #     kernel = torch.ones((channels, 1, window_size, window_size), device=y_hat.device) / (window_size ** 2)
    #     y_hat_mean = F.conv2d(y_hat, kernel, padding=window_size // 2, groups=channels)
    #     return torch.mean((y_hat - y_hat_mean) ** 2)


    # def forward(self, y_hat, y):
    #     # Ensure y has same dimensions as y_hat by adding channel dimension 
    #     # Validate dimensions
    #     assert y_hat.shape == y.shape, f"Shape mismatch: y_hat {y_hat.shape} vs y {y.shape}"

    #     l1_loss = F.l1_loss(y_hat, y)
    #     l2_loss = F.mse_loss(y_hat, y)

    #     loss = self.alpha * l1_loss + (1 - self.alpha) * l2_loss

    #     # define y_x_range as a circle of radius 20 px from center of image
    #     y_x_range = torch.zeros_like(y)
    #     y_x_range[:, :, :, :] = 1
    #     y_x_range = y_x_range.to(y.device)
    #     l1_loss = F.l1_loss(y_hat * y_x_range, y * y_x_range)
    #     l2_loss = F.mse_loss(y_hat * y_x_range, y * y_x_range)
    #     loss = self.alpha * l1_loss + (1 - self.alpha) * l2_loss
        
    #     # return loss, {'l1_loss': l1_loss, 'l2_loss': l2_loss}
    #     ssim_ch1 = ssim(y_hat[:, 0:1, :, :] * y_x_range[:, 0:1, :, :], y[:, 0:1, :, :] * y_x_range[:, 0:1, :, :], data_range=1.0)
    #     ssim_ch2 = ssim(y_hat[:, 1:2, :, :] * y_x_range[:, 1:2, :, :], y[:, 1:2, :, :] * y_x_range[:, 1:2, :, :], data_range=1.0)
    #     ssim_loss = 1 - (ssim_ch1 + ssim_ch2) / 2


    #     beta, delta = 1, 0

    #     ssim_ch1 = ssim(y_hat[:, 0:1, :, :] * y_x_range[:, 0:1, :, :], y[:, 0:1, :, :] * y_x_range[:, 0:1, :, :], data_range=1.0)
    #     ssim_ch2 = ssim(y_hat[:, 1:2, :, :] * y_x_range[:, 1:2, :, :], y[:, 1:2, :, :] * y_x_range[:, 1:2, :, :], data_range=1.0)
    #     ssim_loss = 1 - (ssim_ch1 + ssim_ch2) / 2
    #     # grad_loss = self.gradient_smoothness_loss(y_hat)
    #     region_loss = self.region_consistency_loss(y_hat)

    #     final_loss = beta * ssim_loss + delta * region_loss
    #     loss = final_loss
        

    #     # loss = ssim_loss
    #     return loss, {'l1_loss': l1_loss, 'l2_loss': l2_loss, 'ssim_loss': ssim_loss, 'final_loss': final_loss}
