import torch
import torch.nn as nn
from typing import List, Literal

class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        skip = x
        x = self.pool(x)
        return x, skip

class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, in_channels//2, kernel_size=2, stride=2)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        x = self.upconv(x)
        x = torch.cat([x, skip], dim=1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x

class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        hidden_channels: List[int] = [64, 128, 256],
        kernel_sizes: List[int] = [5, 5, 5],
        fusion_type: Literal['max', 'mean'] = 'mean'
    ):
        super().__init__()

        # Validate inputs
        assert len(hidden_channels) == len(kernel_sizes), \
            "Number of hidden channels must match number of kernel sizes"
        
        self.levels = len(hidden_channels)
        self.fusion_type = fusion_type

        # Encoder
        self.encoder_blocks = nn.ModuleList()
        current_channels = in_channels
        
        for hidden_ch, kernel_size in zip(hidden_channels, kernel_sizes):
            self.encoder_blocks.append( 
                EncoderBlock(current_channels, hidden_ch, kernel_size)
            )
            current_channels = hidden_ch

        # Bridge
        self.bridge = nn.Sequential(
            nn.Conv2d(hidden_channels[-1], hidden_channels[-1]*2, kernel_sizes[-1], 
                     padding=kernel_sizes[-1]//2),
            nn.BatchNorm2d(hidden_channels[-1]*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels[-1]*2, hidden_channels[-1]*2, kernel_sizes[-1], 
                     padding=kernel_sizes[-1]//2),
            nn.BatchNorm2d(hidden_channels[-1]*2),
            nn.ReLU(inplace=True)
        )

        # Decoder
        self.decoder_blocks = nn.ModuleList()
        hidden_channels_reversed = list(reversed(hidden_channels))
        kernel_sizes_reversed = list(reversed(kernel_sizes))
        
        current_channels = hidden_channels[-1]*2
        
        for i in range(self.levels):
            self.decoder_blocks.append(
                DecoderBlock(
                    current_channels,
                    hidden_channels_reversed[i],
                    kernel_sizes_reversed[i]
                )
            )
            current_channels = hidden_channels_reversed[i]

        # Final convolution
        self.final = nn.Sequential(
            nn.Conv2d(hidden_channels[0], out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid()
        )

    def fuse_features(self, features_list):
        """Fuse features from different frequencies using the specified fusion type"""
        if self.fusion_type == 'max':
            # Stack features along a new dimension
            stacked_features = torch.stack(features_list)  # [num_freqs, batch, channels, height, width]
            
            # Get absolute values for comparison
            abs_features = torch.abs(stacked_features)
            
            # Find indices of maximum absolute values
            max_indices = torch.argmax(abs_features, dim=0)  # [batch, channels, height, width]
            
            # Create index tensors for gathering
            num_freqs, batch_size, channels, height, width = stacked_features.shape
            
            # Create a meshgrid of indices for the non-frequency dimensions
            b_indices, c_indices, h_indices, w_indices = torch.meshgrid(
                torch.arange(batch_size, device=stacked_features.device),
                torch.arange(channels, device=stacked_features.device),
                torch.arange(height, device=stacked_features.device),
                torch.arange(width, device=stacked_features.device),
                indexing='ij'
            )
            
            # Gather the values using the indices
            result = stacked_features[max_indices, b_indices, c_indices, h_indices, w_indices]
            
            return result
        else:  # mean
            return torch.mean(torch.stack(features_list), dim=0)

    
    # def forward(self, x):
    #     # Store skip connections
    #     skips = []

    #     # Encoder path
    #     for encoder_block in self.encoder_blocks:
    #         x, skip = encoder_block(x)
    #         skips.append(skip)

    #     # Bridge
    #     x = self.bridge(x)

    #     # Decoder path
    #     for i, decoder_block in enumerate(self.decoder_blocks):
    #         skip = skips[-(i+1)]
    #         x = decoder_block(x, skip)

    #     # Final convolution
    #     return self.final(x)
    
    def forward(self, x):
        # x shape: [batch_size, num_frequencies, channels, height, width]
        batch_size, num_frequencies = x.shape[0], x.shape[1]
        
        # Process each frequency through the encoder and bridge separately
        bridge_features_list = []
        encoded_skips_list = []
        
        for freq in range(num_frequencies):
            freq_input = x[:, freq]  # [batch_size, channels, height, width]
            skips = []
            
            # Encoder path for this frequency
            freq_x = freq_input
            for encoder_block in self.encoder_blocks:
                freq_x, skip = encoder_block(freq_x)
                skips.append(skip)
            
            # Pass through bridge for each frequency
            freq_x = self.bridge(freq_x)
            bridge_features_list.append(freq_x)
            encoded_skips_list.append(skips)
        
        # Fuse features after the bridge
        x = self.fuse_features(bridge_features_list)
        
        # Fuse skip connections from different frequencies
        fused_skips = []
        for skip_idx in range(len(encoded_skips_list[0])):
            skip_to_fuse = [skips[skip_idx] for skips in encoded_skips_list]
            fused_skips.append(self.fuse_features(skip_to_fuse))
        
        # Decoder path
        for i, decoder_block in enumerate(self.decoder_blocks):
            skip = fused_skips[-(i+1)]
            x = decoder_block(x, skip)
        
        # Final convolution
        return self.final(x)

    def freeze_encoder(self):
        for param in self.encoder_blocks.parameters():
            param.requires_grad = False

    def freeze_decoder(self):
        for param in self.decoder_blocks.parameters():
            param.requires_grad = False

    def freeze_bridge(self):
        for param in self.bridge.parameters():
            param.requires_grad = False

    def freeze_final(self):
        for param in self.final.parameters():
            param.requires_grad = False
            
if __name__ == '__main__':
    # Note: For 64x64 input, use max 5 encoder levels to avoid 1x1 spatial dims at bridge
    # 64 -> 32 -> 16 -> 8 -> 4 -> 2 (5 levels, bridge gets 2x2)
    model = UNet(fusion_type='mean', hidden_channels=[16, 32, 64, 128, 256], kernel_sizes=[3, 3, 3, 3, 3])
    # Create input with shape [batch_size, num_frequencies, channels, height, width]
    x = torch.randn(16, 3, 2, 64, 64)  # 16 samples, 3 frequencies, 2 channels, 64x64 resolution
    y = model(x)
    # display the model
    print(model)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")