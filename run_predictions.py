import subprocess
import sys

# List of folders to process
folders = [
    "c1+", "c1-",
    "c2+", "c2-",
    "c3+", "c3-",
    "c4+", "c4-",
    "c5+", "c5-",
    "c6+", "c6-",
    "c7+", "c7-",
]

checkpoint = "./checkpoints/non_fused/data_batch_mobisys_test-loss-epoch=397-val_loss=0.044.ckpt"
config = "default"
output_base = "./dataset/data_mobisys_single_frequency"

for folder in folders:
    print(f"\n{'='*50}")
    print(f"Processing: {folder}")
    print(f"{'='*50}\n")
    
    cmd = [
        sys.executable,
        "./src/predict.py",
        f"--checkpoint={checkpoint}",
        f"--input_dir={folder}",
        f"--output_dir={output_base}/{folder}",
        f"--config={config}",
    ]
    
    result = subprocess.run(cmd)
    
    if result.returncode != 0:
        print(f"Warning: {folder} finished with return code {result.returncode}")

print("\n" + "="*50)
print("All predictions completed!")
print("="*50)

