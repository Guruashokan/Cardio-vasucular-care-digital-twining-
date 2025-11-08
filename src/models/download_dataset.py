import pandas as pd
import os

# Create data directory
data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
os.makedirs(data_dir, exist_ok=True)

# Verified open dataset (DataScienceDojo public GitHub)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/HeartDisease.csv"

save_path = os.path.join(data_dir, "heart.csv")

print("📥 Downloading Heart Disease UCI dataset...")

# Directly load dataset from URL
df = pd.read_csv(url)
print(f"✅ Downloaded dataset successfully with shape: {df.shape}")
print(df.head())

# Save to local folder
df.to_csv(save_path, index=False)
print(f"💾 Saved dataset to: {save_path}")
