import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("../datasets/raw/mental_health_misinformation_dataset.csv")

print("Original Shape:", df.shape)

# Remove duplicates
df = df.drop_duplicates(subset=['claim'])

# Remove nulls
df = df.dropna()

# Lowercase
df['claim'] = df['claim'].str.lower()

# Remove special characters
df['claim'] = df['claim'].apply(
    lambda x: re.sub(r'[^a-zA-Z0-9\s]', '', x)
)

# Label encoding
label_encoder = LabelEncoder()

df['label_encoded'] = label_encoder.fit_transform(df['label'])

print("\nLabel Mapping:")
for i, label in enumerate(label_encoder.classes_):
    print(f"{label} -> {i}")

# Train/Validation/Test split
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df['label_encoded'],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df['label_encoded'],
    random_state=42
)

# Save processed datasets
train_df.to_csv("../datasets/processed/train.csv", index=False)
val_df.to_csv("../datasets/processed/val.csv", index=False)
test_df.to_csv("../datasets/processed/test.csv", index=False)

print("\nDataset preprocessing completed!")

print(f"Train Size: {len(train_df)}")
print(f"Validation Size: {len(val_df)}")
print(f"Test Size: {len(test_df)}")