import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import (
AutoTokenizer,
AutoModelForSequenceClassification,
TrainingArguments,
Trainer,
DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, f1_score

# Model

MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"

# Data

train_df = pd.read_csv("../datasets/processed/train.csv")
val_df = pd.read_csv("../datasets/processed/val.csv")

train_df = train_df[["claim", "label_encoded"]]
val_df = val_df[["claim", "label_encoded"]]

train_df.columns = ["text", "label"]
val_df.columns = ["text", "label"]

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

# Tokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )

train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Model

model = AutoModelForSequenceClassification.from_pretrained(
MODEL_NAME,
num_labels=3
)

# Metrics

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="weighted")
    }

# Training

training_args = TrainingArguments(
output_dir="./classifier_results",
eval_strategy="epoch",
save_strategy="epoch",
learning_rate=2e-5,
per_device_train_batch_size=8,
per_device_eval_batch_size=8,
num_train_epochs=4,
weight_decay=0.01,
logging_dir="./logs",
load_best_model_at_end=True,
save_total_limit=2
)

trainer = Trainer(
model=model,
args=training_args,
train_dataset=train_dataset,
eval_dataset=val_dataset,
tokenizer=tokenizer,
data_collator=data_collator,
compute_metrics=compute_metrics
)

trainer.train()

trainer.save_model("./mental_health_classifier")
tokenizer.save_pretrained("./mental_health_classifier")

print("Training completed successfully!")
print("Model saved in ./mental_health_classifier")
