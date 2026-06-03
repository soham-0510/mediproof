from transformers import (
AutoTokenizer,
AutoModelForSequenceClassification
)

import torch

MODEL_PATH = "./mental_health_classifier"

tokenizer = AutoTokenizer.from_pretrained(
MODEL_PATH
)

model = AutoModelForSequenceClassification.from_pretrained(
MODEL_PATH
)

labels = {
0: "False",
1: "Misleading",
2: "True"
}

claim = "Professional treatment can help people with anxiety disorders"

inputs = tokenizer(
claim,
return_tensors="pt",
truncation=True,
padding=True
)

with torch.no_grad():
	outputs = model(**inputs)

prediction = torch.argmax(
outputs.logits,
dim=1
).item()

print("Claim:", claim)
print("Prediction:", labels[prediction])
