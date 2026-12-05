import torch
from transformers import AutoModel, AutoTokenizer

model_name = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

sentence = "Shopkeepers advanced goods to them upon credit."
inputs = tokenizer(sentence, return_tensors="pt")
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].tolist())
credit_index = tokens.index("credit")

# Read the contextual vector for the target token.
with torch.inference_mode():
    output = model(**inputs)
    credit_vector = output.last_hidden_state[0, credit_index]

print("Tokens:", tokens)
print("Target token:", tokens[credit_index])
print("Vector shape:", tuple(credit_vector.shape))
