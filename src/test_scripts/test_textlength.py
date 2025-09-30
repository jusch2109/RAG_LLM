from datasets import load_dataset
import numpy as np
from transformers import AutoTokenizer

'''
This script gets the maximal length of any sample.
'''

# Lade das Dataset
dataset = load_dataset("json", data_files="./resource/GermanQuAD_modified/GermanQuAD_prompts_train.json")

tokenizer = AutoTokenizer.from_pretrained("dbmdz/german-gpt2", model_max_length=1024)

# preprocess dataset
def tokenize(samples):
        # tokenize the prompt text -> when training on cluster, move padding to data_collator
        return tokenizer(samples["text"], truncation=True)

# apply tokenizer and remove all columns expect the output of the tokenizer
dataset["train"] = dataset["train"].map(tokenize, batched=True, remove_columns=dataset["train"].column_names)


# Funktion, um die Länge des Textes zu berechnen
def get_text_length(example):
    return {"text_length": len(example["input_ids"])}

# Wende die Funktion auf das Dataset an, um die Längen zu berechnen
dataset = dataset["train"].map(get_text_length)

# Finde die maximale Länge
max_length = max(dataset["text_length"])

print(f"Die längste Textlänge im Dataset beträgt: {max_length}")