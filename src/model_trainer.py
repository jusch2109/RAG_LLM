from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import load_dataset

'''
This script does the finetuning of a model
'''

DATASET = "../resource/GermanQuAD_modified/GermanQuAD_prompts_train.json"
MODEL = "dbmdz/german-gpt2"
TOKENIZER = MODEL
OUTPUT_DIR = "../models/german-gpt2"
EPOCHS = 5

# load model, tokenizer and evaluator
model = AutoModelForCausalLM.from_pretrained(MODEL)
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)



# load dataset
dataset = load_dataset("json", data_files=DATASET)

# set padding token
tokenizer.add_special_tokens({'pad_token': '[PAD]'})

# needed for running on gpu
model.resize_token_embeddings(len(tokenizer))

# preprocess dataset
def tokenize(samples):
        # tokenize the prompt text -> when training on cluster, move padding to data_collator
        tokenized_sample = tokenizer(samples["text"], truncation=True)
        tokenized_sample["input_ids"] = [s+[tokenizer.eos_token_id] for s in tokenized_sample["input_ids"]]
        tokenized_sample["attention_mask"] = [s+[1] for s in tokenized_sample["attention_mask"]]
        return tokenized_sample

# apply tokenizer and remove all columns expect the output of the tokenizer
dataset["train"] = dataset["train"].map(tokenize, batched=True, remove_columns=dataset["train"].column_names)



train_dataset = dataset["train"].shuffle(seed=42)

# define data collator: important for crating batches, padding and building the labels
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

print("Starting training!")

args =  TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        save_strategy="epoch",
        save_total_limit=3,
        fp16=True
)

trainer = Trainer(
        model=model, 
        args=args, 
        train_dataset=train_dataset, 
        tokenizer=tokenizer, 
        data_collator=data_collator
)

trainer.train()