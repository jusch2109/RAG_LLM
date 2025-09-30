from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling, pipeline
from datasets import load_dataset
import evaluate
import numpy as np

'''
This script evaluates a model on the given dataset. The results are written in a file.
'''

DATASET = "../resource/GermanQuAD_modified_extended/GermanQuAD_prompts_extended_answers_test.json"
FILE_TO_WRITE = "../metric_results_llamachen_3_extended.txt"
MODEL = "../models/llamachen_120m_3_epochs_extended/checkpoint-3867"
TOKENIZER = MODEL

with open(FILE_TO_WRITE, "a") as file:
    file.write("\n\n ################## \n Metrics llamachen_3_epochs_extended")

print("Loading Model and Tokenizer")

# load model, tokenizer and evaluator
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(TOKENIZER)

print("Loading google_bleau")

google_bleu = evaluate.load("google_bleu")

# needed for running on gpu
#model.resize_token_embeddings(len(tokenizer))

# set padding token
tokenizer.add_special_tokens({'pad_token': '[PAD]'})

# function definitions
def get_citation(s):
        s = s.strip()
        start = s.rfind('[')
        end = s.rfind(']')
        if s.endswith("Leider kann ich diese Frage anhand der verfügbaren Daten nicht beantworten."):
                return '-1'
        if start != -1 and end != -1 and start < end and s[start+1:end] != "-1":
                return s[start+1:end]
        else:
                return None

def compute_metrics(preds, labels):
        
        # calculate metric
        result_google_bleu = google_bleu.compute(predictions=preds, references=labels)

        # calculate mean of citations
        preds_citations = np.array([get_citation(pred) for pred in preds])
        labels_citations = np.array([get_citation(label) for label in labels])
        result_citation = (preds_citations == labels_citations).mean()

        return {
                "google_bleu": result_google_bleu,
                "correct_citations": result_citation
        }

print("Creating pipeline")

my_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer, device=0)

# load dataset
print("Loading dataset")
dataset = load_dataset("json", data_files=DATASET)

# preprocess dataset
def tokenize(samples):
        # tokenize the prompt text -> when training on cluster, move padding to data_collator
        return tokenizer(samples["text"], truncation=True)

# generate answers
print("Generating answers")
answers_model = my_pipeline(dataset["train"]["prompt_without_answer"], max_new_tokens=100, do_sample=False, return_full_text=False)
# get only first generated answer
answers_model = [entry[0]['generated_text'] for entry in answers_model]

labels = dataset["train"]["answer"]

# compute metrics
print("Computing metrics")

metrics = compute_metrics(answers_model, labels)

print(metrics)

with open(FILE_TO_WRITE, "a") as file:
    file.write(f"\n Google bleu: {metrics['google_bleu']},\n citations: {metrics['correct_citations']}")


