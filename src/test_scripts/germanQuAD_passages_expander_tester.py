import spacy
import pandas as pd
import numpy as np
import json
from tqdm.auto import tqdm

'''
This script tests the germanQuAD_passages_expander.py scripts
'''

DATA_PATH = "././resource/GermanQuAD_modified/GermanQuAD_modified_test.json"
DATA_PATH_CONTEXT = "././resource/GermanQuAD_modified/GermanQuAD_paragraphs_test.json"

# configure tqdm
tqdm.pandas()

# list of paragraphs with corresponding questions
germanQuAD_modified = pd.read_json(DATA_PATH)
context = pd.read_json(DATA_PATH_CONTEXT)

# german model of spacy
ger_spacy = spacy.load("de_core_news_sm")

number_of_paragraphs = [0, 0, 0, 0, 0, 0]
number_of_truth_missing = 0

counter_paragraph_contains_answer = 0
counter_paragraphs = 0
counter_impossible = 0
number_of_words = 0
number_of_context_doubled = 0


for idx_df in tqdm(range(len(germanQuAD_modified))):
    current_sample = germanQuAD_modified.iloc[idx_df]
    if current_sample["is_impossible"] == True:
        counter_impossible += 1

    number_of_paragraphs[len(current_sample["paragraph : num_words_in_answer"])-1] += 1

    if not str(current_sample["document_id_truth"]) in current_sample["paragraph : num_words_in_answer"].keys():
        number_of_truth_missing += 1

    int_keys = [int(key) for key in current_sample["paragraph : num_words_in_answer"].keys()]
    if len(int_keys) != len(np.unique(int_keys)):
        number_of_context_doubled += 1

    for key in current_sample["paragraph : num_words_in_answer"].keys():
        if key != current_sample["document_id_truth"]:
            counter_paragraphs += 1
            number_of_words += current_sample["paragraph : num_words_in_answer"][key]
            if not current_sample["is_impossible"] and key != str(current_sample['document_id_truth']) and current_sample["paragraph : num_words_in_answer"][key] == current_sample["paragraph : num_words_in_answer"][str(current_sample["document_id_truth"])]:
                counter_paragraph_contains_answer += 1
                #print(f"{current_sample['paragraph : num_words_in_answer']} \n truth: {current_sample['document_id_truth']} \n key: {key} \n answer: {current_sample['answer']}\n\n\n")

print(f"Lenth of the dataset: {len(germanQuAD_modified)}")
print(f"Total numbers of answers, wich occure in another paragraph: {counter_paragraph_contains_answer}")
print(f"Probability of paragraphs: {np.array(number_of_paragraphs)/np.sum(number_of_paragraphs)}")
print(f"Average number of words matching: {np.array(number_of_words)/counter_paragraphs}")
print(f"Number of missing truths: {number_of_truth_missing}")
print(f"Probability of impossible questions truths: {counter_impossible/len(germanQuAD_modified)}")
print(f"Number of times, a paragraph occures multiple times in the context dict: {number_of_context_doubled}")