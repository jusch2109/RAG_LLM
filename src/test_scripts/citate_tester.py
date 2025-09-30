import pandas as pd
import numpy as np
import json

'''
This script tests the if the answers given are direct citations
'''

DATA_PATH = "../../resource/GermanQuAD/GermanQuAD_train.json"

# list of paragraphs with corresponding questions
germanQuAD = pd.Series(pd.read_json(DATA_PATH)['data'])
germanQuAD = germanQuAD.apply(lambda x: x['paragraphs'][0])

context = pd.DataFrame(germanQuAD.apply(lambda x: {'document_id': x['document_id'], 'context': x['context']}).tolist())

short_citations = 0
long_citations = 0
short_non_citations = 0
long_non_citations = 0


# iterate through all answers
for idx_df in range(len(germanQuAD)):
    for idx_question, question in enumerate(germanQuAD[idx_df]['qas']):
        for idx_answer, answer in enumerate(question['answers']):
            if answer["answer_category"] == "SHORT":
                if answer["text"] in germanQuAD[idx_df]["context"]:
                    short_citations += 1
                else:
                    short_non_citations += 1
            if answer["answer_category"] == "LONG":
                if answer["text"] in germanQuAD[idx_df]["context"]:
                    long_citations += 1
                else:
                    long_non_citations += 1

print(f"short citations = {short_citations}")
print(f"short none citations = {short_non_citations}")
print(f"long citations = {long_citations}")
print(f"long none citations = {long_non_citations}")