'''
This script is used to generate the prompts for testing out of the modified data set
'''

import pandas as pd
import json


def create_prompt_string_without_answer(question: str, paragraphs: list) -> str:
    result_string = f'Q: {question}' + "\n" + "#####"
    for idx, paragraph in enumerate(paragraphs):
        result_string += f"\n \n [{idx + 1}] {paragraph} \n -----"
    result_string = result_string[:-5]
    result_string += f"\n ##### \n A:"

    return result_string

if __name__ == "__main__":
    
    DATA_PATH_QA = "./resource/GermanQuAD_modified/GermanQuAD_modified_test.json"
    DATA_PATH_CONTEXT = "./resource/GermanQuAD_modified/GermanQuAD_paragraphs_test.json"
    DATA_PATH_PROMPTS = "./resource/GermanQuAD_modified/GermanQuAD_prompts_test.json"
    ONLY_SHORT = True

    germanQuAD_modified = pd.read_json(DATA_PATH_QA, encoding='utf-8')

    with open(DATA_PATH_CONTEXT, 'r', encoding='utf-8') as f:
        context = json.load(f)
    context = {entry['document_id']: entry['context'] for entry in context}


    for idx, question in germanQuAD_modified.iterrows():
            if not (ONLY_SHORT and question["answer_category"] == "LONG"):
                paragraph_list = [context[int(key)] for key in question["paragraph : num_words_in_answer"].keys()]
                if not question["is_impossible"]:
                    index_truth = list(question["paragraph : num_words_in_answer"].keys()).index(str(question["document_id_truth"]))
                    germanQuAD_modified.loc[idx, "answer"] = germanQuAD_modified.loc[idx, "answer"] + f" [{index_truth + 1}]"
                germanQuAD_modified.loc[idx, "prompt_without_answer"] = create_prompt_string_without_answer(question["question"], paragraph_list).replace("\n", "\\n").replace("\"", "\\\"").replace("\\^","\\\\^")
            else: 
                germanQuAD_modified.drop(idx, inplace=True)


germanQuAD_modified = germanQuAD_modified[['prompt_without_answer', 'answer']]

# save new datasets
germanQuAD_modified.to_json(DATA_PATH_PROMPTS, orient='records', indent=4, force_ascii=False)


