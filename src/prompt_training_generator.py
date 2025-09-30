'''
This script is used to generate the prompts for training out of the modified data set
'''

import pandas as pd
import json

def create_prompt_string_with_answer(question: str, paragraphs: list, answer: str, is_impossible: bool, truth: int = 0) -> str:
    result_string = f'Q: {question}' + "\n" + "#####"
    for idx, paragraph in enumerate(paragraphs):
        result_string += f"\n \n [{idx + 1}] {paragraph} \n -----"
    result_string = result_string[:-5]
    if(is_impossible):
        result_string += f"\n ##### \n A: {answer}"
    else:
        result_string += f"\n ##### \n A: {answer} [{truth + 1}]"
    return result_string



if __name__ == "__main__":
    DATA_PATH_QA = "./resource/GermanQuAD_modified/GermanQuAD_extended_answers_train.json"
    DATA_PATH_CONTEXT = "./resource/GermanQuAD_modified/GermanQuAD_paragraphs_train.json"
    DATA_PATH_PROMPTS = "./resource/GermanQuAD_modified/GermanQuAD_prompts_extended_answers_train.json"
    ONLY_SHORT = True

    germanQuAD_modified = pd.read_json(DATA_PATH_QA, encoding='utf-8')

    with open(DATA_PATH_CONTEXT, 'r', encoding='utf-8') as f:
        context = json.load(f)
    context = {entry['document_id']: entry['context'] for entry in context}


    with open(DATA_PATH_PROMPTS, 'w', encoding='utf-8') as f:
        for idx, question in germanQuAD_modified.iterrows():
            if not (ONLY_SHORT and question["answer_category"] == "LONG"):
                paragraph_list = [context[int(key)] for key in question["paragraph : num_words_in_answer"].keys()]
                if not question["is_impossible"]:
                    index_truth = list(question["paragraph : num_words_in_answer"].keys()).index(str(question["document_id_truth"]))
                f.write("{ \n \"text\": \" " + create_prompt_string_with_answer(question["question"], paragraph_list, question["answer"], question["is_impossible"], index_truth).replace("\n", "\\n").replace("\"", "\\\"").replace("\\^","\\\\^") +" \" \n }, \n\n")     


    # delete last comma
    with open(DATA_PATH_PROMPTS, 'r', encoding='utf-8') as file:
        inhalt = file.read()

    neuer_inhalt = inhalt[:-4]

    with open(DATA_PATH_PROMPTS, 'w', encoding='utf-8') as file:
        file.write("[ \n")
        file.write(neuer_inhalt)
        file.write("\n ]")

