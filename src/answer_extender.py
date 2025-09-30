from ollama import Client
import pandas as pd
import json
from tqdm.auto import tqdm

'''
Thios script replaces the short answers in German_QuAD with whole sentences.
'''

DATA_PATH_QA_TRAIN = "./resource/GermanQuAD_modified/GermanQuAD_modified_train.json"
DATA_PATH_QA_TEST = "./resource/GermanQuAD_modified/GermanQuAD_modified_test.json"
HOST = 'http://10.85.10.56:11434'
MODEL = "llama3.1"

germanQuAD_modified_train = pd.read_json('./resource/GermanQuAD_modified/GermanQuAD_modified_train.json', encoding = 'utf-8')
germanQuAD_modified_test = pd.read_json('./resource/GermanQuAD_modified/GermanQuAD_modified_test.json', encoding = 'utf-8')

client = Client(host=HOST)

prompt_template = "Ich habe im folgenden eine Frage und eine stichpunktartige Antwort. Bitte erzeuge aus der Antwort einen vollständigen Satz. Dichte nichts hinzu und schreibe nichts außer dem Antwortsatz."

# replaces answer by the answer given by chatgpt
def answer_extender(dataset, model, prompt_template):
  for idx, question in tqdm(dataset.iterrows()):
    if not (question["answer_category"] == "LONG" or question["is_impossible"]):
      prompt = prompt_template + "\n Frage: " + question["question"] + "\n Antwort: " + question["answer"]
      response = client.chat(model=MODEL, messages=[
        {"role": "system", "content": "Du bist ein Textgenerator, der aus stichpunktartigen Antworten ganze Sätze bildet."},
        {"role": "user", "content": f"{prompt}"}
      ])
      dataset.loc[idx, "answer"] = response['message']['content']

  return dataset

# replace answers with whole sentences
germanQuAD_modified_extended_test = answer_extender(germanQuAD_modified_test, model=MODEL, prompt_template=prompt_template)
germanQuAD_modified_extended_train = answer_extender(germanQuAD_modified_train, model=MODEL, prompt_template=prompt_template)


# save new datasets
germanQuAD_modified_train.to_json('./resource/GermanQuAD_modified_extended/GermanQuAD_extended_answers_train.json', orient='records', indent=4, force_ascii=False)
germanQuAD_modified_test.to_json('./resource/GermanQuAD_modified_extended/GermanQuAD_extended_answers_test.json', orient='records', indent=4, force_ascii=False)
