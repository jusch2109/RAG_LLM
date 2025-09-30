import spacy
import pandas as pd
import numpy as np
import json
from tqdm.auto import tqdm

'''
This script adds more paragraphs to each question even if they may not contain the answer.
Additionally, it structurs the dataset differenty. 
'''

def transform_row(row):
    answer = row['answers'][0]
    return {
        "question": row['question'],
        "question_id": row['id'],
        "answer_id": answer['answer_id'],
        "answer": answer['text'],
        "answer_start": answer['answer_start'],
        "answer_category": answer['answer_category'],
        "paragraph : num_words_in_answer": answer['paragraph : num_words_in_answer'],
        "document_id_truth": answer['document_id_truth'],
        "is_impossible": row['is_impossible']
    }

# Array of various length with sum = 1
# Probability describes [1 Paragraphs, 2 Paragraph, ...., n Paragraphs]
PROBABILITY_PASSAGES = [0.1, 0.2, 0.7, 0.0, 0.0, 0.0]
# Probability, the truth document gets deleted
PROBABILITY_IMPOSSIBLE = 0.01
DATA_PATH = "./resource/GermanQuAD/GermanQuAD_test.json"

# configure tqdm
tqdm.pandas()

# list of paragraphs with corresponding questions
germanQuAD = pd.Series(pd.read_json(DATA_PATH)['data'])
germanQuAD = germanQuAD.apply(lambda x: x['paragraphs'][0])
germanQuAD_modified = germanQuAD.copy()

# german model of spacy
ger_spacy = spacy.load("de_core_news_sm")
# create dataframe containing the document ids and text for each paragraph
context = pd.DataFrame(germanQuAD.apply(lambda x: {'document_id': x['document_id'], 'context': x['context']}).tolist())

# lemmatize the data
print("Starting lemmatizing!")

lemmatized_context = context.copy()
for idx_df in tqdm(range(lemmatized_context.shape[0])):

    # let the spacy model process the current paragraph
    doc = ger_spacy(lemmatized_context.at[idx_df, 'context'])

    # take the lemmatized tokens
    lemmatized_context.at[idx_df, 'context'] = ' '.join([x.lemma_ for x in doc])
    #lemmatized_context.at[idx_df, 'context'] = [x.lemma_ for x in doc]

print("Finished lemmatizing!")

# iterate through all answers
for idx_df in tqdm(range(len(germanQuAD_modified))):
    for idx_question, question in enumerate(germanQuAD_modified[idx_df]['qas']):
        for idx_answer, answer in enumerate(question['answers']):
            doc = ger_spacy(answer['text'])
            lemmatized_answer = [x.lemma_ for x in doc if not x.is_stop and not x.is_punct]

            # create dict of form { ID : number of word matching with answer}
            paragraphs_all = {}
            # check for all contexts how many tokens of the answer they contain
            for idx_context in range(lemmatized_context.shape[0]):
                counter = 0
                for token in np.unique(lemmatized_answer):
                    if token in lemmatized_context.at[idx_context, 'context']:
                        counter += 1

                if lemmatized_context.at[idx_context, 'document_id'] != answer["document_id"]:
                    paragraphs_all[lemmatized_context.at[idx_context, 'document_id']] = counter


            # get random number of paragraphs, where probabilities are defined above
            interval_probability_paragraphs = np.cumsum(PROBABILITY_PASSAGES)
            number_of_paragraphs = np.searchsorted(interval_probability_paragraphs, np.random.rand(), side='left')
            # paragraphs assigned to answer
            paragraphs_data = {}
            for i in range(number_of_paragraphs):

                # choose random paragraph with maximum matching words
                keys = np.array(list(paragraphs_all.keys()), dtype=str)
                values = np.array(list(paragraphs_all.values()), dtype=float)
                highest_matching_number = max(values)
                paragraphs_highest_matching = keys[values == highest_matching_number].tolist()

                document_id = np.random.choice(paragraphs_highest_matching)
                matching_words = paragraphs_all.pop(int(document_id))
                if not document_id in paragraphs_data.keys():
                    paragraphs_data[document_id] = matching_words


            # add "Truth" to paragraphs
            if np.random.rand() <= PROBABILITY_IMPOSSIBLE:
                germanQuAD_modified[idx_df]['qas'][idx_question]["is_impossible"] = True
                germanQuAD_modified[idx_df]['qas'][idx_question]["answers"][idx_answer]["text"] = "Leider kann ich diese Frage anhand der verfügbaren Daten nicht beantworten."
            else:
                paragraphs_data[int(answer["document_id"])] = len(np.unique(lemmatized_answer))



            # add paragraphs to data in a shuffeled way
            # Schlüssel extrahieren und mischen
            keys_shuffled = list(paragraphs_data.keys())
            np.random.shuffle(keys_shuffled)
            germanQuAD_modified[idx_df]['qas'][idx_question]["answers"][idx_answer]["paragraph : num_words_in_answer"] = {key: paragraphs_data[key] for key in keys_shuffled}

            # rename "document_id"
            germanQuAD_modified[idx_df]['qas'][idx_question]["answers"][idx_answer]["document_id_truth"] = germanQuAD_modified[idx_df]['qas'][idx_question]["answers"][idx_answer].pop("document_id")

    # remove context and document_id, because they are saved for each answer seperatly now
    germanQuAD_modified[idx_df].pop('context')
    germanQuAD_modified[idx_df].pop('document_id')


# improve structure
germanQuAD_modified = germanQuAD_modified.apply(lambda x: x['qas'])

germanQuAD_modified = pd.DataFrame([item for sublist in germanQuAD_modified for item in sublist])
germanQuAD_modified = germanQuAD_modified.apply(transform_row, axis=1).tolist()



# saving
with open('./resource/GermanQuAD_modified/GermanQuAD_modified_test.json', 'w', encoding='utf-8') as f:
    json.dump(germanQuAD_modified, f, ensure_ascii=False, indent=4)

with open('./resource/GermanQuAD_modified/GermanQuAD_paragraphs_test.json', 'w', encoding='utf-8') as f:
    json.dump(context.to_dict(orient="records"), f, ensure_ascii=False, indent=4)

