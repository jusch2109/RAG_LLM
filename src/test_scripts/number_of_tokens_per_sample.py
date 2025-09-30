from datasets import load_dataset

'''
This script calculates the average characters per prompt
'''

# load dataset
dataset_train = load_dataset("json", data_files="./resource/GermanQuAD_modified/GermanQuAD_prompts_train.json")
dataset_test = load_dataset("json", data_files="./resource/GermanQuAD_modified/GermanQuAD_prompts_test.json")

dataset_train_extended_answers = load_dataset("json", data_files="./resource/GermanQuAD_modified_extended/GermanQuAD_prompts_extended_answers_train.json")
dataset_test_extended_answers = load_dataset("json", data_files="./resource/GermanQuAD_modified_extended/GermanQuAD_prompts_extended_answers_test.json")

# Funktion, um die durchschnittliche Länge der Texte in einem Dataset zu berechnen
def calculate_avg_text_length(dataset, text_column):
    # Erstelle eine Liste der Textlängen für die gegebene Spalte
    text_lengths = [len(text) for text in dataset[text_column]]
    # Berechne den Durchschnitt der Längen
    avg_length = sum(text_lengths) / len(text_lengths)
    return avg_length

# Gebe den Namen der Spalte an, die den Text enthält (z.B. "prompt" oder "answer")
text_column = "text"  # Passe dies an, je nachdem wie die Spalte in deinem Dataset heißt
text_column_test = "prompt_without_answer"

# Berechne die durchschnittliche Textlänge für jeden Datensatz
avg_length_train = calculate_avg_text_length(dataset_train['train'], text_column)
avg_length_test = calculate_avg_text_length(dataset_test['train'], text_column_test)

avg_length_train_extended = calculate_avg_text_length(dataset_train_extended_answers['train'], text_column)
avg_length_test_extended = calculate_avg_text_length(dataset_test_extended_answers['train'], text_column_test)

print(f"Durchschnittliche Textlänge im Training: {avg_length_train}")
print(f"Durchschnittliche Textlänge im Test: {avg_length_test}")
print(f"Durchschnittliche Textlänge im erweiterten Training: {avg_length_train_extended}")
print(f"Durchschnittliche Textlänge im erweiterten Test: {avg_length_test_extended}")

