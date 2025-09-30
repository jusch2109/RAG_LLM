# MLPROJECT_LLMRAG

## Überblick

**MLPROJECT_LLMRAG** ist ein Machine-Learning-Projekt, einen datensatz erstellt und das ein Large Language Model (LLM) für die Verwendungszweck Retrieval-Augmentation Generation (RAG) finetuned. Das Projekt bietet Funktionen für das Training und die Evaluierung von Modellen. 
## Verzeichnisstruktur

- **`Dockerfile`**: Enthält das Skript, um einen Docker-Container mit allen Abhängigkeiten zu erstellen.
- **`requirements.txt`**: Liste der Python-Abhängigkeiten, die zum Ausführen des Projekts erforderlich sind.
- **`train.yaml`**: Konfigurationsdatei für einen Job für das Training. Kann auf dem Cluster der Uni Würzburg ausgeführt werden.
- **`evaluate.yaml`**: Konfigurationsdatei für einen Job für die Evaluierung des Modells. Kann auf dem Cluster der Uni Würzburg ausgeführt werden.
- **`evaluation_results/`**: Enthält Textdateien mit den Ergebnissen der Evaluierung der trainierten Modelle. Jede Datei dokumentiert die Leistung eines Modells.
- **`models/`**: Hier werden die gefinetuneten Modelle und Checkpoints gespeichert.
- **`resource/`**:
  - **`GermanQUAD/`**: Enthält den originalen GermanQuaD-Datensatz.
  - **`GermanQUAD_modified/`**: Enthält eine modifizierte Version des GermanQuaD-Datensatzes.
  - **`GermanQUAD_modified_extended/`**: Enthält den modifizierten GermanQuaD-Datensatz mit ausformulierten Antworten.
- **`src/`**: Beinhaltet den Quellcode für das Training und die Evaluierung des Modells, einschließlich der Dateien `train.py` und `evaluate.py`.

## Ordnerbeschreibung

- **evaluation_results**: Hier sind Textdateien abgelegt, die die Ergebnisse der Evaluierung der trainierten Modelle enthalten. Diese Dateien dokumentieren die Leistung der Modelle anhand verschiedener Metriken.
  
- **models**: Dieser Ordner enthält die gespeicherten gefinetuneten Modelle, die während des Trainingsprozesses erstellt wurden.

- **resource**: Dieser Ordner enthält die Datensätze, die für das Training und die Evaluierung verwendet werden.
  - **GermanQUAD**: Enthält den originalen GermanQuaD-Datensatz.
  - **GermanQUAD_modified**: Hier ist eine modifizierte Version des GermanQuaD-Datensatzes gespeichert.
  - **GermanQUAD_modified_extended**: Hier befindet sich der modifizierte GermanQuaD-Datensatz mit ausformulierten Antworten.

- **src**: Enthält die eigentlichen Skripte
  - **test_scripts**: Enthält einige Skripte um Informationen über den datensatz o.Ä. zu bekommen.
  - **answer_extender.py**: Verwendet llama 3.1 um die stichpunktartigen Antworten in GermanQuAD_modified durch ganze Sätze zu ersetzen
  - **germanQuAD_passages_expender.py**: Fügt jeder Antwort in GermanQuAD mehr Textabschnitte hinzu, auch wenn diese eventuell nicht die Antwort enthalten. AUßerdem strukturiert es den datensatz neu.
  - **model_evaluator.py**: Evaliuiert ein Model. Hierfür verwendet es GLEU und überprüft die Zitatierung. Die Ergebnisse werden in einer datei abgespeichert.
  - **model_trainer.py**: Trainiert ein Model.
  - **promp_test_generator.py**: Erstellt Prompts aus dem modifizierten GermanQuAD Datensatz. Die Antwort wird dabei extra gespeichert, damit sie später mit der generierten Antwort verglichen werden kann.
  - **prompt_train_generator.py**: Erstellt Prompts aus dem modifizierten GermanQuAD Datensatz. Die Antwort wird dabei dem Prompt angehängt, um Modelle auf den Texten trainieren zu könen.

## Vorraussetzung
Das Projekt sollte in einer Umgebung ausgführt werden, welche die Requirements zur Verfügung stellt. Alternativ kann über die Dockerfile ein Container gebaut werden. Der Container, der über FROM gezogen wird, ist aber nicht öffentlich zugänglich.

## Verwendung
Der Ablauf ist folgender:
- Über germanQuAD_passages_expander.py den datensatz GermanQuAD umstrukturoieren.
- Evtl. answer_extender.py verwenden umd ei Antworten auszuformulieren.
- Mit prompt_train_generator.py und promp_test_generator.py den eigentlichen Trainings- und Testdatensatz abeuen.
- Mit model_trainer.py ein Model finetunen.
- Mit model_evaluator.py das Model evaluieren.