#FROM pytorch/pytorch:2.2.2-cuda11.8-cudnn8-devel
FROM ls6-stud-registry.informatik.uni-wuerzburg.de/studschneller/mlproject_llmrag:0.0.3

COPY ./requirements.txt /workspace/
RUN conda install --y pip
RUN pip install  -r /workspace/requirements.txt

# Run a test if the container has all dependencies
RUN python -c "import torch, spacy, numpy, pandas, tqdm, transformers, datasets, ollama, evaluate, nltk"