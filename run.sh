cd/home/ktrikha2/sackv
PYTHONPATH=. python -m offline.train_evictor all --musique-path offline/data/musique_s.json --sample-size 10 --tokenizer-name gpt2 --model-name gpt2 --embed-model sentence-transformers/all-MiniLM-L6-v2 --strategy retrieval --model-type logreg --device cpu
