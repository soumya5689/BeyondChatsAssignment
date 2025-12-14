## Evaluate LLM - improved evaluator (README)

Files:
- evaluate_llm.py         # the evaluator script
- sample_inputs/          # your input folder
  - sample-chat-conversation-01.json
  - sample_context_vectors-01.json  # original (messy)
  - sample_context_vectors_clean.json  # new cleaned file

### 1) Save the new cleaned context
Save the JSON content I provided earlier as:
`sample_inputs/sample_context_vectors_clean.json`

### 2) Install dependencies

Basic (no embeddings):
> pip install --upgrade pip
> pip install numpy==1.25.4  scikit-learn

If you want embeddings (recommended for real similarity):
> pip install sentence-transformers

**Note about numpy/scipy**: if you see errors like `ModuleNotFoundError: No module named 'numpy.exceptions'` or SciPy warnings, it's usually due to incompatible numpy/scipy versions. Using `numpy==1.25.4` and a modern `scikit-learn` (1.3.x) usually helps.

### 3) Run evaluator (BOW similarity - fast, no extra deps)
From project root:
> python evaluate_llm.py --conv sample_inputs/sample-chat-conversation-01.json --ctx sample_inputs/sample_context_vectors_clean.json --out report.json

### 4) Run evaluator (embeddings similarity - better)
After installing sentence-transformers:
> python evaluate_llm.py --conv sample_inputs/sample-chat-conversation-01.json --ctx sample_inputs/sample_context_vectors_clean.json --out report.json --use-emb

### 5) Reduce hallucination penalty (smooth)
If you want to be less strict about hallucination (for noisy contexts), use `--reduce-hallu 0.5` (50% of original penalty):
> python evaluate_llm.py --conv sample_inputs/sample-chat-conversation-01.json --ctx sample_inputs/sample_context_vectors_clean.json --out report.json --reduce-hallu 0.5

### 6) Output
The script prints a JSON report and writes `report.json` if `--out` provided.

