# Benchmarking Large Language Models for Knowledge Graph Extraction from Turkish Financial Legal Texts

Source compilations, benchmark input, code, final knowledge graphs and reference-based evaluation data accompanying the paper of the same title.

## `source/`

finansal_mevzuat_72.pdf: the three-page payment/electronic-money legislation reference list.
finansal_mevzuat_2.pdf: the four-page list for banks and other financial institutions.
benchmark_input.txt: the exact text processed by all models (2,813 characters, extracted from
finansal_mevzuat_72.pdf; SHA-1 8cdd29323f425eaa24327b63602101c43cbc324d). Character substitutions
from PDF text extraction (for example "=" for "i") are part of the input and were not corrected.

## `knowledge_graphs/`

13 JSON files. additional_*.json are the six additional executions (Appendix A, Table A1; scored in
Section 5.4). historical_*.json are the archived graphs behind Table I; their input correspondence
could not be verified. All are candidate model outputs, not validated reference graphs.

## `code/pipeline/`

Snapshot of the extraction pipeline used for the additional executions (chunking, prompts, LLM
calls, entity standardization, relationship inference, export) and compare_models_kg.py, which
computes the Quality Score, Diversity and Associative % statistics defined in Section 3.4.
The pipeline is a modified version of the open-source project
https://github.com/robert-mcdermott/ai-knowledge-graph (Apache License 2.0; see LICENSE).

## `code/additional_run/`

run_benchmark.py, run_local_models.py, audit_results.py: the scripts that produced and audited the
six additional executions. dependencies.lock.txt lists the installed package versions.
API keys are read from OPENAI_API_KEY and GOOGLE_API_KEY (environment, or a .env file in the folder
named by KG_CREDENTIALS_DIR).

## `code/reference_evaluation/`

Scripts for Section 5.4: build_reference.py (rule-derived reference from the input layout),
match_candidates.py (model-based matching; prompt included), score_silver.py (precision, recall,
F1; Table II), score_extras.py (extracted-only and endpoint-level breakdowns; Table III).
Data: reference_silver.json (the 78 rule-derived reference facts; not reviewed by a legal expert),
triple_index.json (the 1,061 distinct output triples and the graphs they occur in),
matches/ (the decision of each matcher for every triple, and the consensus table),
silver_prf_results.json, silver_prf_table.csv and silver_prf_extras.json (the reported values).
Only the six additional executions are scored; the historical graphs are excluded because their
input correspondence could not be verified.
build_reference.py, score_silver.py and score_extras.py run offline on these files and reproduce
Tables II and III; match_candidates.py calls the two hosted models and needs API keys.

## Not included

Per-run intermediate outputs (raw model responses, caches, logs) and the unfinished expert
annotation materials are not included.

## License

Apache License 2.0 (LICENSE).
