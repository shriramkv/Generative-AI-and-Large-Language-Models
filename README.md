# Generative AI and Large Language Models: companion code

This is created jointly by Shriram K Vasudevan, Subashri Vasudevan, Arun GK and Giridhararajan R. 

## Setup
    python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Contents
| Folder | File | Book section | Needs |
|---|---|---|---|
| chapter-01 | lab-1-1-meet-the-models.ipynb (and .py) | Lab 1.1 | transformers, torch, internet |
| chapter-02 | sec_2_1_numpy_essentials.py | 2.1 | numpy |
| chapter-02 | sec_2_1_pytorch_first_model.py | 2.1 | torch |
| chapter-02 | sec_2_2_tensor_operations.py | 2.2 | numpy |
| chapter-02 | sec_2_3_softmax_entropy.py | 2.3 | numpy |
| chapter-02 | sec_2_4_autograd.py | 2.4 | torch |
| chapter-02 | sec_2_5_optimisers.py | 2.5, Table 2.7, Figure 2.5 | numpy, torch, scikit-learn |
| chapter-02 | sec_2_6_initialisation.py | 2.6, Table 2.8 | numpy |
| chapter-02 | sec_2_6_overfitting_experiment.py | 2.6, Figure 2.6 | numpy |
| chapter-02 | sec_2_7_tiny_cnn.py | 2.7, Table 2.10 | numpy, torch, scikit-learn |
| chapter-02 | sec_2_8_solved_examples.py | 2.8 | numpy |
| chapter-02 | lab-2-1-tiny-network.ipynb (and .py) | Lab 2.1 (Section 2.9) | numpy |
| chapter-03 | download_data.py | 3.2 to 3.9 | internet (5.5 MB, run this first) |
| chapter-03 | sec_3_1_preprocessing.py | 3.1, Table 3.1 | none |
| chapter-03 | sec_3_2_ngram_models.py | 3.2, Tables 3.2 and 3.3, Figure 3.2 | none |
| chapter-03 | sec_3_3_tfidf.py | 3.3, Table 3.4 | numpy, scikit-learn |
| chapter-03 | sec_3_4_embeddings.py | 3.4 | numpy |
| chapter-03 | sec_3_5_word2vec_step.py | 3.5 | numpy |
| chapter-03 | sec_3_6_recurrent_networks.py | 3.6, Table 3.6, Figure 3.7 | torch (about 3 min on a 2-core CPU) |
| chapter-03 | sec_3_7_char_lstm.py | 3.7 | torch (about 6 min on a 2-core CPU) |
| chapter-03 | sec_3_8_seq2seq_attention.py | 3.8, Figure 3.8 | torch (about 2 min on a 2-core CPU) |
| chapter-03 | lab_3_1_part_a_explore.py | 3.9, Lab 3.1 Part A, Table 3.8 | wordllama |
| chapter-03 | lab_3_1_part_b_train.py | 3.9, Lab 3.1 Part B, Table 3.9 | torch, scikit-learn (under 2 min on a CPU) |
| chapter-03 | lab_3_1_part_c_visualise.py | 3.9, Lab 3.1 Part C, Figure 3.9 | wordllama, scikit-learn; matplotlib for the map; run Part B first |
| chapter-04 | data.py | image loading for the whole chapter | numpy, torch, pillow; MNIST downloads itself (11 MB) |
| chapter-04 | sec_4_2_energy_models.py | 4.2, Table 4.1, Figure 4.2 | torch, scikit-learn (under 2 min on a CPU) |
| chapter-04 | sec_4_3_vae_numbers.py | 4.3, Solved Examples 4.2 and 4.3 | torch |
| chapter-04 | sec_4_4_autoregressive_flow.py | 4.4, Figure 4.5 | torch |
| chapter-04 | sec_4_5_gan_toy.py | 4.5, 4.6, Figure 4.7 | torch (about 5 min on a CPU) |
| chapter-04 | sec_4_6_conditional_gan.py | 4.6, Figure 4.8 | torch (about 9 min on a 2-core CPU) |
| chapter-04 | sec_4_7_style_and_cycle.py | 4.7 | numpy |
| chapter-04 | lab_4_1_part_a_vae.py | 4.3, 4.10, Lab 4.1 Part A, Figure 4.4 | torch (about 2 min on a CPU) |
| chapter-04 | lab_4_1_part_b_dcgan.py | 4.10, Lab 4.1 Part B, Figure 4.8 | torch; run with `mnist` or `cifar 120` (about 10 min each on a 2-core CPU; uses a GPU if present); torchvision for CIFAR-10 (170 MB download) |
| chapter-04 | lab_4_1_part_c_compare.py | 4.9, Lab 4.1 Part C, Table 4.7 | torch; run Parts A and B (`mnist`) first |
| chapter-04 | sec_4_8_detector.py | 4.8, Table 4.5 | torch (about 2 min); run Lab 4.1 Parts A and B (`mnist`) first |
| chapter-05 | download_data.py | 5.8 | internet (run this first) |
| chapter-05 | sec_5_1_quadratic_cost.py | 5.1 | torch |
| chapter-05 | sec_5_2_self_attention.py | 5.2, Solved Example 5.1 | numpy |
| chapter-05 | sec_5_3_to_5_7_worked_numbers.py | Solved Examples 5.2 to 5.8 | numpy |
| chapter-05 | sec_5_4_positional_encoding.py | 5.4 | numpy |
| chapter-05 | sec_5_5_causal_mask.py | 5.5 | numpy |
| chapter-05 | sec_5_7_variants.py | 5.8, Table 5.7, Lab 5.1 | torch (3 to 5 min per variant on one CPU core; name the variants you want) |
| chapter-05 | mini_gpt.py | 5.8, Lab 5.1 | torch (about 7 min on a 2-core CPU) |
| chapter-05 | visualise_attention.py | 5.9, Figure 5.6 | torch, matplotlib; run mini_gpt.py first |
| chapter-06 | sec_6_1_worked_bpe.py | Solved Examples 6.1 and 6.2 | standard library |
| chapter-06 | sec_6_1_udhr_languages.py | 6.1, Table 6.2 | tiktoken, internet on first run |
| chapter-06 | sec_6_3_data_pipeline.py | 6.3, Solved Example 6.3, Table 6.4 | gutenberg.txt from chapter-03 (run its download_data.py) |
| chapter-06 | sec_6_4_scaling_law.py | 6.4, Figure 6.3 | torch; copy mini_gpt.py and input.txt from chapter-05 (about 10 min on a 2-core CPU) |
| chapter-06 | sec_6_4_chinchilla.py | 6.4, Solved Example 6.5, Table 6.5, Figure 6.4 | numpy |
| chapter-06 | sec_6_5_distributed.py | 6.5, Solved Examples 6.6 and 6.7 | torch |
| chapter-06 | sec_6_6_cache_growth.py | 6.6, Figure 6.7 | torch |
| chapter-06 | sec_6_7_decoding.py | 6.7, Solved Examples 6.10 and 6.11, Table 6.8, Figure 6.8 | torch; copy mini_gpt.py, input.txt and minigpt.pt from chapter-05 |
| chapter-06 | sec_6_9_reading_scores.py | 6.9, Solved Example 6.12 | standard library |
| chapter-06 | lab_6_1_part_a_bpe.py | 6.1, Lab 6.1 Part A | input.txt from chapter-05 |
| chapter-06 | lab_6_1_part_b_tokeniser_languages.py | 6.1, Figure 6.1, Lab 6.1 Part B | tiktoken, internet on first run |
| chapter-06 | lab_6_1_part_c_kv_cache.py | 6.6, Lab 6.1 Part C | torch; copy mini_gpt.py and minigpt.pt from chapter-05 |
| chapter-07 | structured.py | 7.4 | pydantic |
| chapter-07 | load_prompt.py, prompts/*.yaml | 7.5 | pyyaml, jinja2 |
| chapter-07 | sec_7_3_show_your_work.py | 7.3, Solved Example 7.3, Figure 7.2 | torch (about 15 min on a 2-core CPU) |
| chapter-07 | sec_7_4_constrained_decoding.py | 7.4, Solved Example 7.5 | torch; copy mini_gpt.py, input.txt and minigpt.pt from chapter-05 |
| chapter-07 | sec_7_6_comparing_prompts.py | 7.6, Solved Examples 7.6 to 7.8, Table 7.7 | numpy |
| chapter-07 | sec_7_7_context_budget.py | 7.7, Solved Examples 7.9 and 7.10, Figure 7.5 | standard library |
| chapter-07 | providers.py, workbench.py, claims_eval.jsonl | 7.10, Lab 7.1 | run `python workbench.py stub` offline, or `anthropic` / `openai` with an API key |
| chapter-08 | lora_experiment.py, data/licences_*.txt | 8.10, Lab 8.1 Part A, Table 8.10, Figure 8.7 | torch; copy mini_gpt.py, minigpt.pt and input.txt from chapter-05 (about 12 min on a CPU) |
| chapter-08 | sec_8_2_memory_estimator.py | 8.2, Table 8.4 | none |
| chapter-08 | sec_8_3_lora_anatomy.py | 8.3, Solved Examples 8.2 and 8.3 | torch; copy mini_gpt.py, minigpt.pt and input.txt from chapter-05 (about 3 min) |
| chapter-08 | sec_8_6_grpo.py | 8.5, 8.6, Table 8.6, Figure 8.4 | torch; uses chapter-07/sec_7_3_show_your_work.py (about 10 min on a 2-core CPU) |
| chapter-08 | sec_8_7_distillation.py | 8.7, Solved Example 8.7, Figure 8.5 | torch, scikit-learn |
| chapter-08 | sec_8_8_low_resource.py | 8.8, Figure 8.6 | torch, internet; copy mini_gpt.py and input.txt from chapter-05 (about 20 min) |
| chapter-08 | make_sample_data.py, data/train.jsonl, data/valid.jsonl | 8.4 | none |
| chapter-08 | lab_8_1_part_b_qlora.py | 8.10, Lab 8.1 Part B | GPU with 16 GB or more; transformers, peft, trl, datasets, bitsandbytes, accelerate |
| chapter-08 | lab_8_1_part_b_try_and_merge.py | 8.10, Lab 8.1 Part B, steps 4 and 5 | run after lab_8_1_part_b_qlora.py, with the same model name |
| chapter-09 | make_corpus.py, nilgiri_kb.json | 9.8 | none (the knowledge base is already included) |
| chapter-09 | rag_pipeline.py, stopwords.txt | 9.3, 9.4, 9.8 | rank_bm25, wordllama; shared by Parts B and C and by chapters 11 and 13 |
| chapter-09 | sec_9_2_index_speed.py | 9.2, Figure 9.2 | faiss-cpu, wordllama; copy gutenberg.txt from chapter-03 (about 2 min) |
| chapter-09 | sec_9_2_chroma_store.py | 9.2, 9.6 | chromadb, rank_bm25, wordllama |
| chapter-09 | sec_9_3_chunks_and_filters.py | 9.3, Table 9.3 | rank_bm25, wordllama |
| chapter-09 | sec_9_4_fusion_and_reranking.py | 9.4, Solved Example 9.5 | rank_bm25, wordllama |
| chapter-09 | sec_9_5_multi_hop.py | 9.5 | rank_bm25, wordllama |
| chapter-09 | sec_9_6_access_and_poisoning.py | 9.6, Figure 9.5 | rank_bm25, wordllama |
| chapter-09 | sec_9_7_metrics.py | 9.7, Solved Example 9.9, Table 9.7 | standard library |
| chapter-09 | lab_9_1_part_a_retrieval.py | 9.4, Lab 9.1 Part A, Tables 9.8 and 9.9, Figure 9.3 | rank_bm25, wordllama (under a minute) |
| chapter-09 | lab_9_1_part_b_generate.py | Lab 9.1 Part B | run with `stub` offline, or `anthropic` / `openai` with a key; uses chapter-07/providers.py |
| chapter-09 | lab_9_1_part_c_ragas_eval.py, test_cases.jsonl | 9.7, Lab 9.1 Part C | ragas 0.4, openai, an API key for the judge |
| chapter-10 | sec_10_2_metrics.py | 10.2, Solved Example 10.2, Figure 10.2 | numpy, wordllama |
| chapter-10 | tiny_lm.py | the small transformer used by the next four files | torch |
| chapter-10 | sec_10_3_contamination.py, contamination.json | 10.3, Table 10.3 | torch (about 30 min on a 2-core CPU; delete the .json file to train again) |
| chapter-10 | facts.py | 10.5, Figure 10.3 | torch (about 2 min; run this before the next two) |
| chapter-10 | sec_10_6_uncertainty.py | 10.5, 10.6, Tables 10.5 and 10.6, Figure 10.4 | torch |
| chapter-10 | sec_10_7_inside.py | 10.7, Figure 10.5 | torch |
| chapter-10 | make_tamil_set.py, tamil_bank.jsonl | 10.8, Table 10.8 | none (the test set is already included) |
| chapter-10 | harness.py | 10.8, Lab 10.1, Table 10.9 | none for `words` and `letters`; a key and chapter-07/providers.py for a live model |
| chapter-11 | sec_11_1_transformers_pipeline.py | 11.1 | transformers, accelerate, internet on first run |
| chapter-11 | sec_11_1_safe_loading.py | 11.1 | torch, safetensors |
| chapter-11 | sec_11_1_own_model.py | 11.1, Solved Example 11.1 | transformers, datasets, accelerate, sentencepiece, torch; copy gutenberg.txt from chapter-03 (about 7 min on a 2-core CPU) |
| chapter-11 | sec_11_2_frameworks.py | 11.2 | langchain, langchain-openai, llama-index, an API key |
| chapter-11 | sec_11_2_look_inside.py | 11.2, Table 11.1 | llama-index-core, langchain, wordllama (offline); uses chapter-09 |
| chapter-11 | sec_11_3_three_shapes.py | 11.3 | openai, anthropic, google-genai (offline, or `--send` with a key) |
| chapter-11 | sec_11_3_call_with_retries.py | 11.3 | none (simulated failures) |
| chapter-11 | sec_11_3_backoff.py | 11.3, Table 11.4 | none |
| chapter-11 | sec_11_4_batching.py | 11.4, Solved Example 11.5 | none |
| chapter-11 | sec_11_4_local_server.py | 11.4, Table 11.6 | llama.cpp, openai; run sec_11_1_own_model.py first |
| chapter-11 | sec_11_4_one_client.py | 11.4 | openai; Ollama or vLLM running |
| chapter-11 | sec_11_5_testing_generated_code.py | 11.5, Figure 11.3 | hypothesis |
| chapter-11 | sec_11_6_gpu_estimator.py | 11.6, Figures 11.4 and 11.5, Solved Examples 11.7 and 11.8 | none |
| chapter-11 | sec_11_6_measure_ceiling.py | 11.6, Table 11.8 | llama.cpp, transformers, torch; 4 GB of free disk; run sec_11_1_own_model.py first |
| chapter-11 | backends.py, lab_11_1_four_modes.py, not_in_kb.txt | 11.7, Lab 11.1, Table 11.11 | run with `stub` offline; then api, inprocess, ollama, vllm |
| chapter-12 | sec_12_1_four_agents.py | 12.1, Table 12.2 | numpy (under a minute) |
| chapter-12 | sec_12_2_agent_loop.py | 12.2 | none offline (scripted model); openai for a live model |
| chapter-12 | sec_12_2_safe_retries.py | 12.2 | none |
| chapter-12 | sec_12_3_mcp_po_server.py, sec_12_3_mcp_client_test.py | 12.3 | mcp (Python SDK version 2) |
| chapter-12 | sec_12_3_agent_card.py | 12.3 | a2a-sdk |
| chapter-12 | sec_12_4_langgraph_workflow.py | 12.4, Lab 12.1 exercise 4 | langgraph |
| chapter-12 | sec_12_6_chains.py | 12.6, Solved Example 12.5 | none |
| chapter-12 | sec_12_7_reliability.py | 12.7, Solved Example 12.6, Figure 12.5 | none |
| chapter-12 | invoice_workflow.py | 12.8, Lab 12.1, Table 12.9 | none |
| chapter-12 | sec_12_8_fault_injection.py | 12.8, Lab 12.1, Table 12.10 | none |
| chapter-13 | tiny_diffusion.py | 13.1, Lab 13.1 Part A, Table 13.11, Figure 13.2 | torch (about 15 s on a CPU); matplotlib for `--plot` |
| chapter-13 | guided_digits.py, guided_digits.pt, data.py | 13.1, Tables 13.1 and 13.2, Figure 13.3 | torch, pillow (about 3 min with the trained model included; delete the .pt file to train again, about 15 min) |
| chapter-13 | tiny_clip.py | 13.2, Table 13.3 | torch (about 2 min) |
| chapter-13 | speech_basics.py | 13.3, Table 13.5, Figure 13.5, Solved Example 13.5 | numpy; pocketsphinx for `--recognise` |
| chapter-13 | make_tunes.py | 13.4 (run this first) | music21 (under a minute; writes tunes.json) |
| chapter-13 | tune_models.py | 13.4, Table 13.7, Figure 13.6 | torch (about 8 min on a 2-core CPU) |
| chapter-13 | video_sampling.py | 13.5, Solved Example 13.9 | none |
| chapter-13 | level_maker.py | 13.6 | none |
| chapter-13 | lab_13_1_part_b_assistant.py, field_manual.json, samples/ | 13.3, 13.8, Lab 13.1 Part B | openai-whisper, coqui-tts, openai, rank_bm25, wordllama; ffmpeg and espeak-ng; `--offline` to test |
| chapter-13 | lab_13_1_part_c_job_card.py, samples/job_card.jpg | 13.2, Lab 13.1 Part C | pydantic, openai and a vision model; `--offline` to test |
| chapter-13 | make_samples.py | 13.8 | Pillow, coqui-tts (the samples are already included) |
| chapter-14 | serving_sim.py | 14.2, Table 14.2, Figure 14.3 | none (about a minute) |
| chapter-14 | speculative_decoding.py | 14.2, Table 14.3 | torch; mini_gpt.py, minigpt.pt and input.txt included |
| chapter-14 | quantise_minigpt.py | 14.3, Table 14.5 | torch; same model files |
| chapter-14 | prune_minigpt.py | 14.3, Table 14.6, Figure 14.4 | torch (about 5 min on a 2-core CPU) |
| chapter-14 | semantic_cache_experiment.py, cache_pairs.json | 14.3, Figure 14.5 | wordllama |
| chapter-14 | cost_model.py | 14.4, Figure 14.6 | none |
| chapter-14 | release_statistics.py | 14.5, 14.6, Tables 14.8 and 14.10 | none (under a minute) |
| chapter-14 | eval_gate.py, prompts/ | 14.6, 14.7, Lab 14.1 Part D | rank_bm25, wordllama and the folder chapter-09; runs offline, or `--backend openai` or `anthropic` |
| chapter-14 | lab/llm_service.py, lab/config.yaml | 14.8, Lab 14.1 Part A | fastapi, uvicorn, pyyaml, prometheus_client |
| chapter-14 | lab/loadtest.py | 14.8, Lab 14.1 Part B, Table 14.11 | httpx; run the service first |
| chapter-15 | courier_app.py | 15.4, 15.7, Lab 15.1 | none |
| chapter-15 | run_lab.py | 15.4, 15.7, Lab 15.1, Table 15.5, Figure 15.3 | none (exits non-zero if an attack succeeds) |
| chapter-15 | filter_statistics.py | 15.4, Table 15.2, Solved Example 15.2 | none |
| chapter-15 | personal_data.py | 15.6 | none |
| chapter-15 | memorise_secret.py | 15.6, Table 15.4, Figure 15.4 | torch (about 12 min on a 2-core CPU); mini_gpt.py, minigpt.pt and input.txt included |
| chapter-16 | weat_experiment.py | 16.1, Figure 16.1, WEAT bias test | wordllama, numpy |
| chapter-16 | loan_fairness.py | 16.1, Figure 16.2, Solved Examples 16.1 and 16.2 | numpy |
| chapter-16 | names_in_tokens.py | 16.1, Table 16.2, Solved Example 16.3 | wordllama, numpy |
| chapter-16 | content_credentials.py | 16.2, Table 16.3 | cryptography |
| chapter-16 | text_watermark.py | 16.2, Figure 16.3 | torch (about 3 min on a 2-core CPU); mini_gpt.py, minigpt.pt and input.txt included |
| chapter-16 | loan_letters.py, run_audit.py | 16.6, Lab 16.1, Table 16.6, Figure 16.7 | numpy, scikit-learn (exits non-zero if the audit fails) |
| chapter-17 | roi_model.py | 17.2, Table 17.1, Figure 17.1, Lab 17.1 | numpy |
| chapter-17 | roi_uncertainty.py | 17.2, Figure 17.2, Solved Example 17.2, Lab 17.1 | numpy |
| chapter-17 | fraud_threshold.py | 17.3, Table 17.2, Figure 17.3 | numpy, scikit-learn |
| chapter-17 | note_check.py | 17.4, Table 17.3 | none |
| chapter-17 | crop_yield.py | 17.5, Figure 17.4 | numpy, scikit-learn |
| chapter-17 | quiz_items.py | 17.8, Figure 17.5 | numpy |
| chapter-17 | pilot_design.py | 17.7, 17.9, Figure 17.6 | numpy |
| chapter-18 | capstone_a/ (hybrid_rag_experiment.py, assistant.py, evaluate.py) | 18.1, Table 18.2, Figures 18.1 and 18.2 | wordllama, rank_bm25, numpy |
| chapter-18 | capstone_b/ (claims.py, automation.py) | 18.2, Table 18.3 | none |
| chapter-18 | capstone_c/ (panels.py, see.py, support.py) | 18.3, Figures 18.4 and 18.5 | torch, pillow, cryptography |
| chapter-18 | test_capstones.py, break_it.py, MODEL_CARD.md, HANDOVER.md | 18.4, Lab 18.1 | the packages of all three capstones |
| chapter-19 | test_time_compute.py | 19.2, Figure 19.1, self-consistency / test-time compute | none |

Run each script from inside its own folder, for example:

    cd chapter-05
    python download_data.py
    python mini_gpt.py
    python visualise_attention.py

## Notes for Chapters 8 to 13

- **Offline first.** Every lab has a way to run without an API key or GPU (`stub`, `--offline`, or a scripted model), so you can check the plumbing before spending anything. Stand-in outputs are labelled as such and say nothing about model quality.
- **Model names.** Scripts that call a model take its name from the command line or an environment variable (`API_MODEL`, `OLLAMA_MODEL`, `VLLM_MODEL`, `LOCAL_HF_MODEL`, `VISION_MODEL`, `TEXT_MODEL`). Use whichever current models your provider lists.
- **Shared code.** Chapters 11 and 13 import the Chapter 9 pipeline from `../chapter-09`, and Chapter 9 imports the provider adapters from `../chapter-07`, so keep the folders side by side.
- **Chapter 12** needs no model at all for the main lab: the agents are rule-based stand-ins, and the exercises replace them with model calls.
- **Chapter 13 samples** (`belt.jpg`, `job_card.jpg`, `voice_note.wav`) are synthetic, made with `make_samples.py`. Replace them with your own photographs and recordings to judge accuracy.
- **System packages.** Whisper needs `ffmpeg`; Coqui TTS needs `espeak-ng`. On Ubuntu: `sudo apt install ffmpeg espeak-ng`; on macOS: `brew install ffmpeg espeak-ng`.
- Libraries for fine-tuning, agents and evaluation change quickly. If an import fails, check the documentation for the version you installed; the comments in each script say which version it was written against.

## Notes for Chapters 14 to 19

- **Fully offline and reproducible.** Every experiment in these chapters runs with no API keys and no network at run time, and each one produces the exact figures and tables in the book on any machine. Each chapter folder also has its own short `README.md`.
- **Reference outputs included.** Each folder ships the `*_results.json` it produces (for example `quant_results.json`, `weat_results.json`, `roi_results.json`, `hybrid_results.json`, `ttc_results.json`), so you can diff your run against the book's.
- **Chapter 14** reuses the Chapter 5 MiniGPT; `mini_gpt.py`, `minigpt.pt` and `input.txt` are copied into `chapter-14/` so the quantisation experiment runs on its own. The lab service (`lab/`) is a FastAPI, OpenAI-compatible server with a cache, rate limiter and metrics; run it with `uvicorn lab.llm_service:app` and drive it with `lab/loadtest.py`.
- **Chapter 15** measures defences, not attacks: the attempts are generated from templates at the pattern level only to score how well each defence holds. The lesson is that guardrails belong in code, as `courier_app.py` shows with its hardened build.
- **Chapters 16 and 18** reuse the Chapter 9 WordLlama embeddings; **Chapters 17 and 19** need only NumPy or the standard library.

## Credits

- **MiniGPT** (`mini_gpt.py`) follows the style of [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy, released under the MIT licence.
- **Tiny Shakespeare** (`input.txt`) was prepared by Andrej Karpathy from public-domain plays.
- **Project Gutenberg books** and the **Universal Declaration of Human Rights** translations come from the [NLTK](https://www.nltk.org) corpora.
- **MNIST** (LeCun and colleagues) and **CIFAR-10** (Krizhevsky) are used in Chapter 4.
- **WordLlama** (D. Lee Miller, MIT licence) supplies the small embedding model.
