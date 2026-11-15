# Literature review notes

## Primary base paper

Huiqiang Jiang, Qianhui Wu, Chin-Yew Lin, Yuqing Yang, and Lili Qiu, “LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression,” *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics*, 2024, pp. 1658-1677. DOI: 10.18653/v1/2024.acl-long.91.

LongLLMLingua studies prompt compression for long-context LLM scenarios. Its design uses question-aware context/document ranking and compression, including context-level and token-level operations, document reordering, and dynamic context budgets. It is a suitable base paper because the project concerns document QA and asks how compression budgets affect answer quality and efficiency.

## Supporting paper

Huiqiang Jiang et al., “LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models,” *Proceedings of EMNLP*, 2023, pp. 13358-13376. DOI: 10.18653/v1/2023.emnlp-main.825.

LLMLingua provides the prompt-compression foundation and motivates reducing redundant prompt tokens while controlling the effect on downstream performance.

## Research gap and project distinction

The project does not claim to introduce question-aware compression. LongLLMLingua already uses question relevance in long-context compression. The focused question is whether a lightweight controller that classifies a document-QA query into summary, factual lookup, exact-detail or multi-hop and selects a predefined light/medium/aggressive budget provides a useful quality-efficiency trade-off compared with uncompressed and fixed-budget processing.

## Claims to avoid

- Do not call the offline lexical compressor LLMLingua.
- Do not call this project a full reproduction of LongLLMLingua.
- Do not claim the adaptive policy outperforms fixed compression until the benchmark supports it.
