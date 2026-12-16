# GenAI interview study roadmap

This roadmap is for applied GenAI engineering interviews. Since you’ve already built a RAG project, use it as a running example. For each concept, practice explaining what it does, why you chose it, what made it fail, and how you would verify an improvement.

Start with [Topic 1 Q&A — GenAI and LLM fundamentals](01-genai-and-llm-fundamentals-qna.md). Answer each question aloud before reading it. Start with a 30–60 second explanation, then add a mechanism, a trade-off, or an example if the interviewer asks you to go deeper.

Use the same progression for each topic’s Q&A. Start with direct questions about that topic’s core terms and distinctions. Follow with how the mechanism works, then practice a design decision or troubleshooting case that uses it. For example, a retrieval Q&A starts with what retrieval and relevance mean, then works up to diagnosing why a search missed the right document.

## 1. GenAI and LLM fundamentals

- AI, machine learning, deep learning and GenAI. Compare generative and discriminative approaches and learn when to use classical ML, an LLM or a hybrid.
- What an LLM is, what model parameters represent, and how prompts and context shape the answer. Study tokens, tokenizers, token embeddings and contextual representations.
- Transformer blocks, self-attention, query/key/value, masking, position information and model architectures.
- Next-token prediction, training loss, pretraining, instruction tuning, preference alignment and inference.
- Logits, softmax, greedy decoding, temperature, top-k, top-p, context windows and output limits.
- Hallucinations, grounding, in-context learning and model choice. Understand prefill, decoding, the KV cache and mixture of experts at a high level.

**Interview target** — Walk through what happens from sending a prompt to receiving an answer. Explain why a fluent answer can be wrong.

## 2. Prompting and structured output

- Instruction hierarchy and zero-shot versus few-shot prompts. Study how the task, constraints, examples and context shape the output.
- Prompt templates, versioning, regression cases and handling insufficient evidence or ambiguous requests.
- JSON, JSON Schema and constrained decoding. Handle schema validation, business-rule validation, refusals and truncation.
- Design an extraction or classification prompt with a clear policy for unknown values and predictable failure handling.

**Interview target** — Explain what a valid schema guarantees and how you would check the answer itself.

## 3. Embeddings and search

- Text embeddings, query and document representations, similarity versus factual relevance, multilingual and domain-specific choices.
- Cosine similarity, dot product, normalization, dimensions and distance metrics.
- Keyword and BM25 search, dense retrieval, hybrid retrieval, metadata filters, and bi-encoder versus cross-encoder reranking.
- Exact versus approximate nearest neighbors, HNSW and IVF trade-offs, index updates, recall versus latency and embedding migrations.

**Interview target** — Choose a retrieval strategy for a mix of semantic questions and exact identifiers such as SKUs.

## 4. Retrieval-augmented generation (RAG)

- Ingestion and query paths, from parsing, cleaning, deduplication and metadata to chunking, overlap, indexing, updates and deletions.
- Fixed-size, structure-aware and semantic chunking. Study parent-child retrieval for cases when a short match needs wider context.
- Query rewriting, filtering, candidate retrieval, reranking, context assembly, citations and abstention.
- Baseline vector RAG, hybrid RAG, long-context alternatives, and when structured search or SQL better serves the request. Explore multi-hop or graph retrieval for roles that need it.

**Interview target** — Draw your project’s pipeline and identify where you would look first after a wrong or unsupported answer.

## 5. Evaluation and debugging

- Representative evaluation sets with evidence, expected answers, ambiguous cases and unanswerable questions. Use baselines and regression tests.
- Retrieval metrics such as recall@k, precision@k, MRR and nDCG. Match each metric to the failure you care about.
- Generation metrics for correctness, faithfulness, completeness, citation accuracy and abstention. Compare human grading with calibrated LLM judges.
- Isolate failures with retrieved and known-good context. Track model and data changes, latency, cost, drift and quality in production.

**Interview target** — Design an experiment to tell whether a new chunking strategy improves answers or merely changes the retrieved set.

## 6. Tool calling, workflows and agents

- Tool schemas, argument validation, execution in application code, tool results, and read versus write operations.
- Deterministic workflows and agent loops. Study routing, planning, step budgets, stopping conditions and recovery.
- LangChain components and LangGraph orchestration as examples. Study state, reducers, conversation persistence, checkpoints, interrupts and human approval.
- MCP (Model Context Protocol) for connecting tools and context, A2A (Agent2Agent) for agent interoperability, and when multi-agent coordination earns its complexity.

**Interview target** — Design a bounded workflow around a tool that may fail or produce a side effect.

## 7. Security, privacy and guardrails

- Direct and indirect prompt injection as trust-boundary problems. Treat retrieved text and tool output as untrusted inputs.
- Authentication, authorization, role- and attribute-based access control, tenant isolation and permission-aware retrieval.
- Least-privilege tools, application-side authorization, validation, approval, audit logs, secrets management and sensitive-data redaction.
- Threat modeling, retention choices, abuse monitoring and evaluation of access control and guardrail failures.

**Interview target** — Explain how an internal RAG system enforces document permissions from ingestion through citations and logs.

## 8. Production serving and reliability

- Managed and self-hosted models. Evaluate selection and routing against quality, cost, data constraints and latency budgets.
- Streaming, time to first token, generation throughput, concurrency, rate limits, backpressure, and caching of responses, prefixes and embeddings.
- Timeouts, bounded retries, idempotency, fallbacks, queues, versioned rollouts and observability across retrieval, generation and tools.
- Apply Python async, FastAPI, Pydantic and container deployment concepts to GenAI services. For infrastructure-heavy roles, go deeper on GPUs, batching, quantization, model parallelism and autoscaling.

**Interview target** — Explain how you would diagnose a rise in p95 latency and improve it while measuring impact on quality.

## 9. Model adaptation and customization

- Prompting, retrieval, continued pretraining and fine-tuning as different ways to solve different failures.
- Instruction data, supervised fine-tuning, preference data, RLHF and DPO. Start with what signal each one learns from.
- Full fine-tuning and parameter-efficient techniques such as LoRA and QLoRA. Compare compute requirements and data needs.
- Train/eval leakage, overfitting, regressions, model licensing and artifact versioning. Contrast distillation with quantization by the problem each solves.

**Interview target** — Decide how to address changing policy facts versus repeated errors in a domain-specific output format.

## 10. Multimodal GenAI and document intelligence

- Vision-language models, OCR, layout and table extraction, text and image fusion, and page-level source attribution.
- Route pages by content type, preserve reading order and bounding boxes, handle scanned PDFs, and validate extracted fields against source evidence.
- Measure field accuracy, coverage and provenance. Use image generation, diffusion, or speech and audio as deeper study areas when relevant to the role.

**Interview target** — Design a pipeline to turn a catalog with scanned pages and complex tables into validated product records.

## 11. GenAI system design

- Clarify users, workload, access, freshness, quality and latency requirements before drawing components.
- Practice designs for an enterprise knowledge assistant, a document extraction service, and a support workflow with tools and escalation.
- Explain data flow, indexes, model choice, permission boundaries, fallbacks, human review, cost and rollout. Know what you would measure before scaling.

**Interview target** — Present one design, defend two decisions and explain how you would detect and recover from a failure.

## 12. Your RAG project and interview stories

- Prepare a 90-second project walkthrough covering the problem, input data, architecture, your contribution, and one observed failure or limitation.
- Be ready to justify the choices you actually made for chunking, retrieval, the model and the prompt. For each, describe an alternative and the metric you would use to compare them.
- Bring one debugging story with an actual input, observed behavior, your investigation and the result. Distinguish observations you measured from improvements you would test next.
- Practice behavioral answers about ownership, uncertainty, trade-offs and communicating a limitation to a stakeholder.

**Interview target** — Explain your project from a blank page and handle follow-ups about what you would change for real users.
