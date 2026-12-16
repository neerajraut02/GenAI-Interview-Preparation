# Topic 1 — GenAI and LLM fundamentals

[Back to the GenAI interview roadmap](GENAI-ROADMAP.md)

Start with the core concepts and practice defining each one in your own words. Then work through how LLMs work and apply what you learned in an interview scenario. The bold opening of each answer gives you a way to start aloud. Use the explanation and examples to handle follow-ups. The refund-policy examples are hypothetical. In an interview, substitute details you can verify from your own project.

## Core concepts

### 1. What is generative AI, and how does it relate to AI, ML and deep learning?

**AI is the broad field, machine learning learns from data, deep learning uses multilayer neural networks, and GenAI produces content.** AI can include rule-based systems and search. Machine learning is an approach within AI, and deep learning is a family of machine learning methods. GenAI describes a capability, such as producing text, images or audio. Modern GenAI commonly uses deep learning. An LLM is one type of model used in GenAI, and the same LLM can also be used for tasks like classification.

**Example.** For support tickets, a rules engine could route known error codes, a classifier could assign issue categories from examples, and a generative model could draft replies based on company policy. Each component solves a separate part of the problem.

### 2. What is an LLM?

**An LLM, or large language model, is a neural network trained on large amounts of data to model language. A generative LLM uses what it learned to produce text in response to an input.** Text is represented as tokens, which are units such as words or word fragments. A typical chat LLM generates a reply one token at a time, using the prompt and the text it has already generated to choose the next token. “Large” generally refers to the scale of the model's learned parameters and training, with no single cutoff.

**Example.** In a document Q&A app, the LLM can read an excerpt from a policy and explain it in plain language. The application supplies the excerpt. [GPT-3, an example of a generative LLM](https://arxiv.org/abs/2005.14165)

### 3. What are model parameters, and how do they differ from generation settings?

**Model parameters are learned numerical values that determine how the network transforms its inputs.** For example, a transformer learns the weights it uses to turn a token representation into a query vector for attention. During training, an optimizer updates those weights based on the loss. During ordinary inference, the model applies the learned weights to the current input.

**Example.** Lowering temperature changes how the application selects from the model’s next-token scores. Supplying a policy excerpt changes the input that the model scores. Fine-tuning updates learned parameters or adds trainable parameters so the change can carry across future requests.

### 4. What is tokenization, and why does it matter in an application?

**A tokenizer converts text into IDs from the model’s vocabulary.** Depending on the tokenizer, an ID can represent a word, a word fragment, punctuation, whitespace or a byte-level unit. A common subword approach, byte-pair encoding (BPE), learns merges from frequently occurring adjacent units. Subword tokenization can represent rare text as a sequence of smaller pieces.

Two inputs with the same number of characters or words can use different numbers of tokens. Product IDs, code and multilingual text can behave differently from ordinary English prose. If you budget context for a RAG system, estimate tokens with the appropriate tokenizer and leave room for instructions, the question and the expected answer. [SentencePiece paper](https://arxiv.org/abs/1808.06226)

**Follow-up.** Is a token ID an embedding? An ID is an integer used for lookup. The input embedding is a vector the model retrieves or constructs for that ID.

### 5. What is a large language model actually predicting?

**A typical autoregressive text LLM estimates a distribution over the next token given the tokens it has seen so far.** It generates a sequence by choosing a token, extending the sequence and predicting again. If it sees “A standard return is allowed within”, it can score continuations like “ 14” and “ 30”. After selecting “ 30”, it can score continuations such as “ days”. The split into tokens depends on the tokenizer.

The model can generate instructions, explanations and code because it has learned patterns across many examples and because post-training can encourage useful response behavior. The probability of a continuation measures how the model scores that continuation under the context. To establish a real refund window, you need evidence from the governing policy. [GPT-3, an example of autoregressive language modeling](https://arxiv.org/abs/2005.14165)

### 6. What is the difference between pretraining, instruction tuning, alignment and inference?

**Pretraining builds broad capability, post-training shapes behavior, and inference uses the resulting model.** A common path starts with next-token prediction on broad data. Supervised instruction tuning then trains on examples of prompts and desired responses. Preference-based post-training uses comparisons or rewards to favor desirable responses. Reinforcement learning from human feedback (RLHF) is one example of how such preferences can be used. The exact training recipe can vary.

Inference runs the trained model on a request with its weights fixed. Providing examples in the prompt can change the result during that request. This is in-context learning. A policy supplied by RAG similarly changes the input while the model weights stay fixed. [GPT-3 paper](https://arxiv.org/abs/2005.14165), [InstructGPT paper](https://arxiv.org/abs/2203.02155)

### 7. What are a prompt, context and a context window?

**A prompt is the input that asks or directs the model to do something. Context is the information available to the model for the current prediction. The context window limits how many tokens it can work with.** For example, “Summarize the policy in two sentences” is an instruction, and the policy excerpt is supporting context. Instructions, chat history, the user question and retrieved evidence all take up input space. As generation proceeds, previously generated tokens also provide context for the next token. In a setup where input and output share a 16,000-token limit, an input of 11,000 tokens and a reserved output allowance of 2,000 leave 3,000 tokens for additional input and formatting overhead. A serving API may also impose a separate output limit, so check both when you implement the budget.

When a prompt is too large, rank or trim passages, remove duplication, shorten irrelevant history or split the task. For a long report, you might produce sections from targeted evidence and assemble them with shared headings and citations. Extra context takes processing time, and the model’s ability to find the right evidence can depend on its placement. Measure answer quality when you change the amount and order of context. [Lost in the Middle](https://arxiv.org/abs/2307.03172)

### 8. Why do LLMs hallucinate, and how can you reduce it?

**A hallucination is a claim that is incorrect or unsupported by the relevant evidence.** The generator scores plausible continuations. A common-looking value such as “30 days” can win even when the policy says “14 days” or the relevant policy was absent. Ambiguous questions, stale documents, partial passages and conflicting versions can all cause trouble.

In a RAG application, retrieve relevant current evidence, pass enough context to preserve important conditions, and tell the model how to handle insufficient evidence. Check that the cited text supports each important claim. Use trusted tools or application validation when exact live facts are required. Test missing and conflicting evidence cases deliberately so you know when the system abstains and when it guesses. [Retrieval-Augmented Generation paper](https://arxiv.org/abs/2005.11401)

## How LLMs work

### 9. How do token embeddings, contextual representations and retrieval embeddings differ?

**They represent different things at different stages.** A token embedding is an initial vector for a token ID inside a model. After the transformer layers process the sequence, the hidden vector for that token reflects the surrounding context the token can attend to. The representation of “bank” can therefore differ across “bank loan” and “river bank”.

In a common dense retrieval setup, an embedding model produces one vector for a query or a passage so the application can rank passages by similarity. A chat model used for answering takes selected evidence as input and returns output tokens. In your project explanation, name which component created the search vectors and which component generated the answer. Similarity ranks candidates. Whether a passage supports a particular claim requires checking the passage. [Sentence-BERT, an example of passage-level embeddings](https://arxiv.org/abs/1908.10084)

### 10. What is a transformer block?

**A typical transformer block combines attention, a feed-forward network, residual connections and normalization.** Self-attention lets a position combine information from token positions it can attend to. The feed-forward network then transforms each position’s representation. Residual connections carry the input of a sublayer into its output, and normalization helps keep activations well behaved. Architecture variants can place normalization differently.

For example, in “The order arrived damaged, so I returned it,” attention can give the representation of “it” access to information about “order”. As blocks stack, later layers work with representations already enriched by earlier layers. Individual attention heads can learn different patterns, and a specific head’s behavior needs empirical inspection. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

### 11. How do query, key and value work in self-attention?

**The query expresses what a position is looking for, a key helps determine whether another position is relevant, and a value carries the information to combine.** A head computes these vectors by applying learned projections to the input representations. It scores a query against available keys, scales the scores, applies any mask, and uses softmax to turn the scores into weights. The result for that query is a weighted sum of the associated values.

```text
attention(Q, K, V) = softmax(QKᵀ / √d_k + mask) V
```

Here `d_k` is the key dimension. Scaling limits the growth of dot-product magnitudes as the dimension grows, which helps keep the softmax from saturating. If the weights are 0.7 for one token and 0.3 for another, the attention output is 0.7 times the first value vector plus 0.3 times the second. Multiple heads learn separate projections and their outputs are combined. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

### 12. Why do position information and causal masking matter?

**Position information represents order, while causal masking controls which positions a token can read.** Order changes meaning in “the customer called the manager” and “the manager called the customer”. Transformers can inject order through absolute position embeddings or through mechanisms that encode relative positions in attention.

A causal mask lets a position attend to itself and earlier positions. At training time, the representation at position `t` predicts the token at `t + 1`, so exposing future positions would leak the target. The model can compute scores for many positions in parallel during training because the entire example is already available and the mask enforces the constraint. At generation time, each new token depends on the generated prefix. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

### 13. How do encoder-only, decoder-only and encoder–decoder models differ?

**They differ in how they read the input and produce the output.** Choose by the task and how the model was trained.

| Architecture | Information flow | Typical use or example |
| --- | --- | --- |
| Encoder-only | Tokens can attend to both left and right input context | BERT-style language understanding, classification or a model trained to produce embeddings |
| Decoder-only | Causal self-attention over the input prefix and tokens generated so far | GPT-style autoregressive text generation |
| Encoder–decoder | An encoder reads the source, and a causal decoder generates output while attending to encoder representations | T5-style text-to-text tasks such as translation or summarization |

**Follow-up.** Can a decoder-only model do summarization or classification? Yes. You can give the task in the prompt and have it generate a summary or a label. The architecture describes how information flows. The task and deployment setup determine which model is a good choice. [BERT paper](https://arxiv.org/abs/1810.04805), [GPT-3 paper](https://arxiv.org/abs/2005.14165), [T5 paper](https://arxiv.org/abs/1910.10683)

### 14. How is a decoder-only LLM trained to predict the next token?

**The training example provides the expected next token at each position, and the model’s weights are updated to raise the probability it assigns to those targets.** For an illustrative token sequence `A B C D`, the model learns to predict `B` after `A`, `C` after `A B`, and `D` after `A B C`. During training it sees the actual preceding tokens for each prediction.

For next-token cross-entropy, the loss for one position is the negative log of the probability the model assigned to the actual next token. Assigning 0.8 gives a loss of about 0.22. Assigning 0.1 gives a loss of about 2.30. Backpropagation and an optimizer update the weights based on the loss. Perplexity is the exponential of mean token-level cross-entropy and measures how well the model predicts held-out text. Compare it with consistent tokenization and evaluation data, and use a separate task evaluation for outcomes such as grounded answers. [GPT-3 language modeling objective](https://arxiv.org/abs/2005.14165)

### 15. What happens from the time a user sends a prompt to the time the answer appears?

**The app builds the request, and the model processes the input and generates tokens until it reaches a stopping condition.**

1. The app assembles instructions, the user message, any retained conversation history and optional retrieved evidence. In a RAG system, retrieval happens before this generation call.
2. The model service converts the input to tokens, maps them to embedding vectors, and processes the prompt through the transformer. This initial computation is often called *prefill*.
3. The model produces logits for the next token. Its decoding strategy selects a token from the vocabulary. That token becomes part of the prefix for subsequent decoding steps.
4. The model continues until it emits an end-of-sequence token, reaches an output cap or another configured stop applies. A serving layer can stream text as it is generated.
5. The application can check the output before presenting or acting on it. If a model requests a tool call, the application verifies and executes the action when permitted and can supply the result in a subsequent call.

**Follow-up.** Where do the conversation and documents come from? In a typical application, the app or service supplies the messages and any retrieved content as part of the request context. The model computes from the input it receives. [GPT-3 paper](https://arxiv.org/abs/2005.14165), [PagedAttention paper on LLM serving](https://arxiv.org/abs/2309.06180)

### 16. What are logits, softmax, and greedy decoding?

**Logits are raw scores over the vocabulary. Softmax converts scores into probabilities. Greedy decoding picks the highest-scoring token at each step.** With logits `[2, 1, 0]`, softmax gives approximately `[0.665, 0.245, 0.090]`. Greedy decoding chooses the first token. Random sampling could also choose one of the other candidates.

Greedy decoding makes a local decision. Suppose the first token A has probability 0.6 and B has probability 0.4. The best second token after A has probability 0.5, and after B it has probability 0.9. The best two-token sequence starting with A then scores 0.30, while the best one starting with B scores 0.36. Greedy decoding picks A first even though the other two-token sequence has higher total probability. [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)

### 17. How do temperature, top-k and top-p differ?

**Temperature changes the shape of the probability distribution. Top-k limits candidates by count, and top-p limits them by cumulative probability.** For positive temperature `T`, dividing logits by `T` before softmax gives a sharper distribution for `T < 1` and a flatter one for `T > 1`. Greedy mode is typically implemented as a direct highest-score choice, since the division formula requires positive temperature.

Take descending probabilities of `[0.50, 0.25, 0.15, 0.07, 0.03]`. With `k = 2`, the first two tokens remain and their probabilities are renormalized before sampling. With `p = 0.85`, the first three remain because the first two sum to 0.75 and the first three sum to 0.90. Top-p can retain a different number of tokens at every step as the distribution changes. [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)

**Follow-up.** Which `k` controls retrieved documents? Retrieval top-k is the number of candidate hits requested from a search component. Sampling top-k acts on the generator’s next-token candidates.

### 18. What are prefill, decode and the KV cache?

**Prefill processes the input prompt. Decode generates subsequent tokens. The KV cache stores attention keys and values from previously processed tokens so decoding can reuse them.** Across decoder layers, each new position needs to attend to earlier positions. With the cache, the model computes keys and values for the new position and can reuse cached ones for the prefix. The new query still attends over the applicable prefix.

This saves repeated computation, but cached data consumes memory and typically grows as sequences get longer. A long prompt can increase time to first token, and a long response requires more sequential decode steps. If an app feels slow, measure retrieval time, prompt length, time to first token, and generation speed separately. [PagedAttention paper](https://arxiv.org/abs/2309.06180)

### 19. What is mixture of experts (MoE)?

**In a common MoE transformer, a learned router sends each token to a small subset of feed-forward networks called experts.** A dense feed-forward layer applies the same network to every token. An MoE layer can make more parameters available in total while activating a fraction of the expert parameters for an individual token. The router typically selects experts from the token’s hidden representation.

This lets models increase capacity while limiting the extra computation per token. Serving still needs access to the expert weights, and routing can create uneven load or require communication between devices. So total parameter count, active parameters and actual inference speed tell you different things. The expert router is inside the model. If an application sends a question to one of several LLMs, that is application-level model routing. [Switch Transformers paper](https://arxiv.org/abs/2101.03961)

## Applied interview questions

### 20. When would you choose classical ML, an LLM or a hybrid?

**Choose using the input, the output, the cost of errors and the performance of a baseline.** If the data is tabular and the target is well-defined, such as predicting payment default, start with a model like logistic regression or gradient-boosted trees. You can measure it on labeled data and compare accuracy, calibration, latency and cost.

An LLM is useful when the work depends on interpreting unstructured language or generating a response, such as summarizing a support conversation. A hybrid design might use a classifier to rank case priority, business rules to determine eligibility and an LLM to write a plain-language explanation using the available evidence.

**Follow-up.** Could an LLM do a classification task? Yes. Few-shot classification can be a useful baseline when labels are scarce or changing. Compare the LLM on representative examples, including ambiguous cases, and weigh its accuracy against inference cost, latency and how easy the output is to validate.

### 21. Why can answers vary, and does temperature zero prevent hallucinations?

**Low temperature reduces sampling variability where supported. Factual accuracy still depends on the inputs, evidence and the model’s behavior.** If the model ranks an unsupported continuation highest, greedy decoding will select it. A text answer can also vary because retrieval order, chat history, prompts or model versions changed. Even with matching settings, some serving implementations can exhibit small numerical differences that change a close token choice.

If reproducibility matters, record the model version, prompt, sampling settings, retrieved passage IDs and their order. Compare outputs on fixed inputs. If the requirement is an exact value, like a refund amount, retrieve it from the authoritative system and validate it in application code.

### 22. What is RAG, and why would you use it?

**RAG stands for retrieval-augmented generation. The application retrieves relevant information from an external source and gives it to a generative model as evidence for its answer.** A common document Q&A flow is to prepare documents for search ahead of time, retrieve relevant passages when a user asks a question, and include those passages with the question in the model request. The model can then answer from that evidence and cite its source if the application supplies source details.

**Example.** A user asks, “Can I return an opened item?” The search component finds the current returns policy and passes in the paragraph that specifies a 14-day limit. The generator explains the limit and can cite that paragraph. If search misses the exception, the answer can still be wrong. This is why you inspect both the passages retrieved and the final answer when debugging.

**Follow-up.** Does every RAG system need a vector database? No. Retrieval can use keyword search, vector search or a combination. In your project, be ready to name what was searched, how passages were selected and what reached the model. [Retrieval-Augmented Generation paper](https://arxiv.org/abs/2005.11401)

### 23. When would you use prompting, RAG, fine-tuning or a database lookup?

**Choose according to where the required change lives.**

| Requirement | First approach to try | Why |
| --- | --- | --- |
| Change the task, response format or examples | Prompting and schema validation | The instructions and constraints can be applied at request time |
| Answer against changing policy documents and provide citations | RAG | Search supplies current, relevant evidence and source identifiers |
| Adapt recurring model behavior across many examples | Fine-tuning | Training can shift behavior if you have suitable data and a measured baseline |
| Retrieve an exact live order status or payment amount | Authorized database or API lookup | The current value lives in the system of record |

**Follow-up.** Can you combine them? Yes. A support assistant can retrieve policy documents, look up eligibility from a backend and use prompting to enforce a response format. Fine-tuning becomes a candidate if evaluation reveals a recurring model behavior problem after simpler approaches have been tested. [Retrieval-Augmented Generation paper](https://arxiv.org/abs/2005.11401), [InstructGPT paper](https://arxiv.org/abs/2203.02155)

### 24. How would you choose a model for your RAG application?

**Start with the workload and compare candidates on the same real questions and evidence.** Define your minimum quality bar and constraints first, such as supported languages, citation accuracy, p95 latency and deployment restrictions. Then hold retrieval and evaluation cases fixed and compare generation quality. Include easy lookups, questions with several conditions, conflicting evidence and questions that should trigger an abstention.

Track factual correctness and groundedness alongside cost and latency. For example, a smaller model may handle questions answered by one short paragraph, while questions requiring synthesis can justify testing a more capable one. If considering routing, evaluate the routing policy too. A cheaper model lowers end-to-end cost only if retries, escalations and error handling leave the overall cost lower.

### 25. Your RAG answer is wrong. How do you separate retrieval from generation?

**Inspect the evidence in the actual model request, then rerun the question with known-good evidence.** Suppose a bot gets a 30-day window for unopened items right and applies it to opened items, even though the source gives opened items 14 days. Trace the document version and passage selection first. If the exception never reached the model, investigate ingestion, access filtering, search ranking, or what was dropped during context assembly. If it reached the model, check whether it appeared with enough context and what the model did with it.

| Test | What it tells you |
| --- | --- |
| Normal retrieval and generation | Reproduces the behavior to inspect |
| Same question with the authoritative excerpt | Tests whether the generator can answer when it receives clean, sufficient evidence |
| Same question with no evidence, or with the decisive sentence removed | Tests whether the app abstains when support is missing |

If clean evidence fixes the result, inspect why the original context was missing, misleading or overloaded. If the model still gets it wrong, isolate whether wording, reasoning, the instructions or output validation is at fault. Make one change at a time and test it on several related questions before calling it an improvement.

## Close the topic with your project

Pick one real query from your RAG project. Record which component retrieves evidence, which generates text, which passages reach the prompt and which claims those passages support. Run the three tests in question 25 if your setup allows it. A small table with the input, evidence, expected answer and observed result gives you a concrete interview story.

You’re ready to move on when you can do these aloud with the file closed.

- Define an LLM and RAG in plain language, then explain what each component does in your project.
- Explain prompt-to-answer flow in about a minute and distinguish training from inference.
- Describe attention, causal masking, tokenization and the context budget using an example from your project.
- Work through the top-k and top-p example and explain why greedy decoding can still give a wrong answer.
- Name a failure you observed in your project, the evidence you checked and the experiment you ran or would run to test a fix.
