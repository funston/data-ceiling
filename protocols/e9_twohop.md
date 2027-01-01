# E9 protocol: separated parts against one network, on two-fact questions

Committed before any run. Pass marks do not change after results are seen. If one proves wrong,
a new version of this file is committed and both results are reported.

## Question

Section 10 of the paper proposes language, memory and reasoning as separate parts. E7 showed
that a fact store recalls every fact seen once, where weights recall 1.3% to 9.7% of them, depending on model size (E1, 100M-token corpus, 3M to 150M parameters). E9 asks
the next question. When answering needs two facts that no single sentence joins, does the
separated system still answer held-out people, and from how few training questions? Is it
cheaper in bits than a network trained on the same data?

## World and data

- E1's world and 100M-token biography corpus, unchanged: 100,000 people, Zipf 1.2, seeds 0 and 1.
  This keeps every person's corpus count identical to E1 and E7.
- 300 companies (E1's employer values), each with a headquarters city drawn from E1's 200 city
  tokens (seed 7). Each company is described in 20 documents, rotating through 50 templates.
- Question: "in which city is the person's employer based?" A training question document is
  `[first last Q city]`, or with chain of thought, `[first last Q company city]`.
- Half of the people seen in the corpus may get questions (seed 0). `n_q` of them do. Everyone else
  is held out, including people never seen. Held-out people never appear in a question document.
- Transformer training stream: 90% biographies, 5% company documents, 5% question documents,
  each drawn with replacement, packed into 256-token sequences. Length: one pass of the
  biography corpus in tokens (about 98.8M tokens, 6,127 steps at batch 64), as in E1.

## Arms

| Arm | What it is | Runs |
| --- | --- | --- |
| Store | Parser into a triple store, plus a relation-path miner (AnyBURL scoring, prior 5, support ≥ 2) over the training questions. Answers by following the mined path, or abstains | `n_q` in {2, 10, 100, 1,000, 10,000}; CPU |
| Transformer | From scratch on the mixture, E1's sizes and learning rate 1e-3 | 3M, 10M, 30M × `n_q` in {100, 1,000, 10,000} × plain or chain of thought; seed 0; 18 runs |

## Measures

- Two-hop accuracy on held-out people, by how often their biography appears: 0, 1, 2–3, 4–7, 8+
  (up to 2,000 people each). The same measure on people who had training questions.
- For the transformer: employer recall (one hop, biography format), headquarters recall (one hop,
  company format) and, with chain of thought, how often it names the right company.
- For the store: the mined rule, its support and confidence, and the share answered.
- Bits. Store: `prior_bits`, the gzip size of the parser and miner source, plus `store_bits`,
  every stored token at log2(vocabulary) bits. Transformer: 16 bits per parameter, all parameters.

## Pass marks

1. **Composition at equal data (the claim Section 10 needs).** At `n_q` = 1,000, the store's
   held-out accuracy beats the best transformer (any size, either format) by at least 20 points
   in each of the buckets 1, 2–3 and 4–7. Its total bits must also be below that transformer's.
   If the best transformer comes within 20 points in any of those buckets, the claim fails and
   the paper says so.
2. **Leak check.** On held-out people never seen (bucket 0), the store answers none, and no
   transformer beats chance (1/200) by more than 2 points. If either fails, there is a bug, and
   no other number counts until it is fixed.
3. **Reported without a pass mark:** the smallest `n_q` at which the store mines employer then
   headquarters; the gap between plain and chain-of-thought training on held-out people (prior
   work predicts plain training composes poorly out of distribution, Wang et al. 2024,
   arXiv 2405.15071); and accuracy as `n_q` grows.

## What this does not show

The store's parser is written by hand for this token layout. Its size is counted (about 9 kbit),
but a human designed it. Before the paper can say the gain comes from the architecture rather
than from that human prior, a learned-parser variant must run: a small transformer trained to
turn sentences into store entries, with its parameters counted. That is stage 2 of E9. It is
specified here, and its code is not yet written.
