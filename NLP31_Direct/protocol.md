# Can a profile lower next-user prediction loss?

Group 31 · direct-1 · Internal protocol fixed before the GPU run. This is a follow-up on previously studied test conversations.

The target is the next recorded user utterance after an assistant turn. No existing candidate, score, ranking, future conversation, supplied USP persona or annotated target intent appears in the inputs. The original profile extractor is not trained in this experiment. Cached DeepSeek descriptions are prefix-only features. They are used offline.

## Unit, data and preprocessing

The inputs come from the original local LMSYS-USP project. Each prefix contains two to eight completed exchanges. The sample construction already filters language, length and substantive next turns. For each of the 360 old pilot dialogue cuts, use the same recorded next turn. The old 100-dialogue follow-up is the first 100. A separate 1,608-dialogue training pool contains 598 available teacher descriptions. Join by ID. Check exact normalized first user text, complete histories and derived conversation keys for cross-split duplicates. Split-specific keys alone cannot establish independence. User identities and pretraining overlap are unknown.

Tokenize the fixed Qwen chat framing, note pieces and target as separate token blocks with no added special tokens. Conversation text is quoted in a prediction task. The generated assistant field contains the predicted *user* message. The serialized task and assistant-generation marker are identical for all conditions. This estimates instruction-conditioned simulation, not the probability after inserting a raw user-role token. The target text is never passed to note construction or generation. The tokenizer, training selection and all numeric reference lengths and digests are frozen in reference.json. No output from test targets enters training.

We log numbers of near-verbatim repetitions using normalized substring containment, not a relevance label. No such sample is removed from the primary analysis. The four test profiles exceeding the corresponding summary's token count lose tokens at the ends of their longest fields. Actual inputs differ for at most the note.

## Conditions

- H includes the complete prefix and an empty note field.
- P includes the same prefix plus the cached style, follow-up behavior and background/goals fields, separated by newlines. When a field lacks evidence it gets the same explicit abstention text. Evidence quotes are excluded.
- M adds the beginning of the objective summary, matched to the exact token count of the P note. Token matching controls length but does not guarantee matched information. The training split lacks parallel summaries.
- A and X are auxiliary, separate from P. Pair prefixes by lexical proximity within the 2, 3–4 and 5+ exchange strata. Greedily assign neighbors using a fixed shuffle and cosine similarity of TF-IDF vectors of visible user words only. One three-way cycle in each odd stratum absorbs the leftover prefix. In each group clip style and interaction fields separately to the common available token count. A retains this dialogue's behavior, X gets the next member's behavior. Both keep this dialogue's original P goal field and have equal note length. Donor words can encode topic or input contamination, and even close neighbors need not have the same goal. This is a mismatched-description control, not proof of persistent user traits.

## Model, training and saved states

Use local Qwen2.5-3B-Instruct with one NVIDIA GPU, frozen double-quantized NF4 weights, BF16 compute and SDPA. No separate API requests. First evaluate the frozen base F with all five inputs. Fit two fresh rank-8 QLoRA adapters on the query/key/value/output projections (alpha 16, dropout 0). Train one with H and one with P. Both start from the same parameter tensors, same frozen base and fresh optimizers. The existing extractor adapter is never loaded. Evaluate the H adapter on H and P, then the P adapter on P, H, M, A, X. The first letter denotes model training, the second denotes prediction input. PM is a test-time note substitution, not a separately summary-trained control.

A common training filter retains the 454 examples whose P prompt plus full target uses at most 1,344 tokens. Never shorten a test prefix or target. The retained set includes 345 two-round, 108 three-round and one four-round dialogue. The 109 test histories with at least five rounds are outside the training length distribution. Use seed 31, one epoch and the same shuffled sample order. Optimize the mean per-dialogue average target loss with AdamW on FP32 adapter parameters, microbatch 1, gradient accumulation 8, last group 6, 57 steps per arm. Clip gradient norm at 1.0. Peak learning rate 0.0001, 5-step linear warmup, cosine decay to 0.00001. There is no test-based choice of epoch or model. One training run cannot measure variability between seeds. Save local adapter weights and optimizer/RNG checkpoints at step 1, every 4 updates and the final step. Resume restores directly from local training state. Minor GPU nondeterminism is possible.

## Primary question

For dialogue i with T recorded target tokens, let

    L_i = -sum_{t=1}^T log p(y_t | prefix, note, y_{<t}) / T.

All probabilities are normalized over the full model vocabulary. Neither prompt tokens, stop markers, padding nor a synthetic end-of-turn receive loss. The first label is predicted from the last prompt position. The last target token is never fed as input. A token's own value and later targets are hidden by the causal mask. The frozen vocabulary projection operates on chunks of at most 32 target positions. Its gradients with respect to target hidden states are propagated once through the decoder, never to the frozen head. A local startup check compares the chunked forward with an independent Hugging Face causal-LM forward for up to four target tokens.

**Primary** mean gain = mean_i[L_i(HH) - L_i(PP)], measured in nats per target token on 360 dialogue-level pairs. Positive is favorable to the profile pipeline. The comparison combines the effects of training and inference. A secondary within-adapter comparison PH minus PP holds weights fixed. The difference between the gain from providing P to the P-trained model and to the H-trained model tests whether training changes reliance on P. Test-time note removal also changes the input distribution.

Frozen diagnostics are FH minus FP and FM minus FP. Secondary contrasts against mismatched behavior use FX minus FA and PX minus PA. Report first token, first min(8,T) tokens, corpus token-weighted mean, corpus perplexity, signs, median gain, three length strata, targets over eight tokens and a repeat-text exclusion. Perplexity is exp(total NLL / total target tokens). Macro turn loss is the primary outcome so a long message cannot dominate. An improvement can arise from style, wording or structure and need not reflect better semantic intent.

Compute percentile intervals from 5,000 common paired resamples, seed 48. Each resample uses complete dialogue differences. For comparisons using X, resample whole donor groups and divide each draw by the number of included dialogues. Other intervals use dialogues as units. Intervals address sample variation conditional on the fit, not optimizer or annotation uncertainty. Only PP vs HH on all 360 has primary status. The rest are diagnostics without multiplicity adjustment. Pilot or smoke runs have no confirmatory status.

## Secondary semantic check

On the first 100 prefixes generate exactly one greedy user utterance with HH and one with PP, up to 80 new tokens, with no true target prefix. Cache each independently and commit both sets before judging. The same underlying Qwen with adapters disabled sees the history, actual turn and one forecast, without notes or condition labels. Normalize its logits over grade digits 0–4 and divide the expected grade by 4. Empty predictions score 0. Equal cleaned outputs share grades. Keep cutoffs and formatting anomalies in the denominator and report their counts. Positive semantic gain means PP minus HH. There is no best-of-K or selection step. This is model-based, single-reference evidence and cannot replace human judgments. No human evaluation is requested.

## Limits and data handling

The cached descriptions were written by a different teacher and can repeat factual details. They cannot create new user-specific evidence beyond the visible history. Non-repeatable user facts, genuinely novel follow-ups and alternate plausible turns limit the interpretation of the single reference. This 360-dialogue set has already been explored, so a future independent split is needed for confirmation. Never turn a negative or uncertain estimate into a positive claim. If sentence likelihood improves alone, restrict the claim to surface prediction. If both outcomes improve, report the scope of the semantic check and compare the matched-summary controls.

Only send back the whitelist-validated result ZIP. It contains row indices, library and hardware metadata, numeric training statistics, weight digests, NLL sums and grade probabilities. It contains no raw text, target token IDs, file paths, model weights or credentials. The original project can still link indices to rows. Checkpoints and free-text generations under work/private must stay local.
