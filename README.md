# Phoenix Hybrid Inference
**Experimental source checkpoint · December 5, 2026 · Phoenix Applied Technologies**

> Phoenix has working adaptive hybrid inference across two GPUs and CPU-assisted expert computation. We also have Pascal expert execution working on a physical GTX 1080 Ti with Flint Q8. Pascal correctness has been verified, and we are now optimizing its throughput and use of memory bandwidth and VRAM. Gemma's Pascal mixed-quantization support is a separate next step.

I set out to get more out of the hardware I already had. I wanted to keep Bernard’s Gemma weights at the same precision, keep the full 64K context, and find out where a second card could actually earn its keep. I led the Phoenix tests with AI-assisted development. My rule was simple: show me what the second GPU did, then check the answer before we talk about speed.

This checkpoint releases the **adaptive Gemma source patch and evaluation fixtures** for review. The Flint Pascal implementation is a separate experiment; its results are documented here, but its source is not in this Gemma package. Neither candidate was deployed to Bernard.

## What Phoenix added

On top of [NInfer-all at the pinned base](https://github.com/iamwavecut/ninfer-all/tree/cd09a9043d639a0eeadd315f60e6db1c4c4542f1), Phoenix added support for this host-resident Gemma hybrid path: a primary-wide prefill policy, a safe handoff back to two-GPU decode, and CPU assistance for eligible misses. Each GPU has independent expert caches and ordered delivery; the two ranks account for their own GPU, cache-miss and CPU work. The release patch includes inherited Phoenix changes to the common delivery path and Flint foundation.

- **Scheduling:** Auto chooses primary-wide prefill when the request has at least 2,048 uncached tokens after prefix restoration. This is a measured starting heuristic, not a universal crossover. Decode uses both GPUs. The switch drains pending work without resetting KV state, positions or the model.
- **Delivery:** The primary sees all experts during wide prefill and preserves native accumulation; hybrid decode partitions expert ownership. The wide primary path removes inter-GPU expert payload exchange for that phase. Host-to-device weight transfers still occur.
- **Cache:** The opt-in expansion lends 510.36 MiB of already-allocated primary prefill workspace to decode (127 slots), then invalidates and reclaims it before wide reuse. Compact routing counts can inform the secondary tier without sending prefill outputs. Optional prewarming did not improve the long decode result and stays off.
- **Separate Pascal work:** Flint Q8 executes routed experts on the physical GTX 1080 Ti using its stored Q8 blocks and Pascal integer dot-product operations. The RTX 4060 retains the rest of the model path; CPU experts remain eligible. The tested path is model/format-specific, not general Pascal support for NInfer.

NInfer is the foundation, not a Phoenix invention. Keep the upstream history, [contributors](UPSTREAM-CONTRIBUTORS.md) and [Apache 2.0 license](LICENSE). Related prior work includes [Fiddler](https://arxiv.org/abs/2402.07033) on CPU/GPU orchestration and [HOBBIT](https://arxiv.org/abs/2411.01433) on expert offloading. These are examples, not an exhaustive prior-art review. No first-of-its-kind claim is made.

## What we proved on the bench

- **Gemma:** On two 8 GB cards, we kept the original model precision and a 65,536-token context. In one recorded 63K run, the adaptive path completed in **30.95 seconds**, down from **36.83** on the earlier hybrid path. The expansion also found about **510 MiB** of workspace we could safely put back to work during decode.
- **Flint Q8:** The GTX 1080 Ti did real expert computation alongside the RTX 4060. The final correctness gate matched **144 logit arrays exactly**, including replay and mode changes. After a scheduling change, first-token latency within that hybrid fell from **5.59 to 2.39 seconds** in the short test.

Those are results from specific runs. The [benchmark notes](BENCHMARKS.md) show the complete comparisons, test settings and limits, including where a single GPU was still faster.

## Reproduce and review

Start with [REPRODUCE.md](REPRODUCE.md), [machine-readable Gemma results](results/gemma.json), [source provenance](results/source-provenance.json), and the [distribution notes](DISTRIBUTION.md). Source reconstruction is checked; a clean portable rebuild and a GPU rerun of the packaged harness have not been qualified. The lab builds reused locally verified components. No weights, converted models, binaries, CUDA toolchain, or private run archives are bundled.

## Next steps

1. Qualify a cold build on a clean second machine; pin and verify the exact conversion inputs and add raw, sanitized run receipts.
2. Repeat the modern-GPU runs under fixed cache budgets; report time to first visible text, end-to-end latency, decode, and correctness independently.
3. Develop and verify Gemma's Pascal mixed-quant format support, then run a genuinely matched 2070 versus 1080 Ti comparison. Do not substitute Flint results.
4. Evaluate wider workloads and sustained behavior before discussing a production rollout.
