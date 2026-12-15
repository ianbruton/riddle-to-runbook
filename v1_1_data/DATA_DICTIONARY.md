# Paper #3 v1.1 Dataset Dictionary (1,566 Trials + 24 Prefix-Cache Turns)

## Files
- `gate1_audit_ledger_4tier.json`: 50 hardened 3-container Gate 1 self-audit trials (38 on seed 20261210 + 12 reference oracles across seeds 20261211-20261213).
- `v1_0_results_competency_matrix_on.json`: 315 legacy 2-container thinking=ON (8K) trials (STE100 + Casual; no solution_py archived).
- `v1_0_results_competency_matrix_off.json`: 315 legacy 2-container thinking=OFF (4K, presence_penalty=1.5) trials (STE100 + Casual; no solution_py archived).
- `v1_0_results_thinking_32k_recovery.json`: 27 legacy 2-container 32K recovery trials (-np 1 -c 40960, seed 20261211, n=3/cell; includes vram_mib).
- `v1_1_c9_3container_baseline_archive.json`: 360 hardened 3-container baseline trials with verbatim `solution_py` (presence_penalty=0.0, top_k=40, min_p=0.05, Bonsai ON_8K uses chat_template_kwargs.reasoning_effort=medium). Note: `finish_reason` was not recorded in this script; cap hits are inferred from `completion_tokens >= max_tokens`.
- `v1_1_c4a_3container_unclamped_controls.json`: 276 hardened 3-container trials with verbatim `solution_py` (0 HTTP/timeout errors).
  - Raw arm key `off_4k_ext`: 7 fresh R0 seeds (20261214-20261220) x 5 reps = 35/model (presence_penalty=1.5).
  - Raw arm key `off_16k`: R3 OFF expanded from 4K to 16K slot (`max_tokens=16384`, `n_ctx_slot=16384`).
  - Raw arm key `on_32k`: **IMPORTANT** - script requested `max_tokens=32768`, but `start_model_server()` allocated `n_ctx_slot=16384` (5x16K Bonsai, 2x16K Qwen3.8/Qwen4), physically capping completions at ~15.2K-16.0K tokens. Reported in the paper as `ON 16K-slot`.
- `v1_1_c4b_3container_crossfamily.json`: 216 hardened 3-container trials with verbatim `solution_py` across Google `gemma-4-26B-A4B-it` (shared Qwen-preset sampler: top_k=20, OFF temp=0.7/top_p=0.8/presence_penalty=1.5, ON temp=1.0/top_p=0.95) and OpenAI `gpt-oss-20b` (temp=1.0, top_p=1.0, top_k=0, server default min_p=0.05, coupled effort+cap: low/8K, medium/16K, high/32K; 0 HTTP/timeout errors).
- `v1_1_c10_zero_swap_4x32k_and_prefix_cache.json`: Live 4x32K Bonsai whole-GPU post-load VRAM (14,187 MiB), 6-task R0-R2 test-gated zero-swap pilot (7 unarchived 3-container evals: 6 Tier-0 + 1 escalated Tier-1 at `max_tokens=24576`, raw boolean key `escalated_to_tier1_on32k`), and 12-turn T1.1 prefix-cache A/B microbenchmark (shifting + cache_prompt=False vs fixed prefix + cache_prompt=True).
- `v1_1_new_models_vram_smoke.json`: Post-load VRAM and smoke probes for `gemma-4-26B-A4B-it` (18,365 MiB at 1x64K) and `gpt-oss-20b` (12,923 MiB at 1x64K).
