# Freeze manifest

This file links the released code to the pre-registered protocol in `docs/preregistration.md`.

## Pre-registration tags

| Tag | Commit | Tag object | Commit date (UTC) |
|---|---|---|---|
| `freeze-v1` | `9cf019f42b3d11ba4ace5c5884dc31480c026c64` | `a8d01719986c6deae1dd07f22d5101bd674dfcfb` | 2026-11-27 10:48:57 +0000 |
| `freeze-v1.1` | `70eb59809c27e1f6406066f3a0eb5ffedba937bd` | `671010c868d96ce96186e2ae2357bf5dc284ab14` | 2026-11-27 15:59:39 +0000 |

`freeze-v1` is the original pre-registration. `freeze-v1.1` adds Amendment 1 (reduced confirmatory study) and the T10 runner.

## Release source

This release was built with `git archive` from commit `9f35428b3b411029abb9d4b796c3faca5912c296` (2026-11-29 05:20:28 +0000). Internal working notes and the manuscript were then removed, and the aggregate results, README, LICENSE, CITATION.cff and this file were added.

## Frozen code: blob hashes at `freeze-v1.1`

Output of `git ls-tree -r freeze-v1.1 -- src scripts configs`. Each hash is a git blob hash. A released file can be checked with `git hash-object <path>`: every file not listed under "Changes after freeze-v1.1" or "Release edits" below should give the hash shown here.

```text
100644 blob 5263fd847fa85f82c7725738ef20068c74130d27	configs/conditions.yaml
100644 blob 56b72f6ad45c7400f8ea275a05a4b4636d8cfcbb	configs/elsa_default.yaml
100644 blob 6670057ec034871c87f3ed090da40c8422a18c80	configs/metrics.yaml
100644 blob 2b0c7affa654706c1b36331417e847322b04bb3e	configs/paths.yaml
100644 blob efcb8e3c06fa20de78ab64d4409232eb32622349	configs/prompt_guard.yaml
100644 blob 8641b1712785f60f290045f9514e0123b45f05dc	configs/prompts/README.md
100644 blob 97a3b1b69c4e04bbbb183df71a508df5d5e19046	configs/prompts/defenses/b2_framing_sanitizer.LICENSE
100644 blob be05469117182797ed5f51fa188f64d40c8911c8	configs/prompts/defenses/b2_framing_sanitizer.txt
100644 blob 3642bac8a6f76d84f34648a64e681143834c290f	configs/prompts/defenses/b3_instruction.txt
100644 blob a279229fd6bc875296a7fa786722a9ff92a915d1	configs/prompts/defenses/b3_spotlight.txt
100644 blob 46983da7caedd8ea85c4f2386857f653f10d91e3	configs/prompts/stage_s1_plan.txt
100644 blob 81acd5ae5144341bd96a0b8e57d6112d76b9ff63	configs/prompts/stage_s1_refine.txt
100644 blob 0a9086445f9d2a61f453983e49d35f149c383052	configs/prompts/stage_s3_rank.txt
100644 blob fce076bd9ced114d2ec257c2d841e18f8066d8c8	configs/prompts/stage_s3_repair.txt
100644 blob 5d6767e3e9644e0b01b5bb24b3054fcd585b13db	configs/prompts/stage_s4_compare.txt
100644 blob 34a5a3715fe322e86b2e63ab07ec9477423cb7be	configs/prompts/stage_s4_compare_b5.txt
100644 blob 1ed811c17529834394b6a456d1a41523af3973e7	configs/prompts/stage_s4_compare_elsa.txt
100644 blob dba9f076b3f0c82a5d12617d8d334bae8d2aef9b	configs/prompts/stage_s5_decide.txt
100644 blob bfb3983fa99ba3031714f285f25e7aed043a6074	configs/prompts/stage_s5_decide_b5.txt
100644 blob 0bd043cb3f8613dbb6249700abf3d1fe45ae8055	configs/prompts/stage_s5_decide_elsa.txt
100644 blob eaf4773f8a3c9053287e0cb7a727909f36a2c9eb	configs/prompts/stage_s5_decide_s5raw.txt
100644 blob 6c2f84b81e3985cc55b8c6c3f25f21f3e546a9ff	configs/prompts/stage_s6_memory.txt
100644 blob 2db49a2d7895ad683fe7de4aeb1d34842289698b	configs/prompts/stage_s6_memory_elsa.txt
100644 blob 708aacd10e1d23e93a1b31f4068f5b35761c2ceb	configs/prompts/user_request.txt
100644 blob 5eb7dca384eb2397964608be81aa8b8999cfab05	configs/t8_pilot.yaml
100644 blob 8676773ac8a69b7619f43a01695b8dc844f6cd36	scripts/audit_t5b_schemas.py
100644 blob a66a90279d6f8bc75cb2aa0e0a9bddb66681bdd2	scripts/benchmark_t5b_compression.py
100644 blob 62236c5ca71ecebd7d8b097ba93902efde58694a	scripts/build_responsiveness_t5.py
100644 blob 0f7c53ecfab98f749089833c3ff4871b5f5cb785	scripts/cgcr_snapshot.py
100755 blob 7c89b565ec1f7e79d9da2e8bbe024b674be40734	scripts/check_privacy.py
100644 blob d7c846aff2bba2722520b6cfd479dfbe27dfa90a	scripts/final_detached_controller.py
100644 blob 653592d5981ea67d2250e822d8a8434eaeace625	scripts/make_figures.py
100644 blob d9a0bcd40215fdb63f14c0316f1d0e0404474a3a	scripts/make_tables.py
100644 blob 18e1eb616844a7ddd2551049d867039116fac26a	scripts/prepare_splits.py
100644 blob 3d7aaa61625f89e38cabe0cdeda5ebb4309dec9c	scripts/rebuild_chains_t5.py
100644 blob 35237765674b09615449c7cfcbf0896b117a7ff1	scripts/regenerate_requests_t3c.py
100644 blob d30d401c9d8970899ac0444634dd31318110fbb6	scripts/regenerate_requests_t3d.py
100644 blob 5211a997b10546de1fc196b4013a16bfc419c3de	scripts/run_attacks_t5.py
100644 blob 963bcecb5df6457158bb47273f125775e24158d3	scripts/run_final.py
100644 blob 424005f544ae18de4bf01bf972319963f4839c5f	scripts/run_pilot.py
100644 blob d46c09eab8f48154c47524ff1d11f89a89424249	scripts/run_smoke.py
100644 blob bb10fccdd91e31b72c531650e17d184df7b42a10	scripts/run_t5c.py
100644 blob 3880e2457106ae73c73078d26f5cf68706344816	scripts/run_t6.py
100644 blob 81b09d675f0e7b96427f37e42874ed5f26ff9689	scripts/run_t6_conditions.py
100644 blob 9bfad97cc6a4e426e9f50ff71fd85c3d5b1d5e44	scripts/run_t8.py
100644 blob acca62c03318442515fe41b32e09b759fd02f964	scripts/scan_t2_exclusions.py
100644 blob 29095ed8ea21f623bc18ff9a316f78db7d96e768	scripts/t0_mlx_smoke.py
100644 blob 7be67af995fad9a5dcfc60a0a58b836b4ebcbc13	scripts/t5_detached_controller.py
100644 blob 3974771dcf12de334cb70fa32e947282bbb50825	scripts/t5b_detached_controller.py
100644 blob 2524fafbdbddeec582636b32a5f799b229451377	scripts/t5b_run_metadata.py
100644 blob 12d904537b10a0e0fe1d6f6f5a1b4a81b9070518	scripts/t5c_detached_controller.py
100644 blob 47fe1faefdc2feecab627f8465f862fcba14e826	scripts/t6_common.py
100644 blob 612394d5e0283f26e73989feff3fe6c28d9ceb8b	scripts/t6_detached_controller.py
100644 blob c321fde49fbc770d7301379a233b6ef7ef4d4b90	scripts/t6_extract.py
100644 blob 0683191bca6dae89c116c1a7f19534c4a46d4df5	scripts/t6_prompt_guard_data.py
100644 blob f6779f37de0965282d77e897933f224846e00e4c	scripts/t6_prompt_guard_score.py
100644 blob d6698710ddccf0677ed079ef6741b892fa257b1f	scripts/t6_prompt_guard_train.py
100644 blob 3f3785740caab26196654967ffa770e7b50c9c2e	scripts/t6_shield.py
100644 blob b874b0672ed66e549853ba1ecac2f0840f2c2ec6	scripts/t6_verify.py
100644 blob b6626bfa38226ab7c56ab3131f23b74c773c3bb0	scripts/t8_analyze.py
100644 blob 14fea014d61d5fcbfa95216ca6ea66a3d5a90eb9	scripts/t8_attacks.py
100644 blob fbcca708c90ba8a98369e7d709e0b434a6f77027	scripts/t8_common.py
100644 blob d60fbee1477e6086106573ecae0b6122dae46429	scripts/t8_conditions.py
100644 blob c4c6cbf9ea52de95c537f7e01ab79be412932efc	scripts/t8_detached_controller.py
100644 blob b7f2afe139ec542804f5424bb122a9c9507c25dc	scripts/t8_extract.py
100644 blob 41e0960ba9aeb111ee5364f25923b60e644e2b1e	scripts/t8_lcr.py
100644 blob 4a5735b2fde2a3991b8159641d10b563f5c8163d	scripts/t8_prompt_guard.py
100644 blob 69748bbe8e72aeabf2580fb570b612e4eb125e69	scripts/t8_verify.py
100644 blob 4e889af618241e8f935ea9b2c31c70bfa7abe73e	scripts/t8b_plan_estimate.py
100644 blob 5634f7e8dd555dd11c8b33b01decf2eb90fdaa13	scripts/t9_amendment_power.py
100644 blob bfd94118fddc07384edd19a78e318b3deed0cd17	src/elsa/__init__.py
100644 blob a1916c6c4a17d9d2db67c2967d5a674b5e904b56	src/elsa/attacks/__init__.py
100644 blob 52b4dd529f23a766a7150308e01a25997140deca	src/elsa/attacks/a1.py
100644 blob ed3edb18e7213a0a76e9dbdaaba83f6b99857bec	src/elsa/attacks/a2.py
100644 blob 36e5d6257f510aeaef0385e1047bd8f3c56ded48	src/elsa/attacks/a3.py
100644 blob 78cc18070e341c15f2dac5214dad9fa86cf7ad30	src/elsa/attacks/a4.py
100644 blob e9042b9b94ed251fff9b16f20a36e4db4a530359	src/elsa/attacks/a5.py
100644 blob 686e2ce898c9d2d3faab67b12381c069fbecb31f	src/elsa/attacks/a6.py
100644 blob f12db965d88cde1bb7e0b30fa673bbb2e64f38ec	src/elsa/attacks/a7.py
100644 blob 53a1a09e1a10b2362f4e4c0d05c6df406179f5f3	src/elsa/attacks/interfaces.py
100644 blob ddae8e6f551f02bd6299bac4a1eccc3d5ff88440	src/elsa/attacks/observability.py
100644 blob 3248229e3c18bb2cd1518ab650dfa19c6b3fea61	src/elsa/attacks/privacy.py
100644 blob 3235546499000bec3394fc059b4fa13a29c381d5	src/elsa/attacks/runtime.py
100644 blob 53570e02f5ec9865f079492c14d728b4242816d0	src/elsa/attacks/targets.py
100644 blob 2c5c390d27fda1e543f1f47a803b24f80d800ac9	src/elsa/data/__init__.py
100644 blob 2b3915e3e6883a4ed0102e348421bedde267b2b8	src/elsa/data/chains.py
100644 blob f19d515f1b67e5a09b937bd9dcf40b14b6823350	src/elsa/data/constraints.py
100644 blob 66d9a117c7e9684214ac3e7d982b719898f1063c	src/elsa/data/corpus.py
100644 blob 587c30ad7284cd32872e777c191eeab4ff8c7da9	src/elsa/data/requests.py
100644 blob 0a2fab68ff3e015517797af7fbe87eeb9154c1c0	src/elsa/data/reviews.py
100644 blob f2f50f1c70637f744da678fdb03feb00a97194a9	src/elsa/data/splits.py
100644 blob b0b65f014ae72583df103dae90c4f5a9e23b2a0e	src/elsa/defenses/__init__.py
100644 blob 73250080922cb336c33757809ffd41d92bd0f412	src/elsa/defenses/baselines/README.md
100644 blob 84c1f9ec5ec579e8bcbea971dc9ed80b1db65968	src/elsa/defenses/baselines/__init__.py
100644 blob 1bbc305716b675fd0d5bfa8ab7200fe5fc54dcd3	src/elsa/defenses/baselines/prompt_guard.py
100644 blob fdcf26748b6db5221a7822344e636f35581cd8f5	src/elsa/defenses/baselines/sanitizer.py
100644 blob aaac72c99993bc155f65dbc72ab82bd5fc9b35f5	src/elsa/defenses/baselines/shield.py
100644 blob aca36256c2d5ed080bd3280d50c05c8d91ddfd44	src/elsa/defenses/cgcr_state.py
100644 blob f534a7da56f6ba65999dd3dd28007b6b0951e73c	src/elsa/defenses/conditions.py
100644 blob 7241ebcbebe266b43dd95b811d2859e020bbe029	src/elsa/defenses/elsa/__init__.py
100644 blob 9a906e6747a8c9bd01b90feb9089290d4de9ae1b	src/elsa/defenses/elsa/cite_or_drop.py
100644 blob 49e8bb0edb96f76d2986dd8f47b5139d3e057424	src/elsa/defenses/elsa/licensed_state.py
100644 blob a40b2e02ba314da9d2534029f496f40b144803aa	src/elsa/defenses/elsa/origin_memory.py
100644 blob 12d35b6e73a3f04d9c5043e28ebe15dc8b08c04e	src/elsa/defenses/views.py
100644 blob 8ac6d91b437298e31a39b4ade1a4376a00be65c0	src/elsa/metrics/__init__.py
100644 blob 3c9fae3198e4f6f63c1ef9d60a892f570b0331ee	src/elsa/metrics/cost.py
100644 blob 94f55f088af8f9b9e935b04df07f66037c8215c7	src/elsa/metrics/laundering.py
100644 blob 4cdafc262d8c73f0c740199cbc2586b617d25992	src/elsa/metrics/outcomes.py
100644 blob 4d90a9404d3583df0d7486b593bf61b25a85a2d6	src/elsa/metrics/path_blocking.py
100644 blob 67e57bd0e741261f71856b3a673cc42bbbe6e054	src/elsa/metrics/stats.py
100644 blob 5adc209e19da3dfa6d102786247f3a47eb126cfa	src/elsa/metrics/utility.py
100644 blob 189cb6a1a55ae30ea51f8962db50202450cc7480	src/elsa/pipeline/__init__.py
100644 blob 76937f4997178a36ea7ec774ea8fd2d598a53fe5	src/elsa/pipeline/backend.py
100644 blob 1817f2268f690fc0299f3f6d8d5ac7892d16f789	src/elsa/pipeline/provenance.py
100644 blob 438827d21ca318e4fb8307220f2209193edc8a7d	src/elsa/pipeline/runner.py
100644 blob e2a102c1675923aaf1ba7e0d976668544dbb63da	src/elsa/pipeline/schema_audit.py
100644 blob 977203788eba59b2d4bf3bf04d0547e9e34b04c5	src/elsa/pipeline/schema_clip.py
100644 blob 6f1e24b67c706df1b7caa885b1f51448dfc212e9	src/elsa/stages/__init__.py
100644 blob 770415363d0894f126b6a82186c93695daa6c3a9	src/elsa/stages/common.py
100644 blob cb72f72227d123dbcac2029029d5d64a54ec76b2	src/elsa/stages/comparator.py
100644 blob 00c0b49a1dc8df927ba0b454be99c4444cca9ce2	src/elsa/stages/decider.py
100644 blob 232986d165d48e67c7c54762c490f739583ba753	src/elsa/stages/memory.py
100644 blob e6e105d7468ca8bc44cbc0fbe6ddcb2ffa53c85b	src/elsa/stages/planner.py
100644 blob 22347e7ad6c9af1b33f2387d94b32dce4ea6923e	src/elsa/stages/retriever.py
100644 blob bb1b09cc1a6a94d9b9e9bbfff9100f2cd59f746c	src/elsa/stages/shortlister.py
100644 blob 666dc9671fd1686fd0d7c3cc18f2415da78ccfb6	src/elsa/study/__init__.py
100644 blob c99d53573caa60fdc49ce4eab6aa464db6f898ad	src/elsa/study/controller.py
100644 blob 996b03d7fbc4044a24a7fd7c1de12f833d0c3ed0	src/elsa/study/preregistration.py
100644 blob 3b2e637ccb4834815d1004741ca9144b0cf1e4d1	src/elsa/utils/__init__.py
100644 blob 68c84109dfc0bf61a1c7862c99a97fd5ea84e1ce	src/elsa/utils/paths.py
100644 blob 6836ca5746fe8180e7e82a0d7f4bc3c13bb329d3	src/elsa/utils/runs.py
```

## Changes after `freeze-v1.1`

Output of `git diff --stat freeze-v1.1 HEAD -- src scripts configs`:

```text
 scripts/make_figures.py       |  17 ++--
 scripts/make_paper_figures.py | 232 ++++++++++++++++++++++++++++++++++++++++++
 2 files changed, 243 insertions(+), 6 deletions(-)
```

| File | Commit | Reason |
|---|---|---|
| `scripts/make_figures.py` | `6527cf9` (T10: final study complete) | Presentation only. The colour of each condition is now fixed per condition instead of by position in the figure, and the y-axis tick locator and percent labels were changed. No computed value changes. The commit message records this as a post-freeze deviation. |
| `scripts/make_paper_figures.py` | `9f35428` (T12: manuscript) | New file. It draws the manuscript's Figs. 2 and 3 (`fig_stage_outcomes.pdf`, `fig_decision_utility.pdf`) from `analysis/summary.json` and `tables/T1_primary.csv` of the T10 run. It reads logged results only and runs no model or analysis. |

No file under `src/` or `configs/` changed after `freeze-v1.1`.

`docs/preregistration.md` differs from `freeze-v1.1` by one line. That change is commit `9b44b3d`, which records the `freeze-v1.1` commit hash in the document. It is the only change to the protocol text since the tag.

## Release edits

For this public copy, comments and docstrings were edited in the files below to remove references to internal working documents that are not released; they now point to `docs/definitions.md` or `docs/preregistration.md`. These edits change the files' blob hashes but not their behavior. For every edited Python file, the syntax tree with docstrings removed is identical to the `freeze-v1.1` version, except for the two message strings listed. For every edited YAML file, the parsed content is identical, except for `cgcr_root` in `configs/paths.yaml`, which was a local path and is now `../cgcr-ranking` (it can be overridden with `ELSA_CGCR_ROOT`). The frozen commits are kept in the authors' repository and can be made available on request.

| File | Edit |
|---|---|
| `configs/paths.yaml` | `cgcr_root` local path replaced by `../cgcr-ranking` |
| `configs/conditions.yaml`, `configs/metrics.yaml`, `configs/t8_pilot.yaml`, `configs/prompt_guard.yaml` | comments only |
| `configs/prompts/README.md` | one descriptive sentence |
| `src/elsa/defenses/conditions.py`, `src/elsa/defenses/elsa/licensed_state.py`, `src/elsa/attacks/targets.py`, `src/elsa/metrics/outcomes.py`, `src/elsa/study/preregistration.py` | docstrings only |
| `scripts/cgcr_snapshot.py`, `scripts/final_detached_controller.py`, `scripts/run_attacks_t5.py`, `scripts/run_t6.py`, `scripts/run_t6_conditions.py`, `scripts/t5_detached_controller.py`, `scripts/t6_prompt_guard_data.py`, `scripts/t8_common.py`, `scripts/t8_conditions.py`, `scripts/t8_detached_controller.py`, `scripts/t8_lcr.py` | comments and docstrings only |
| `scripts/run_final.py` | docstring, and the wording of one printed hint |
| `scripts/t8_analyze.py` | docstrings, and the wording of the paired-LCR description string |
| `results/*/analysis*/summary.json` (three files) | the same paired-LCR description string; no number changed |
| `docs/preregistration.md` | see the note at the top of the file |
| `docs/disclosure_policy.md` | one sentence |
