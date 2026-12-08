# Archived π0.5 LIBERO-PRO experiments

This collection contains frozen prompt curricula and training settings for 12 groups. Each of the four LIBERO suites (10, goal, object, spatial) has three perturbations (task, object, swap). The files come from research revision `605e0a6d117473b7237df83a5b60890658d43d11`.

[Look up a suite and perturbation in the index](index.json). Each entry lists its PPO baseline and maps each PDE config to the JSON file it loaded. The archive includes 34 PDE configs, 12 baseline configs, their six shared Hydra config files, and 25 curriculum JSON files. Some groups have multiple variants or a single-task ablation. The mapping from variants to individual paper curves remains unverified.

For example, the [LIBERO-10 object-perturbation config](libero_pro_object_10_v5_ema_ppo_openpi_pi05_2nodes.yaml) uses [this curriculum](curricula/libero_pro_object_10_v5.json). Its [PPO baseline](libero_10_ppo_openpi_pi05_object.yaml) uses the same suite and perturbation. The starting policy is [RLinf-Pi05-LIBERO-SFT](https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-SFT).

## Inspect a frozen pool

From the repository root, this prints the candidate prompts and empirical success rates for task 1 in that group.

```bash
python -c 'import json; from pathlib import Path; p = Path("archives/libero-pro-pi05/curricula/libero_pro_object_10_v5.json"); print(json.dumps(json.loads(p.read_text())["1"], indent=2))'
```

The JSON files retain the original task IDs, canonical goals, scores, repeated candidates, and empty pools. Filenames and numeric training settings follow the research configs. The public copies use environment variables for archive, model, and log paths, omit site-specific launch comments, and leave the logging account unset. Historical resume settings identify the checkpoint step where recorded.

These config files describe the research runner. The public training command uses a separate per-task JSON schema with checkpoint identity and rollout counts. Pointing its `pde.pool_dir` directly at this archive will fail schema validation. The original counts cannot be inferred from success rates alone. See the [reproduction guide](../../docs/REPRODUCTION.md) for the public training workflow and verification status.
