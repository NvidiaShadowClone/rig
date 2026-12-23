# AutoRig 0.7.0 validation

Linux with Blender 4.3.2, one logical CPU per job, 2 GiB virtual address space per process. The machine has more physical RAM. Blender peak resident memory excludes other applications and the OS. Concurrent testing, especially during the finger fixture, affected wall time. These are single runs and do not establish a hardware minimum. The two supplied GLBs use previously tuned profiles.

| Input | Seconds | Blender peak MiB | Peak stretch before → after | Worst P99 before → after |
|---|---:|---:|---:|---:|
| bdzudph4 | 8.26 | 308 | 4.491 → 3.355 | 1.678 → 1.549 |
| 0d5pz78p | 8.95 | 312 | 3.344 → 3.344 | 2.059 → 2.025 |
| Nathan | 5.84 | 591 | Original animation | Original weights |
| Sophia | 9.83 | 608 | Original animation | Original weights |
| Finger mannequin | 84.78 | 772 | 4.372 → 4.214 | 1.380 → 1.353 |

All 15 format checks passed. The measurements compare the selected body weights before and after refinement on the same poses. Lower stretch ratios indicate less elongation. The worst collapsed triangle share on the finger mannequin increased from 0.0122% to 0.0162% within the allowed tolerance. Both GLBs had lower worst collapse rates. Review joint motion in your own clips before using a rig in production.

# AutoRig 0.5.0 performance notes

## Full export checks

Linux, Blender 4.3.2, one logical CPU pinned with taskset, automatic thread selection, 2 GiB virtual address space per process via prlimit. Each job exported BLEND, FBX and GLB with strict settings. Wall time includes startup and validation. Peak resident memory is the Blender child process high-water mark reported by Linux getrusage, excluding the OS and other applications. The host had more physical RAM. These are individual runs and do not establish a minimum hardware specification.

| Model | Seconds | Peak MiB | Result |
|---|---:|---:|---|
| bdzudph4 | 6.03 | 307 | 21 deform bones, 22 control checks |
| 0d5pz78p | 6.08 | 315 | 21 deform bones, 22 control checks |
| rp_nathan_animated_003_walking | 4.84 | 590 | 88 original bones, five animation samples |
| rp_sophia_animated_003_idling | 7.94 | 610 | 88 original bones, five animation samples |
| mannequin_fingers | 35.63 | 770 | 51 deform bones, 22 control checks |

The two GLBs use the previously tuned body profiles. The two animated FBXs retain their original skeletons. Their unchanged FBX copies passed a SHA-256 comparison. Converted BLEND and GLB files were reopened and sampled at the source frame rate. Newly fitted skeletons and all three associated formats were checked in Blender. Both supplied GLBs produced the same joint coordinates and deformation scores as version 0.4.0.

The dense finger fixture initially hit a memory limit during heat binding. Computing heat before geometry weights and releasing unused memory earlier let that test finish with heat binding. If Auto mode sees a recognized native crash during heat binding before output is written, it can retry once using geometry weights on one worker. The retry still has to pass the current checks. It can give different deformation than the heat solver. The report records any recovery. Unrelated crashes, explicit heat-only requests and validation rejections do not trigger this retry.

## Isolated weight smoothing

The synthetic test used 300,000 vertices, 900,000 edges, 51 weight channels, one CPU and a 3 GiB address-space cap. Both builds produced the six-pass and 18-pass results. Version 0.5.0 shares the first six passes, accumulates neighbor values for one bone at a time and normalizes in blocks. This benchmark omits import, skeleton fitting, native heat solving, motion checks and export.

| Version | Seconds | Peak process MiB |
|---|---:|---:|
| 0.4.0 | 39.86 | 644 |
| 0.5.0 | 19.53 | 290 |

Both runs had valid normalized weights with up to four influences. Sampling every hundredth vertex at both checkpoints found a maximum absolute weight difference below 0.0000004 and no dominant-bone changes. Full export gains depend on the model and some jobs can take longer. To reproduce the isolated workload, run python tests/benchmark_smoothing.py with NumPy installed. Optionally pass a prior engine directory as the first argument.

## Limits

The memory policy controls concurrency and temporary buffers. Blender still needs memory for the full input, images, animation, output and its own internal solvers. No mesh decimation or reduced strict validation thresholds are used. For a busy computer close unused programs and try BLEND alone first. Unsupported geometry can still require manual correction. Windows and macOS performance were not measured.
