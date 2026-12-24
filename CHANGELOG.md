# Changelog

For versions before 1.3.0, see the [GitHub releases](https://github.com/huggingface/gpu-fryer/releases).

## 1.3.0

### Upgrade notes

- The Docker image contains CUDA 13.5. It needs an R620 or later driver, or data center driver branch R580, R595, R610 or R615. See [Requirements](README.md#requirements).
- A GPU that has a thermal or hardware slowdown while it is power-capped now fails the test. Version 1.2.0 did not detect this case.

### Features

- Support NVIDIA Vera Rubin GPUs, with CUDA 13.5 ([#34](https://github.com/huggingface/gpu-fryer/pull/34)) by [@skirsten](https://github.com/skirsten)
- Show all active throttle reasons in the progress output, and add the `throttle_reasons` list to the JSON output ([#37](https://github.com/huggingface/gpu-fryer/pull/37)) by [@daniel-tolan-qmls](https://github.com/daniel-tolan-qmls)

### Bug fixes

- Fix an overflow that made the average FLOPS incorrect on long runs, for example after approximately 3.3 hours on a B300 ([#35](https://github.com/huggingface/gpu-fryer/pull/35)) by [@daniel-tolan-qmls](https://github.com/daniel-tolan-qmls)
- Detect throttle reasons that occur together, and count the hardware power brake as hardware throttling ([#37](https://github.com/huggingface/gpu-fryer/pull/37)) by [@daniel-tolan-qmls](https://github.com/daniel-tolan-qmls)
- Report GPUs with 0 FLOPS when `--tolerate-software-throttling` is set and the GPUs are throttled ([#37](https://github.com/huggingface/gpu-fryer/pull/37)) by [@daniel-tolan-qmls](https://github.com/daniel-tolan-qmls)

### Dependencies

- Use the `cudarc` 0.19 and `float8` 0.7 crates from crates.io, so that `cargo install gpu-fryer` installs the current version

### CI

- Pin GitHub Actions to commit SHAs ([#23](https://github.com/huggingface/gpu-fryer/pull/23), [#32](https://github.com/huggingface/gpu-fryer/pull/32))
- Add weekly Dependabot updates for GitHub Actions ([#27](https://github.com/huggingface/gpu-fryer/pull/27))
- Set `GITHUB_TOKEN` permissions for each job ([#33](https://github.com/huggingface/gpu-fryer/pull/33))
