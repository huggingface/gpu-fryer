# GPU fryer 🍳

GPU fryer is a tool to stress test GPUs and detect any abnormal thermal throttling or performance degradation.
It is especially useful to test GPUs running ML inference or training workloads for which
performances are dictated by the slowest GPU in the system.

We use it at [Hugging Face](https://huggingface.co) 🤗 to monitor our HPC clusters and ensure that all GPUs are running at peak performance.

![cooking.jpg](./assets/cooking.jpg)

## Quickstart

Use Docker:

```bash
docker run --gpus all ghcr.io/huggingface/gpu-fryer:1.3.0 60
```

See [Requirements](#requirements) for the supported drivers and GPUs.

## Requirements

The Docker image contains CUDA 13.5. The host needs the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

| GPU                 | NVIDIA driver                                                 | CUDA (if you do not use Docker) |
|---------------------|---------------------------------------------------------------|---------------------------------|
| Vera Rubin          | R620 or later (tested with 620.70.10)                         | 13.5                            |
| Turing to Blackwell | R620 or later, or data center branch R580, R595, R610 or R615 | 12.9 or later                   |
| Volta (V100)        | Use the `1.1.0` image (CUDA 12.9)                             | 12.9                            |

CUDA 13 does not support Maxwell, Pascal and Volta GPUs.

## Usage

```
$ gpu-fryer 60  # Run the test for 60 seconds
...
GPU #7:  51494 Gflops/s (min: 50577.53, max: 51677.05, dev: 51493.79)
         Temperature: 48.83°C (min: 47.00, max: 50.00)
         Throttling HW: false, Thermal SW: false, Thermal HW: false
All GPUs seem healthy
```

```
Usage: gpu-fryer [OPTIONS] [DURATION_SECS]

Arguments:
  [DURATION_SECS]  Duration in seconds to burn the GPUs [default: 60]

Options:
      --json
          Output JSON to stdout instead of human-readable text
      --nvml-lib-path <NVML_LIB_PATH>
          Path to NVIDIA Management Library (libnvidia-ml.so)
      --tolerate-software-throttling
          Tolerate software throttling if the TFLOPS are in the acceptable range
      --tflops-tolerance <TFLOPS_TOLERANCE>
          TFLOPS tolerance (%) compared to best GPU If the TFLOPS are within `tflops_tolerance`% of the best performing GPU, test will pass [default: 10]
      --use-fp32
          Use FP32 precision. If unset, will use FP32 if no GPUs support BF16 or FP8
      --use-bf16
          Use BF16 precision. GPU must support BF16 type. If unset, will use BF16 only if all GPUs support it
      --use-fp8
          Use FP8 precision. GPU must support FP8 type
      --gpus <GPUS>
          GPU list, comma-separated. Starts with 0 and follows current CUDA numbering. All GPUs are used if not passed
  -h, --help
          Print help
  -V, --version
          Print version
```

GPU fryer relies on NVIDIA's CUDA toolkit to run the stress test, so make sure
that the dynamic linker can find the CUDA libs (for example with `LD_LIBRARY_PATH`).
NVML is used to monitor the GPU's temperature and throttling, in case of non default
installations, you can use the `--nvml-lib-path` flag to specify the path to `libnvidia-ml.so`.

GPU fryer checks for homogeneous performance across all GPUs in the system (if multiple GPUs are present) and reports
any performance degradation or thermal throttling.
There is currently no absolute performance metric. For reference:

| GPU                         | FP32 (TFLOPS)  | BF16 (TFLOPS)  | FP8 (TFLOPS)   |
|-----------------------------|----------------|----------------|----------------|
| NVIDIA V100-SXM2-16GB HBM2  | ~14            | n/a            | n/a            |
| NVIDIA V100-SXM2-32GB HBM2  | ~14            | n/a            | n/a            |
| NVIDIA A100-PCIE-40GB HBM2  | ~106           | ~224           | n/a            |
| NVIDIA A100-SXM4-80GB HBM2e | ~130           | ~270           | n/a            |
| NVIDIA H100-SXM5-80GB HBM3  | ~373           | ~730           | ~1530          |
| NVIDIA GH200 480GB HBM3e    | ~363           | ~705           | ~1660          |
| NVIDIA GB200-NVL72 186GB HBM3e    |  ~790              | ~1550          | ~4300          |


## Installation

```bash
$ cargo install --git https://github.com/huggingface/gpu-fryer --tag v1.3.0
```

The build links to the CUDA libraries, so install the CUDA toolkit first (see [Requirements](#requirements)).

## How it works

GPU fryer creates two 8192x8192 matrix and performs a matrix multiplication using CUBLAS.
Test allocates 90% of the GPU memory to write results in a ring buffer fashion.

If GPU is BF16 capable, it will use BF16 precision instead of FP32 to stress the Tensor Cores.
You can also use FP8 precision if the GPU supports it, you will get higher TFLOPS but likely less GPU power draw (not
recommended for a throttling test).

With a 8xNVIDIA H100 80GB HBM3 system, we get the following results:

![utilization.png](assets/utilization.png)
![tensorcores.png](assets/tensorcores.png)

## Acknowledgements

The awesome [GPU Burn](https://github.com/wilicc/gpu-burn), very similar tool but looking at computational errors.
