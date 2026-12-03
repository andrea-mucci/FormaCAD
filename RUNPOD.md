# Run Phase 0 on one RTX 4090

Upload **cad4090.zip**. It contains the training benchmark, runner, cost calculator, local CAD summary and this guide. The Pod generates its timing inputs locally. No dataset upload, Git login, API key, FreeCAD installation or pretrained weights are needed. Keep the independent CAD extraction work on the CPU machine.

The runner does **not** purchase, stop or terminate a Pod. You control billing in the Runpod console.

## 1. Prepare before starting the billing clock

Save cad4090.zip locally. If rebuilding it, run `make runpod-package` from the full project. Keep the filename unchanged. Sign in to [Runpod](https://console.runpod.io/) and check available credit and [live rates](https://www.runpod.io/pricing). Consider setting a reminder to check the Pod after 30 minutes.

| Pod setting | Selection |
|---|---|
| Product | Pods, on demand |
| GPU | One NVIDIA GeForce RTX 4090 with 24 GB VRAM |
| Template | Official Runpod PyTorch with JupyterLab, Python 3.10+ and recent CUDA-enabled PyTorch (2.5+ with RMSNorm) |
| CPU and host RAM | Default allocation. Prefer at least 8 GB available host RAM |
| Container disk | Keep the template default or allow 30–50 GB |
| Volume disk | 10 GB mounted at /workspace, or the smallest available size with 4 GiB free |
| Network volume | None needed |
| Connection | JupyterLab HTTP service, usually port 8888. Keep template authentication enabled |
| Startup command | Leave the template default so JupyterLab starts |

Check the actual hourly price before selecting Deploy. At $0.89/hour, 30 minutes costs about $0.45 and two hours about $1.78, plus storage and applicable taxes. These are elapsed-time examples. Setup, idle time, failed runs and downloading all count while the Pod is running. The runner's rate argument only calculates estimates. It sets no spending cap.

## 2. Upload and launch

Open the running Pod, choose **Connect**, then **Jupyter Lab** under HTTP Services. In the file browser, navigate to /workspace and upload cad4090.zip using the up-arrow button or drag and drop. Open a **Terminal** from the JupyterLab launcher. The commands below run on the Pod.

```sh
cd /workspace
nvidia-smi
python -m zipfile -e cad4090.zip .
cd cad4090
sha256sum -c SHA256SUMS
```

Confirm the device is an RTX 4090 and every checksum says OK. If the template uses python3, substitute python3 throughout. Replace 0.89 with your displayed hourly compute rate.

```sh
python -m cadbench.runpod --rate 0.89 --detach
tail -f runs/4090/runner.log
```

The first command launches a detached process. A process ID confirms launch only. Read the log for hardware checks and actual progress. Ctrl+C stops the log viewer. The benchmark continues if the terminal disconnects while the Pod remains running.

## 3. Understand the measurements

The runner checks the GPU, BF16 support, PyTorch APIs and disk space. It tests microbatches of 1, 2, 4 and 8 sequences at 2,048 tokens. Accumulation keeps full updates at 131,072 token positions. Each screening run uses one warm-up update and two timed updates. A CUDA memory failure during screening excludes that size. Other errors stop the run.

The fastest passing screen selects the batch for three fresh runs of the 97,536,768-parameter decoder. Each starts from the same seed and uses two excluded warm-up updates followed by exactly 10,000,000 timed targets. The runs measure software and hardware variability. They are not independent training-quality experiments. Short screening measurements can be noisy.

Each trial checks a temporary checkpoint by replaying a diagnostic optimizer update. Only measurements and logs are retained. The tiny procedural byte stream exercises the full vocabulary projection. It cannot predict design accuracy or production data loading costs.

The December 2026 RTX 4090 run took 369 seconds for the sweep and three repeats, including replay. Median throughput was 103,850 tokens/s. Allow additional rental time for provisioning, transfer and verification. If CUDA initialization fails, try a small tensor allocation in a fresh process. Terminate an unusable Pod promptly and check the new hourly rate before retrying on another host.

## 4. Monitor and recover

From any new JupyterLab terminal, run the following.

```sh
cd /workspace/cad4090
cat runs/4090/status.json
tail -30 runs/4090/runner.log
tail -12 runs/4090/repeat-1/train.log
```

The last file appears when the first long trial starts. Substitute the current stage from status.json. Training logs update every ten optimizer steps. The archive is refreshed between stages, so its presence alone does not mean the run finished.

- **No status file** usually means the hardware check failed. Check runner.log, nvidia-smi, available disk and `python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'`. Use an official recent CUDA PyTorch template. Installing the local CPU lock on the Pod would disable GPU training.
- **Interrupted process**. First check whether it is still running. If it exited, rerun the launch command in the same folder with the same rate and environment. A lock prevents concurrent work. Verified trials are reused. An interrupted trial restarts from its beginning. Runtime or source changes require a fresh folder, for example `--output runs/retry`. Use that folder for all later paths.
- **Memory failure during a full repeat**. Check for other workloads and restart after freeing GPU memory. If the fastest screen remains unstable, preserve the logs and use the command below to repeat the full suite with smaller batches. Substitute the actual hourly price again and use runs/smaller for the remaining paths.
- **Checkpoint mismatch or other error**. Save runner.log and the affected trial log before terminating. Do not use failed results for pricing.

```sh
python -m cadbench.runpod --rate 0.89 --max-batch 2 --output runs/smaller --detach
```

## 5. Download and verify before termination

Wait for the final report. Run these commands on the Pod.

```sh
cd /workspace/cad4090
cat runs/4090/REPORT.md
python -m cadbench.runpod --verify runs/4090/results.zip
```

Verification requires three successful target runs and recalculates the median and projected cost. Look for `"status": "complete"` and `"measured_tokens": 30000000`. In JupyterLab refresh the file browser, open cad4090 / runs / 4090, right-click **results.zip** and choose **Download**. Confirm the file opens locally and includes REPORT.md, summary.json, hardware.json and all three repeat summaries. Keep the ZIP for analysis.

For an independent local check, run the matching project's verifier from the local project root. Adjust the download path if needed. Standard Python on Linux is sufficient.

```sh
python -m cadbench.runpod --verify ~/Downloads/results.zip
```

The forecast uses the median speed, the specified hourly rate, two billion tokens and 25% additional time. The range reflects the fastest and slowest repeats. Peak allocated and reserved memory are PyTorch measurements. They exclude some device overhead. Runner cost omits setup, idle time and any intervals lost to abrupt interruption.

## 6. End billing

Once the downloaded results are safe, return to **Pods**, select this benchmark Pod, stop it if needed, then **Terminate** and confirm. Check that the Pod is gone. Termination deletes its local disks. Stopping alone can leave recurring volume charges. A separately created network volume persists independently.

Runpod references cover [connecting through JupyterLab](https://docs.runpod.io/pods/connect-to-a-pod), [disk billing](https://docs.runpod.io/pods/pricing) and [terminating a Pod](https://docs.runpod.io/pods/manage-pods).
