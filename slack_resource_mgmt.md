Update on resource management for onit — what the agent now does itself, what it reports live, and the system-level guarantees that back it up.

*1. What onit enforces in-process (no operator setup needed)*

• Thread caps — every spawned process gets OMP_NUM_THREADS / OPENBLAS_NUM_THREADS / MKL_NUM_THREADS / NUMEXPR / VECLIB / BLIS / RAYON pinned to ONIT_MAX_THREADS (default *4* threads). This stops numpy/torch/polars from spawning one thread per core on a 256-core machine. Operators widen it with ONIT_MAX_THREADS=all or a higher number.
• GPU caps — every spawned process gets CUDA_VISIBLE_DEVICES limited to ONIT_MAX_GPUS (default *1* device, GPU0). This is a visibility cap, not a hard ceiling — the hard GPU guarantee comes from docker (below).
• Child processes are also reniced (lower priority) and put in the I/O idle class on Linux, so onit yields to real workloads under contention.

*2. Live resource footer*

A sampling thread now renders one line per agent response, e.g.:

`CPU sys 2%  agent 107% 0.5 GB  cores 256  disk 70% 507 GB free w89 KB/s r0 B/s  GPU7 99% 22.9/40.0 GB`

• CPU sys — system-wide CPU load; agent — onit's own process tree CPU + memory.
• cores N — logical core count of the host, for context when reading the percentages.
• disk — disk usage, free space, and read/write rates.
• GPU segment: before attribution lands, it shows `GPU tba` (to be assigned); once the fd walk / compute-app query identifies the card the agent is actually using, it switches to e.g. `GPU7 99% 22.9/40.0 GB` (util% + used/total memory). It no longer guesses GPU0 when idle, and boxes without a GPU show no GPU segment at all.

*3. Hard guarantees still come from the system level (kernel/docker — nothing inside the child can evade these)*

CPU and Memory (example: 2 cores, 8 GB RAM) — a systemd slice or container cgroup per session is enforced by the kernel:

• CPU: CPUQuota=200% = 2 cores, absolutely, regardless of threads, nice values, or env overrides.
• Memory: MemoryMax=8G = kernel rejects allocations past 8G and kills the cgroup.

GPU — docker limits the visible device:

• docker run -e NVIDIA_VISIBLE_DEVICES=7

Putting it all together when launching a session container:

`docker run --cpus=2.0 -m 8g --name onit-session-1 -e NVIDIA_VISIBLE_DEVICES=7 ...`

So the layering is: agent-side caps (threads, GPU visibility) → live footer for visibility → kernel/docker cgroups as the true hard ceiling. If we want stronger isolation than the defaults, the docker flags above are the knob to turn.
