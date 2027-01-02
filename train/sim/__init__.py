"""The worm simulator in JAX, for slopes by autodiff. One worm or many per call."""
import os

os.environ.setdefault(
    "XLA_FLAGS", f"--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count={os.cpu_count()}")
