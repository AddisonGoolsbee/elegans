"""The worm simulator in JAX, for slopes by autodiff. One worm per call, batched with vmap."""
import os

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
