"""Weights & Biases setup that never stops a run: retry the connection, then fall back to offline logging."""
import time


def init_wandb(retries: int = 3, wait: float = 30.0, **kwargs):
    """`wandb.init(**kwargs)` with retries; if the server stays unreachable, log offline instead
    (upload later with `wandb sync <run dir>`). Returns the run."""
    import wandb

    for attempt in range(1, retries + 1):
        try:
            return wandb.init(settings=wandb.Settings(init_timeout=180), **kwargs)
        except Exception as e:  # network / server errors
            print(f"[wandb] init failed ({type(e).__name__}: {e}); attempt {attempt}/{retries}", flush=True)
            try:
                wandb.finish()
            except Exception:
                pass
            time.sleep(wait)
    print("[wandb] server unreachable: logging offline; upload later with `wandb sync`", flush=True)
    return wandb.init(mode="offline", **kwargs)
