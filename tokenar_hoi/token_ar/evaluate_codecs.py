"""Compatibility entry point. See vae.evaluate."""
from .vae.evaluate import *  # noqa: F401,F403

if __name__ == "__main__":
    from .vae.evaluate import main
    main()
