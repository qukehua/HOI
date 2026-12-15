"""Compatibility entry point. See stage1.train."""
from .stage1.train import *  # noqa: F401,F403

if __name__ == "__main__":
    from .stage1.train import main
    main()
