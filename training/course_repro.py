"""Seed Python, NumPy and PyTorch; launch before Python hash randomization starts."""

import argparse
import os
import random
import runpy
import subprocess
import sys
from pathlib import Path


def validate_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")


def optional_import(name):
    try:
        return __import__(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return None


def seed_all(seed, deterministic=False):
    """Seed installed libraries. Independent generators need their own seed."""
    validate_seed(seed)
    random.seed(seed)
    versions = {"python": sys.version.split()[0], "seed": seed,
                "python_hash_seed": os.environ.get("PYTHONHASHSEED"), "deterministic": deterministic}
    numpy = optional_import("numpy")
    if numpy is not None:
        numpy.random.seed(seed)
        versions["numpy"] = numpy.__version__
    torch = optional_import("torch")
    if torch is not None:
        torch.manual_seed(seed)
        if deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True)
        versions["torch"] = torch.__version__
    return versions


def seed_worker(worker_id):
    """Use with DataLoader(worker_init_fn=seed_worker, generator=...)."""
    import torch

    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    numpy = optional_import("numpy")
    if numpy is not None:
        numpy.random.seed(seed)


def torch_generator(seed):
    import torch

    validate_seed(seed)
    return torch.Generator().manual_seed(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("script", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    validate_seed(args.seed)
    script = args.script[1:] if args.script[:1] == ["--"] else args.script
    if not script:
        parser.error("Provide a training script after --")
    if not args.child:
        environment = {**os.environ, "PYTHONHASHSEED": str(args.seed)}
        command = [sys.executable, str(Path(__file__).resolve()), "--seed", str(args.seed), "--child"]
        if args.deterministic:
            command.append("--deterministic")
        return subprocess.call([*command, "--", *script], env=environment)
    seed_all(args.seed, deterministic=args.deterministic)
    sys.argv = script
    sys.path.insert(0, str(Path(script[0]).resolve().parent))
    runpy.run_path(script[0], run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
