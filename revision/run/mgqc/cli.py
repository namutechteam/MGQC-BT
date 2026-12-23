"""One entry point for every experiment in the paper.

    python -m mgqc list
    python -m mgqc show accuracy
    python -m mgqc run accuracy --configs A1,B5 --seeds 20 --jobs 26
    python -m mgqc selftest

`run` passes everything after the experiment name straight to that experiment's
own parser, so the per-experiment flags are unchanged from the scripts these
modules were assembled from. `python -m mgqc run accuracy --help` prints them.
"""
import argparse
import sys

from . import __version__
from .experiments import REGISTRY, load


def cmd_list(_):
    width = max(len(k) for k in REGISTRY)
    print(f"\n  {len(REGISTRY)} experiments\n")
    for name in REGISTRY:
        e = REGISTRY[name]
        print(f"  {name:<{width}}  {e.summary}")
    print("\n  python -m mgqc show <name>   for the outputs and the "
          "manuscript items it feeds\n")
    return 0


def cmd_show(args):
    if args.name not in REGISTRY:
        print(f"  unknown experiment: {args.name}")
        return cmd_list(args) or 1
    e = REGISTRY[args.name]
    print(f"\n  {args.name}\n")
    print(f"    what        {e.summary}")
    print(f"    writes      {e.produces}")
    print(f"    feeds       {e.manuscript}")
    print(f"    module      mgqc.experiments.{e.module}")
    print(f"\n  python -m mgqc run {args.name} --help\n")
    return 0


def cmd_run(args):
    if args.name not in REGISTRY:
        print(f"  unknown experiment: {args.name}\n")
        return cmd_list(args) or 1
    mod = load(args.name)
    if not hasattr(mod, "main"):
        print(f"  {args.name} has no main()")
        return 1
    rc = mod.main(args.rest)
    return 0 if rc is None else rc


def cmd_selftest(args):
    from . import selftest
    return selftest.main(args.rest) if hasattr(selftest, "main") else _run_selftest()


def _run_selftest():
    from . import selftest
    import runpy
    runpy.run_module("mgqc.selftest", run_name="__main__")
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        prog="mgqc",
        description="Bond-type-conditioned coupling in graph-structured "
                    "quantum circuits - experiment runner.")
    p.add_argument("--version", action="version", version=f"mgqc {__version__}")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("list", help="every experiment and what it does")
    s.set_defaults(fn=cmd_list)

    s = sub.add_parser("show", help="what one experiment writes and feeds")
    s.add_argument("name")
    s.set_defaults(fn=cmd_show)

    s = sub.add_parser("run", help="run one experiment")
    s.add_argument("name")
    s.add_argument("rest", nargs=argparse.REMAINDER,
                   help="flags for that experiment; try --help")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("selftest", help="gradient and measurement checks")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_selftest)
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if not getattr(args, "fn", None):
        p.print_help()
        return 0
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
