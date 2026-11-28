"""run_mod.py MODULE ARGS...: run a harness module with the MPK build importable (torch stays the harness one)."""
import runpy, sys
sys.path.insert(0, "/root/bl/mpk/common")
import mpk_common  # noqa: F401  (sets sys.path for mirage)
mod = sys.argv[1]; sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name="__main__")
