"""Run a pipeline:  python -m pipelines <name> [options]   (python -m pipelines <name> -h for options)

  python -m pipelines all      run every pipeline in order (locations → drive_time → population →
                               competitors → affluence → neighbourhoods). Re-runs reuse cached
                               downloads and server replies, so they only fetch what is new.
"""

import importlib
import sys
import time

PIPELINES = {
    "locations": "pipelines.locations",
    "drive_time": "pipelines.drive_time",
    "population": "pipelines.population",
    "competitors": "pipelines.competitors",
    "affluence": "pipelines.affluence",
    "neighbourhoods": "pipelines.neighbourhoods",
    "site": "pipelines.site",
    "site_vision": "pipelines.site_vision",
    "street_view": "pipelines.street_view",
    "discovery": "pipelines.discovery",
    "lookup": "pipelines.lookup",
    "rivals": "pipelines.rivals",
    "pois": "pipelines.pois",
    "metro": "pipelines.metro",
    "lookup_pack": "pipelines.lookup_pack",
}
ALL = ["locations", "drive_time", "population", "competitors", "affluence", "neighbourhoods"]

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in [*PIPELINES, "all"]:
        sys.exit(__doc__ + "\nAvailable: all, " + ", ".join(PIPELINES))
    if sys.argv[1] == "all":
        t0 = time.time()
        for name in ALL:
            print(f"\n=== {name} ===", flush=True)
            importlib.import_module(PIPELINES[name]).main([])
        print(f"\nAll pipelines done in {time.time() - t0:.0f} s. Outputs: data/features/", flush=True)
    else:
        importlib.import_module(PIPELINES[sys.argv[1]]).main(sys.argv[2:])
