"""Write the Rubin/LSST survey footprint to CRStools/mask_fp as a HEALPix map.

The map comes straight from the Rubin scheduler, the code that will run the
survey: ``rubin_scheduler.scheduler.utils.get_current_footprint`` (the
``CurrentAreaMap`` baseline). Every pixel holds a small integer code for the
footprint region it belongs to (0 = not observed); the code -> name table is in
the FITS header (``REGION<n>`` keys) and in ``CRStools.skymap.LSST_REGIONS``.

Needs rubin-scheduler and its data (``scheduler/dust_maps`` only)::

    pip install rubin-scheduler
    export RUBIN_SIM_DATA_DIR=/somewhere/rubin_data
    scheduler_download_data --dirs scheduler
    python scripts/make_lsst_footprint.py --nside 128
"""
import argparse
import datetime
from pathlib import Path

import healpy as hp
import numpy as np
import rubin_scheduler
from rubin_scheduler.scheduler.utils import get_current_footprint

# Fixed order so codes are stable between scheduler versions; code = index + 1.
REGIONS = ("lowdust", "euclid_overlap", "virgo", "bulgy", "LMC_SMC",
           "nes", "dusty_plane", "scp")

OUT_DIR = Path(__file__).resolve().parents[1] / "CRStools" / "mask_fp"


def main(nside):
    _, labels = get_current_footprint(nside)
    unknown = set(np.unique(labels)) - set(REGIONS) - {""}
    if unknown:
        raise ValueError(f"new footprint regions {unknown}: add them to REGIONS")
    codes = np.zeros(labels.size, np.uint8)
    for i, name in enumerate(REGIONS):
        codes[labels == name] = i + 1

    header = [("SOURCE", "rubin_scheduler get_current_footprint"),
              ("RSVERS", rubin_scheduler.__version__, "rubin_scheduler version"),
              ("DATE", datetime.date.today().isoformat()),
              ("COORDSYS", "C", "equatorial (ICRS)")]
    header += [(f"REGION{i + 1}", name) for i, name in enumerate(REGIONS)]
    out = OUT_DIR / f"lsst_footprint_rubin_nside{nside}.fits"
    hp.write_map(out, codes, nest=False, coord="C", dtype=np.uint8, overwrite=True,
                 column_names=["REGION"], extra_header=header)

    area = hp.nside2pixarea(nside, degrees=True)
    for i, name in enumerate(REGIONS):
        print(f"{name:15s} {np.sum(codes == i + 1) * area:8.0f} deg2")
    print(f"{'total':15s} {np.sum(codes > 0) * area:8.0f} deg2  -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nside", type=int, default=128)
    main(p.parse_args().nside)
