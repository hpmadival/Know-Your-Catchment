"""Build the IMD pack for Know Your Catchment (run in Google Colab, about once a year).

In a Colab notebook, run these cells:

    !git clone https://github.com/hpmadival/know-your-catchment
    %cd know-your-catchment
    !pip -q install requests numpy pandas shapely
    !python tools/build_imd_pack.py --start 1981 --end 2025

It downloads every IMD year (rainfall 0.25°, maximum and minimum temperature 1°) from IMD's server (this is the
slow part: often 30–90 minutes; if it stops, run the same line again and only the missing years are fetched),
packs them into small tiles and makes  imd-pack.zip  in the Colab Files panel.

Then:
  1. Download imd-pack.zip from Colab (Files panel, ⋮ → Download) and unzip it on your computer.
  2. On GitHub, open the repository → Releases → "Draft a new release".
  3. Tag: imd-pack-v1   Title: IMD pack   (tick "Set as a pre-release" if you like)
  4. Drag ALL the unzipped files (manifest.json and every .npz) into the box, wait for them to finish, then Publish.
Next year, edit the same release, delete the old files and drag in the new ones (keep the tag imd-pack-v1).
"""
import argparse
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kyc import imd_tools as T  # noqa: E402
from kyc import imd_pack as K  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1981)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--data", default="imd-years", help="folder for IMD's yearly files")
    ap.add_argument("--out", default="imd-pack", help="folder for the pack")
    a = ap.parse_args()
    for var in ("rain", "tmax", "tmin"):
        years = [y for y in range(a.start, a.end + 1) if not T.is_saved(a.data, var, y)]
        print(f"{var}: {len(years)} years to download")
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(T.download_year, var, y, a.data): y for y in years}
            for j in as_completed(jobs):
                y = jobs[j]
                try:
                    print(f"  {var} {y}: {j.result()}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"  {var} {y}: FAILED - {e}", flush=True)
    shutil.rmtree(a.out, ignore_errors=True)
    man = K.build(a.data, a.out, a.start, a.end)
    shutil.make_archive("imd-pack", "zip", a.out)
    size = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out)) / 1e6
    print(f"\nDone: {len(os.listdir(a.out))} files, {size:.0f} MB, years {man['years']}.")
    print("Download imd-pack.zip from the Files panel and follow the steps at the top of this script.")


if __name__ == "__main__":
    main()
