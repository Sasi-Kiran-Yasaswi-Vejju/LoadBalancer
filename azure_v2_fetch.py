"""
G064 - Azure V2 trace: download only what we need, one file at a time.

What it does
  1. Downloads vmtable once (VM id -> VM category).
  2. For each chosen CPU-readings file: download -> aggregate -> save a tiny summary -> DELETE the big file.
  3. Combines all summaries into one small CSV: load per 5 minutes, per VM category.

Disk needed at any moment: vmtable + ONE readings file (not 235 GB).
Re-running skips files that are already summarised (safe to stop and resume).

Usage (from a terminal):
  python azure_v2_fetch.py 1 20      # files 1..20 of 195
  python azure_v2_fetch.py 1 195 7   # every 7th file across the whole month (a thinner sample)
"""

import os
import sys
import requests
import pandas as pd

BASE_URL = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2/"
VMTABLE_FILE = "trace_data_vmtable_vmtable.csv.gz"
READINGS_FILE = "trace_data_vm_cpu_readings_vm_cpu_readings-file-{i}-of-195.csv.gz"

DATA_DIR = "azure_v2"
PARTS_DIR = os.path.join(DATA_DIR, "parts")
OUTPUT_CSV = os.path.join(DATA_DIR, "azure_v2_load_5min.csv")

# Column names (the .csv.gz files have no header row; order taken from the dataset's schema.csv)
VMTABLE_COLS = ["vmid", "subscriptionid", "deploymentid", "vmcreated", "vmdeleted",
                "maxcpu", "avgcpu", "p95maxcpu", "vmcategory",
                "vmcorecountbucket", "vmmemorybucket"]
READINGS_COLS = ["timestamp", "vmid", "min_cpu", "max_cpu", "avg_cpu"]

CHUNK_ROWS = 2_000_000   # rows read at a time, keeps RAM use low


# ---------- BLOCK 1: download one file with a progress print ----------
def download(file_name, dest_folder):
    os.makedirs(dest_folder, exist_ok=True)
    path = os.path.join(dest_folder, file_name)
    if os.path.exists(path):
        return path
    url = BASE_URL + file_name
    print(f"  downloading {file_name} ...", flush=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        done = 0
        with open(path + ".tmp", "wb") as f:
            for block in r.iter_content(chunk_size=8 * 1024 * 1024):
                f.write(block)
                done += len(block)
                print(f"\r    {done / 1e6:,.0f} MB", end="", flush=True)
    print()
    os.replace(path + ".tmp", path)   # only a fully downloaded file gets the real name
    return path


# ---------- BLOCK 2: VM id -> category lookup (a plain dict) ----------
def load_vm_categories():
    path = download(VMTABLE_FILE, DATA_DIR)
    table = pd.read_csv(path, header=None, names=VMTABLE_COLS,
                        usecols=["vmid", "vmcategory"])
    print(f"  vmtable: {len(table):,} VMs, categories = {sorted(table.vmcategory.unique())}")
    return dict(zip(table.vmid, table.vmcategory))


# ---------- BLOCK 3: shrink one readings file to load-per-timestamp-per-category ----------
def summarise_readings(path, vm_category):
    partial = []
    for chunk in pd.read_csv(path, header=None, names=READINGS_COLS,
                             usecols=["timestamp", "vmid", "avg_cpu"],
                             chunksize=CHUNK_ROWS):
        chunk["category"] = chunk["vmid"].map(vm_category).fillna("Unknown")
        g = chunk.groupby(["timestamp", "category"]).agg(
            total_cpu=("avg_cpu", "sum"),
            n_vms=("avg_cpu", "size"),
        )
        partial.append(g)
    summary = pd.concat(partial).groupby(level=[0, 1]).sum().reset_index()
    return summary


# ---------- BLOCK 4: combine every summary into the final small CSV ----------
def combine_parts():
    parts = [pd.read_csv(os.path.join(PARTS_DIR, f))
             for f in sorted(os.listdir(PARTS_DIR)) if f.endswith(".csv")]
    if not parts:
        print("No summaries yet.")
        return
    allp = pd.concat(parts)
    # a timestamp can appear in two neighbouring files, so add those up again
    final = allp.groupby(["timestamp", "category"], as_index=False).sum()
    final = final.sort_values(["timestamp", "category"])
    final.to_csv(OUTPUT_CSV, index=False)
    days = (final.timestamp.max() - final.timestamp.min()) / 86400
    print(f"\nSaved {OUTPUT_CSV}: {len(final):,} rows, "
          f"{final.timestamp.nunique():,} timestamps, about {days:.1f} days")


# ---------- BLOCK 5: the main loop ----------
def main(first, last, every):
    os.makedirs(PARTS_DIR, exist_ok=True)
    vm_category = load_vm_categories()
    for i in range(first, last + 1, every):
        part_path = os.path.join(PARTS_DIR, f"part_{i:03d}.csv")
        if os.path.exists(part_path):
            print(f"[{i}/195] already done, skipping")
            continue
        print(f"[{i}/195]")
        name = READINGS_FILE.format(i=i)
        raw = download(name, DATA_DIR)
        summary = summarise_readings(raw, vm_category)
        summary.to_csv(part_path, index=False)
        t0, t1 = summary.timestamp.min(), summary.timestamp.max()
        print(f"  covers t = {t0:,} .. {t1:,} s  ({(t1 - t0) / 3600:.1f} h), "
              f"summary rows = {len(summary):,}")
        os.remove(raw)   # free the disk before the next file
    combine_parts()


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    first = a[0] if len(a) > 0 else 1
    last = a[1] if len(a) > 1 else 20
    every = a[2] if len(a) > 2 else 1
    main(first, last, every)
