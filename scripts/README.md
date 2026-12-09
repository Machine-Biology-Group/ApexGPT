# `scripts/` — helper shell scripts

| Script | What it does |
|---|---|
| `download_progen2_large.sh` | Downloads the public ProGen2-large base checkpoint and extracts it into `code/apexgpt/checkpoints_base/`, which is where all four training configs expect to find it. Uses `curl`, falling back to `wget`. Skips the download if the archive is already present, so it is safe to re-run. Needed only to retrain from the base model; generation uses the released ApexGPT checkpoints from Zenodo instead. |
| `create_release_tarball.sh` | Packages the whole repository, excluding `.git`, into `../apexgpt_<YYYYMMDD>.tar.zst` next to the repository directory and writes a `.sha256` checksum beside it. Used to produce the archival snapshot; not needed to run or reproduce anything. |

Run both from anywhere — each resolves paths relative to its own location:

```sh
sh scripts/download_progen2_large.sh
```
