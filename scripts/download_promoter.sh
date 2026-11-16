#!/usr/bin/env bash
# Download the DFM/DDSM data (promoter_design + satnet_sudoku) into <project>/data,
# then build the one-hot genome memmap. Safe to run from any directory.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="https://zenodo.org/records/7943307/files/data.tar.gz?download=1"
ARCHIVE="$ROOT/data.tar.gz"
PROMOTER="$ROOT/data/promoter_design"

if [[ ! -f "$ARCHIVE" ]]; then
  wget -c -O "$ARCHIVE.part" "$URL"
  mv "$ARCHIVE.part" "$ARCHIVE"
fi

tar -xzvf "$ARCHIVE" -C "$ROOT" --exclude='._*'

# Leave fantom.blacklist8.*.bed.gz compressed: they are bgzipped + tabix-indexed (.tbi).
for f in FANTOM_CAT.lv3_robust.tss.sortedby_fantomcage.hg38.v4.tsv \
         agg.plus.bw.bedgraph.bw \
         agg.minus.bw.bedgraph.bw \
         best.sei.model.pth.tar \
         Homo_sapiens.GRCh38.dna.primary_assembly.fa; do
  if [[ -f "$PROMOTER/$f.gz" ]]; then
    gunzip -f "$PROMOTER/$f.gz"
  fi
done

rm "$ARCHIVE"
