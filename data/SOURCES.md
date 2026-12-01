# Data sources

First downloaded (UTC): 2026-12-01T16:19:16+00:00

## PSX daily prices
- https://github.com/shessols/psx-market-data-platform at commit `47af5f91761f02c05bb205c72a9401336722a730`
- 923,077 rows, 683 symbols, 2016-11-15 to 2026-11-30
- Prices are described by the author as raw and unadjusted. Currently listed companies only (survivorship bias).
- The author excluded ETFs, debt, and rows the psxdata library flagged as anomalies.
- Originally from the PSX Data Portal. PSX market data belongs to PSX, so prices are not redistributed here.

## Yahoo Finance
- Macro: PKR=X, BZ=F
- Cross-check and split events only: 20 stocks with the .KA suffix

## To reproduce
Run `notebooks/01_get_data.ipynb`. Fingerprints of every file are in `data/manifest.json`.
PSX files are pinned and will match. Yahoo may revise its history, so those files may differ.
