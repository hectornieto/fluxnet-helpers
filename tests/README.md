# Tests

```bash
pytest                                                    # data-free tests only (the rest skip)
pytest --fluxnet-csv=/path/FLX_XX-Xxx_FLUXNET_FULLSET_HH_....csv
FLUXNET_TEST_CSV=/path/file.csv pytest                    # same, with an environment variable
```

Write the path with `=`: with a space, pytest takes the existing file for a test path and fails with
"unrecognized arguments". Half-hourly and hourly FULLSET files both work.

| File | Needs | What it checks |
|---|---|---|
| `test_fluxnet_helpers.py` | nothing | `meteo_utils` (c_p, mol to m s-1, slope of the saturation curve); `swc_daily_table`, `et_daily_table` |
| `test_read_hourly_table.py` | nothing / csv | `read_hourly_table`: -9999 as NaN, TA_F in K and PA_F in mb, TIMESTAMP at the centre of a regular period, EA_F, ALL_EB, NETRAD from the file or its components; missing NETRAD, radiation components or G; empty file |

Isolated implausible TA_F or PA_F records in the file (a data issue, not a reader issue) are reported as a
warning, not as a failure.
