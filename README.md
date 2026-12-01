# fluxnet_helpers

## Synopsis

*Python* helpers for processing [FLUXNET](https://fluxnet.org/) eddy-covariance files:

- **Reading** FLUXNET2015 half-hourly/hourly and daily tables (`fluxnet_io`): unit conversion (TA in K, PA in mb),
  vapour pressure, timestamp at the centre of the averaging period, energy-balance completeness flags.
- **Energy-balance closure** (`energy_balance_correction`): residual and Bowen-ratio corrections, optional
- **Footprints, drought indices and model evaluation**: `ec_footprint`, `radiometer_footprint`, `drought_indices`
  and `model_evaluation` (energy-balance-aware validation).
- `meteo_utils`: weather functions (vapour pressure, psychrometric constant, latent heat, ...), the same as in
  [pyTSEB](https://github.com/hectornieto/pyTSEB).

## Installation

Download the project, enter the download directory and type

```
pip install ./
```

With `conda`, you can create a complete environment with

```
conda env create -f environment.yml
```

## Quick start

```python
from fluxnet_helpers import fluxnet_io

# Half-hourly FLUXNET2015 FULLSET file; gap-free series of complete days are required
df = fluxnet_io.read_hourly_table("FLX_XX-Xxx_FLUXNET2015_FULLSET_HH_2008-2010_1-3.csv",
                                  use_radiation_components=False)   # keep the NETRAD of the file

```

Data conventions: `TIMESTAMP` is the centre of the averaging period, `TA_F` in K, `PA_F` in mb, `VPD_F` in mb, and
`timestep` is the number of hours per record. See the docstring of each function for the columns it needs.

## Tests

```
pip install pytest
FLUXNET_TEST_CSV=/path/FLX_..._FULLSET_HH_..._1-3.csv pytest tests/test_current_api.py
```

Tests that do not need data run without `FLUXNET_TEST_CSV`.

## Contributors
- **Hector Nieto** <hector.nieto@csic.es> main developer

## License
fluxnet_helpers: Helper package for processing FLUXNET files

Copyright 2025 Hector Nieto and contributors.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
