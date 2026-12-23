<!-- PORTFOLIO_VISUAL_START -->
<p align="center">
  <img src="assets/portfolio-header.gif" width="960" alt="XSpecFit · Run PyXspec fits, report confidence intervals, and review results.">
</p>
<!-- PORTFOLIO_VISUAL_END -->

# XSpecFit

[Synthetic XSpecFit cover](assets/xspecfit-banner.png)

### Automated X-ray spectral fitting with PyXspec

[![Quality checks](https://github.com/varunastronomy/xspecfit-spectral-fitting/actions/workflows/quality-checks.yml/badge.svg)](https://github.com/varunastronomy/xspecfit-spectral-fitting/actions/workflows/quality-checks.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-177E78?logo=python&logoColor=white)](https://www.python.org/)
[![XSPEC](https://img.shields.io/badge/Backend-PyXspec-177E78)](https://heasarc.gsfc.nasa.gov/xanadu/xspec/python/html/)

XSpecFit is a standalone interactive workflow for applying saved XSPEC models across observation sets, controlling parameters, calculating confidence intervals, saving fit products, and consolidating observation-level reports into a final CSV. It supports both general fitting and targeted refitting of missing or flagged results.

> **Independent-software notice:** XSpecFit is custom research software by M. Varun. It is not affiliated with or endorsed by NASA, HEASARC, XSPEC, HEASoft, or any mission team. XSPEC and PyXspec remain external authoritative software.
>
> **Scientific boundary:** automation does not establish that a model is physically appropriate. Every result requires inspection of the response, background, energy range, residuals, parameter limits, degeneracies, fit statistic, and scientific assumptions.

## Copyright, permission, and mandatory citation

> **COPYRIGHT © 2026 M. VARUN, CHRIST (DEEMED TO BE UNIVERSITY), BENGALURU (BANGALORE), INDIA. ALL RIGHTS RESERVED.**
>
> **NO PERMISSION IS GRANTED TO USE, COPY, MODIFY, REDISTRIBUTE, REPUBLISH, OR INCORPORATE THIS SOFTWARE INTO ANOTHER PROJECT WITHOUT PRIOR WRITTEN PERMISSION FROM THE AUTHOR. WHEN PERMISSION IS GRANTED, CLEAR ATTRIBUTION AND CITATION OF M. VARUN AND THIS REPOSITORY ARE MANDATORY.**

## Workflow

```mermaid
flowchart LR
    A[ObsID list] --> B[Locate source spectrum]
    C[Saved XCM model] --> D[Load model and response]
    B --> D
    D --> E[Apply energy range and systematics]
    E --> F[Fit and inspect]
    F --> G[Confidence intervals]
    G --> H[XCM, plot, parameter report]
    H --> I[Consolidated CSV]
    I --> J[Flagged-value refit mode]
```

<p align="center"><img src="assets/xspecfit-workflow.gif" alt="Synthetic XSpecFit workflow animation" width="900"></p>

The cover and animation are synthetic documentation visuals—not fitted observations or scientific validation.

## Capabilities

- Reads observation directories from a list and supports all, individual, multiple, and ranged ObsID selections.
- Finds common product folders and spectral subfolders.
- Loads saved `.xcm` models from standard, observation, local, or nested locations.
- Supports parameter inspection, setting, freezing, thawing, and interactive refitting.
- Applies configurable fitted energy range and systematic error.
- Calculates selected parameter confidence intervals using a configurable XSPEC error delta.
- Saves model files, fit plots, parameter/error reports, fit statistic, degrees of freedom, and reduced chi-square.
- Builds a parameter-by-ObsID CSV while preserving asymmetric uncertainties.
- Identifies missing, invalid, pegged, or warning-valued cells for targeted review.
- Supports refit mode without replacing scientifically acceptable existing results indiscriminately.

## Run

XSpecFit requires a working HEASoft/XSPEC installation with PyXspec importable in the active Python environment.

```bash
python xspecfit.py obs_list.txt
```

Without an argument, it prompts for the observation list. It then asks whether to write terminal logs; the safe default is no, and only explicit `y` or `yes` enables them.

## Expected data

Each list entry should identify an observation directory containing a consistent products/spectra layout, a source PHA spectrum, responses referenced by the spectrum or model, and a suitable saved XCM model. XSpecFit discovers candidate spectra and models, but discovery is not proof that the products are scientifically compatible.

## Outputs

Depending on the selected mode and commands, outputs include saved XCM files, PNG fit figures, per-observation error reports, success/failure lists, flagged-cell reports, and `Final_spectral_fit_report.csv`.

## Statistical notes

- The default error delta is 2.706, commonly associated with a one-interesting-parameter 90% interval under standard likelihood assumptions. Its meaning depends on the active XSPEC statistic and regularity conditions.
- Reduced chi-square is reported only as `fit statistic / degrees of freedom`; it is not by itself a model-selection criterion.
- Parameter errors near hard limits, unconstrained components, local minima, and covariance between components require manual evaluation.
- Systematic uncertainty is user-selected and must not be tuned merely to obtain an acceptable statistic.

## Validation boundary

The public copy passed static Python parsing and repository checks. PyXspec cannot be installed as an ordinary PyPI dependency, so GitHub Actions checks syntax without executing fits. No observation was refitted for publication. The generated visuals are synthetic.

## Citation and author

See [`CITATION.cff`](CITATION.cff). Citation does not replace written permission.

**M. Varun**<br>X-ray astronomy researcher and scientific Python developer<br>CHRIST (Deemed to be University), Bengaluru, India<br>[GitHub: varunastronomy](https://github.com/varunastronomy)
