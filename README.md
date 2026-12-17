# India District Crop Dataset

Soil, climate and the main crop for 652 Indian districts, by crop year and season, from 1997 to 2015. Built from free public sources for research on crop recommendation.

**The data are in [`dataset_v2/`](dataset_v2/).**

| File | Content |
|---|---|
| [`india_district_crop_dataset_v2.csv`](dataset_v2/india_district_crop_dataset_v2.csv) | The dataset: 34,903 rows, 40 columns |
| [`district_parent_units.csv`](dataset_v2/district_parent_units.csv) | Group of each district, 532 groups. Use it for cross-validation |
| [`district_splits.csv`](dataset_v2/district_splits.csv) | Districts created after mid-1997 and where they came from |
| [`DATA_DICTIONARY.csv`](dataset_v2/DATA_DICTIONARY.csv) | Every column with type, unit, source and range |
| [`DATA_CARD.md`](dataset_v2/DATA_CARD.md) | Sources, label definition, limitations |

## In short

- **One row** is one district, crop year and season.
- **Label:** `dominant_crop`, the crop with the largest sown area. It records what was planted, not what is best to plant.
- **Inputs:** 10 soil features, 12 climate and elevation features, and the season.
- **Crops:** 63 in total; 32 have at least 100 rows (34,270 rows).
- **Missing values:** none in the input columns.

See [`dataset_v2/README.md`](dataset_v2/README.md) for how to load it and which columns must not be used as inputs.

## Paper

The LaTeX source and figures of the paper are in [`overleaf-upload/`](overleaf-upload/).

## Sources

| Part | Source |
|---|---|
| Crops | Directorate of Economics and Statistics, Government of India (data.gov.in) |
| Soil | ISRIC SoilGrids 2.0 (CC BY 4.0) |
| Climate | NASA POWER |
| Boundaries | [`india_shp_2020`](https://github.com/abhatia08/india_shp_2020) |

Licence of the dataset: CC BY 4.0. It does not cover the paper in `overleaf-upload/`. Please also credit the sources above.
