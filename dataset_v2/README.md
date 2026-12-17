# India District Crop Dataset, version 2

One row per district, crop year and season: soil, climate and the crop with the largest sown area.

| File | Content |
|---|---|
| `india_district_crop_dataset_v2.csv` | The dataset: 34,903 rows, 652 districts, 1997 to 2015, 40 columns |
| `district_parent_units.csv` | Group of each district (532 groups). Districts that were one district earlier share a group |
| `district_splits.csv` | Every district created after mid-1997, with the district it came from |
| `DATA_DICTIONARY.csv` | Every column with type, unit, source and range |
| `DATA_CARD.md` | Sources, how the label is defined, limitations |

## What changed from version 1

1. `parent_unit` is new. Districts that split from each other carry the same value, so the same land cannot be in both training and test.
2. Soil values are corrected for the years before a district was split. `soil_boundary_corrected` marks the changed rows.
3. The 0-5 cm soil columns were removed; the 0-30 cm columns remain.

## Load it

```python
import pandas as pd
d = pd.read_csv("india_district_crop_dataset_v2.csv", low_memory=False)
keep = d.dominant_crop.value_counts().loc[lambda s: s >= 100].index
d = d[d.dominant_crop.isin(keep)]   # 34,270 rows, 32 crops
groups = d.parent_unit              # use as the group in cross-validation
```

`dominant_share`, `dominant_yield`, `top3_crops`, `crops_share_ge_10pct`, `n_crops` and `total_area_ha` describe the outcome. Do not use them as inputs.

## Sources

Crop statistics: Directorate of Economics and Statistics, Government of India (data.gov.in). Soil: ISRIC SoilGrids 2.0 (CC BY 4.0). Climate: NASA POWER. Boundaries: `india_shp_2020`.
