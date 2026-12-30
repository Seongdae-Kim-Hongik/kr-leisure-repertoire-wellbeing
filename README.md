# Leisure-time smart-device use, activity repertoires and well-being in South Korea, 2016-2025

Analysis code only. No microdata or result tables are included.

Data: Korea National Leisure Activity Survey microdata, available to registered users from the
Microdata Integrated Service of Statistics Korea (https://mdis.kostat.go.kr). Merge the annual files
into one Parquet file, keeping the original Korean variable names and adding a survey-year column.

```
pip install -r requirements.txt
MDIS_LEISURE_PARQUET=/path/to/file.parquet python 01_analysis.py
python 02_figures.py
```
