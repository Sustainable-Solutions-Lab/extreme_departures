# extreme-departures: notes for Cursor's models

See `README.md` for the project and its status.

## Data layout

- The raw daily ERA5 data is saved at     `/Volumes/DataCenter/Reanalysis_data/ERA5/Daily/`
- The raw daily Berkeley data is saved at `/Volumes/DataCenter/Reanalysis_data/BerkeleyEarth/`

- Both input and output data are saved at `/Users/duanlei/Desktop/File/Research/Github_local/DataCenter/extreme_departures/` 
- `input/`: reorganization of the raw input data (e.g., ERA5, BerkeleyEarth).
- `output/`: generated results from this repo.
- `external/`: third-party code and data. 

## Convention

- When creating a new script/function or making changes, without specifically asking, do not run the script by default. 
- When making world maps, we follow the UN convention and use the Equal Earth projection as our default