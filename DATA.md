# Data

The recordings are not in this repository.

They are the public dataset:

> Vasilii Borisov, Timur Petrenko, Artem Kuznetsov, and Anatoly Gorbunov.
> *Neurophysiology Data (EEG, ECG, ET) of Cognitive Training in Immersive Environment.*
> IEEE DataPort, 2024. https://doi.org/10.21227/2y1m-kr17

IEEE DataPort distributes that dataset under **Creative Commons Attribution 3.0 United States (CC BY 3.0 US)**:

https://creativecommons.org/licenses/by/3.0/us/

The dataset authors keep ownership. CC BY allows copying and analysis, including a derived table, only with attribution, a link to the license, and a note of what changed. This repository does not relicense those files. The MIT license at the root applies to the analysis code only.

## What changed in the derived table this code expects

The training scripts read one `combined_processed.csv` per recording folder. That table is built from the published `.xdf` by:

- keeping the 26 eye-tracking channels and the 20 NeuronSpectrum channels (19 EEG + 1 ECG);
- putting every recording into one column order: eye tracking, then EEG, then ECG, including the recordings whose XDF streams are stored in the opposite order;
- attaching `event_id` from the event file by row index.

Row index is not a shared hardware clock. The eye-tracking and EEG streams in the XDF files use different timestamp ranges, and this code does not invent an alignment between them.

## Do not commit the tables

`combined_processed.csv`, `.xdf`, and `.edf` stay outside git. Point the code at a local copy:

```bash
export EEG_ECG_DATA="/path/to/dataset_Filtered"
```

Each subject directory must contain `combined_processed.csv`.
