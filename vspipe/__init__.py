"""vspipe: tiled, parallel virtual staining inference benchmark.

CSDS 438 (High Performance Data and Computing), Case Western Reserve University, Fall 2026.

The package is split by pipeline stage so each stage can be timed on its own:

    data.py      find the fields in the dataset, parse filenames, read and write images
    tiling.py    cut an image into overlapping tiles and stitch tiles back together
    model.py     the small U-Net, random weights for timing, checkpoint load and save
    process.py   run tiles through the model on cpu, cuda or mps with batching and timing
    parallel.py  process pool for the multi-worker CPU runs
    run.py       command line entry point: times every stage and writes one CSV row per trial
    metrics.py   mean squared error and structural similarity against the real fluorescence
    analyze.py   combine the CSV files, take medians, draw the standard figures
"""

__version__ = "0.1.0"
