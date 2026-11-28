# Zeynep: recording script (about 7.5 minutes)

Same text as the speaker notes in group_docs/zeynep_slides.pptx. Every number comes from Markov jobs 63371 (CPU), 63357 and 63731 (GPU batch), 63740 (end to end); CSVs and slurm logs in results/raw/zeynep/.

## Slide 1: The inference pipeline

Hi, I'm Zeynep Baştaş. In this project I built the shared inference pipeline that the whole team used, and I ran the CPU versus GPU experiments. I'll go through the pipeline first, then how the model runs on the CPU and on the GPU, and then what happens when we time the whole pipeline from reading the files to writing the result.

The pipeline reads one field: thirteen brightfield focal planes, each about 2,600 by 1,900 pixels. It cuts the field into overlapping 256 by 256 tiles, 108 tiles per field. The U-Net predicts the two fluorescence channels for every tile, only the tile centers are stitched back together so there are no visible seams, and the result is written as an image.

Every stage is timed separately, and every run writes the same CSV columns, including the Slurm job id, the node and the git commit. So every number in our slides can be traced back to the exact job and code that produced it.

## Slide 2: Running on Markov in a container

To make the runs reproducible on Markov, we packaged everything in a Singularity container based on the official PyTorch image with CUDA. Fakeroot was not set up for our accounts, so I built the container without root using proot. Here you can see the container file, its labels, and our full test suite, 142 tests, passing inside it on a compute node. All of the timing runs you'll see used this container.

## Slide 3: CPU and GPU inference

For all timing runs we used six fields, five trials each, and we report the median. There is always one warm-up pass first that we don't count. The model is a small U-Net with about 119 thousand parameters. For timing we use random weights with a fixed seed, because the model does the same amount of work either way.

First, the CPU, with one process and a changing number of threads. With one thread the model processes about 20 tiles per second. With 24 threads it gets to about 89. So 24 cores give us only about 4.4 times the speed, around 18 percent parallel efficiency, and after eight threads the curve is almost flat.

Something we did not expect: on the CPU, batch size 1 was the fastest. Bigger batches were slower, for example 12 tiles per second at batch 128 with one thread. Our explanation is memory: with a big batch the intermediate feature maps no longer fit in the CPU cache.

For comparison, the GPU, an RTX 2080 Ti, reaches about 1,167 tiles per second.

## Slide 4: Inference timing by batch size

This chart puts the two together; note that the vertical axis is logarithmic. On the GPU the picture is the opposite of the CPU. At batch size 1 we get about 600 tiles per second, at batch 8 it roughly doubles to about 1,150, and from there the line is flat. So the GPU is already saturated at a small batch. The copies to and from the GPU take only about two hundredths of a second per field, because we move the tiles as 8-bit integers and convert them on the GPU.

One limitation: a field only has 108 tiles, so a batch of 512 is really a batch of 108. That's why the last two GPU points are the same.

## Slide 5: End to end: where the time goes

But the model is not the whole pipeline. For the final comparison we ran the best CPU setting and the best GPU setting on the same GPU node, so the file system is the same, with Somesh's trained model, and with reading and writing included.

Per field, the CPU took 7.9 seconds and the GPU took 6.3. The model itself got 18 times faster, but the whole pipeline only got 1.25 times faster. Reading the 13 input images takes about three and a half seconds and writing the prediction about two and a half, and neither changes when we switch to the GPU. File reading and writing are 77 percent of the CPU time and 97 percent of the GPU time.

This is Amdahl's law. The model was 21 percent of the CPU run, so even if the GPU made it take zero time, the best possible speedup is 1 over 1 minus 0.21, which is 1.27. We measured 1.25, so we are basically at that limit.

We also learned something about our method: with random weights, writing took about half a second, but with the trained model two and a half, because real predictions take longer to compress as PNG. Random weights are fine for timing the model, but they underestimate the cost of writing.

To wrap up: the GPU makes the model almost free, so the next speedup has to come from I/O, for example a compressed or chunked input format, or writing results in a background thread. Our limitations are one node, a small model, and 108 tiles per field. Thanks, and next is Rachel with tiling and I/O.
