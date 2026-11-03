# v2 design: what the literature says (read 2026-11-02)

Status: notes only. I could not open the full text of the Christiansen et al. paper (PubMed Central blocked automated access), so its details come from Google's blog post, its repository README and the dataset filenames. Anything taken from those secondary sources is marked as such.

## Google's In Silico Labeling (ISL) model: the "reference_isl" predictions in our dataset
* Christiansen et al., Cell 173(3):792-803, 2018, doi:10.1016/j.cell.2018.03.040.
* Architecture (from Google's research blog): a new network built from three Inception-inspired block types: in-scale, down-scale (doubles spatial scale) and up-scale (halves it). The macro-architecture follows design principles in the paper; the blocks' micro-architecture came from automated search (Google Hypertune).
* Training data (blog): three labs (Google, Finkbeiner/Gladstone, Rubin/Harvard), three transmitted-light modalities (bright-field, phase contrast, DIC) and three culture types. Our dataset is the Rubin bright-field motor-neuron condition.
* Output (repository README): a predicted distribution per pixel, shown as mode, median, mean and standard deviation. Our dataset's reference files are named `statistic-MEDIAN, kind-PREDICTED`, so they are the median of that distribution.
* Compute (README): the released code "is not suitable for de novo training". It needs about 64 GB of RAM (it failed with 16 GB), and 50,000 fine-tuning steps take about a week on 32 cores.
* Caution: our "train" fields very probably belong to ISL's training data. ISL scores clearly better on our validation fields (MSE green 0.0033, blue 0.0011) than on the test fields (0.0050, 0.0023), so only the test fields compare fairly (`evidence/isl_reference_on_validation.txt`).

## Closest published U-Net recipe: Ounkomol et al., Nature Methods 15:917-920, 2018 (bioRxiv 289504v3)
* U-Net with BatchNorm and ReLU after every convolution except the last; 2-px stride-2 transposed-convolution upsampling (the same family as our shared model).
* MSE loss, Adam with lr 0.001 and betas (0.5, 0.999). 2D models: batch 32 of 256x256 patches, 50,000 iterations (about 1.6 million patches), about 30 image pairs per structure.
* For us: v1 saw about 8,000 crops (B: 27 epochs x 304). Undertraining is the largest gap.

## Loss: Zhao, Gallo, Frosio, Kautz, IEEE Trans. Comput. Imaging 3(1), 2017 (arXiv 1511.08861)
* Networks trained with L1 beat L2-trained networks even on L2 error (denoising/demosaicking: L2 error 0.43 vs 0.56, x1000). The authors' hypothesis is that L2 gets stuck in local minima more easily.
* A mixed MS-SSIM + L1 loss was best on all their metrics. Plain SSIM or MS-SSIM did not clearly beat L1.
* This is one task on their own data, so it is evidence, not a guarantee. It justifies one L1 candidate, judged by validation MSE.

## Artifacts and optimization (standard references, not re-read today)
* Checkerboard texture: Odena, Dumoulin, Olah, "Deconvolution and Checkerboard Artifacts", Distill 2016. The cause is uneven overlap in transposed convolutions; the remedy is resize-convolution. The shared `UNet` fixes ConvTranspose2d, so this stays as a documented limitation.
* Cosine learning-rate annealing: Loshchilov and Hutter, "SGDR", ICLR 2017 (arXiv 1608.03983).
* Weight averaging (EMA/Polyak): Polyak and Juditsky, SIAM J. Control Optim. 1992. It smooths the epoch-to-epoch validation noise seen in v1.
* Tiling: a deeper model has a larger receptive field than the 16 px halo can cover. The direct-vs-tiled check must be repeated for every v2 model, and the 256/16 geometry stays the team contract.

## Sources
* [Google Research blog: Seeing More with In Silico Labeling](https://research.google/blog/seeing-more-with-in-silico-labeling-of-microscopy-images/)
* [google/in-silico-labeling README](https://github.com/google/in-silico-labeling)
* [Ounkomol et al., bioRxiv 289504v3](https://www.biorxiv.org/content/10.1101/289504v3.full)
* [Zhao et al., arXiv 1511.08861](https://ar5iv.labs.arxiv.org/html/1511.08861)
