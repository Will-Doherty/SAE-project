# SAE

Used 4 A100s to train a sparse autoencoder on the activations of GPT-2 small layer 8, largely following the methodology in [Scaling and Evaluating Sparse Autoencoders](https://arxiv.org/abs/2406.04093).

I used FineWeb-Edu-10B as the dataset but stopped training after about 5B tokens. Training took approximately three hours. The resulting SAE weights are in `model_weights/` and are tracked with Git LFS. Training writes checkpoints to `checkpoints/` by default.

I initially wrote everything by hand but then had some AI assistance to get things working on a multi-gpu setup, plus a small amount of help with data streaming.
