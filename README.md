# Image Captioning on Flickr8k: From a CNN-LSTM Baseline to a Transformer with Visual Attention

This project compares three image captioning models on the Flickr8k dataset. All models are trained and
evaluated in the same way, so the results can be compared directly.

1. **VGG16 + LSTM**: a PyTorch re-implementation of the model from my M.Tech dissertation (BITS Pilani, 2024),
   which was originally written in TensorFlow/Keras.
2. **CLIP + LSTM**: the same decoder and settings, but the image feature is the class token of a frozen CLIP
   ViT-B/32 encoder.
3. **CLIP + Transformer**: a Transformer decoder that uses cross-attention over all CLIP patch tokens, so it
   can look at different image regions for different words.

Models 1 and 2 differ only in the image encoder. Models 2 and 3 use the same encoder and differ in the
decoder. All models use the same data split, vocabulary, greedy decoding and metrics. The best epoch is chosen
on the validation set, and the test set is used only once.

## Results

Flickr8k test set (1,000 images), greedy decoding, single run.

| Model | BLEU-1 | BLEU-4 | CIDEr | Parameters |
|---|---|---|---|---|
| VGG16 + LSTM | 0.531 | 0.152 | 0.404 | 3.0M |
| CLIP (class token) + LSTM | 0.630 | 0.215 | 0.560 | 2.1M |
| CLIP (patches) + Transformer | 0.643 | 0.239 | 0.656 | 15.7M |

Main findings:

- Most of the improvement comes from the image encoder. Replacing VGG16 with CLIP increased CIDEr by 0.156
  (about 62% of the total gain), even though the CLIP + LSTM model is smaller than the baseline.
- The Transformer decoder added a further 0.096 CIDEr, but it also has many more parameters and started to
  overfit after epoch 9.
- The Transformer gives more detailed captions, but it sometimes describes objects that are not in the image.
- The baseline reached a BLEU-1 of 0.531, close to the 0.52 reported in the original dissertation.

![Example captions](results/examples.png)

![Cross-attention example](results/attention_2300229745_af7a20c959.png)

More details, training curves and limitations are given in the notebook.

## Running the notebook

Open `image_captioning_flickr8k.ipynb` in Kaggle or Google Colab with a GPU and run all cells. The dataset is
downloaded automatically (Kaggle dataset `adityajn105/flickr8k`). All outputs are saved in the `results/`
folder.

## Future work

The same approach can be used in other domains by changing the image encoder and the dataset. Examples are
report generation from chest X-rays in medical imaging, or short descriptions of warehouse, shelf and shipment
images in supply chain settings. More ideas are listed at the end of the notebook.

## Acknowledgement

This project extends my M.Tech dissertation. I ran all experiments, checked the outputs at each stage,
and reviewed the results, figures and attention maps used in the analysis. Generative AI tools were used
to help write and debug the code, to give feedback on the experimental design (including the
encoder/decoder ablation), and to draft and edit parts of the written text. Generative AI tools were not
used to generate or modify any data or results; all numbers come from the runs in this notebook. I have
reviewed and understood all code, text and results, and I take full responsibility for the content of
this work.
