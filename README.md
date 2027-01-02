# Tiny Shakespeare

A decoder-only Transformer trained on [Shakespeare’s complete works](https://www.gutenberg.org/ebooks/100). In the saved sample, a line of verse gives way to a repeated phrase.

## Training results

The lowest recorded validation loss was **3.3556 at batch 1,500**. Over the next 600 batches, training loss fell by 0.2439 while validation loss rose by 0.2361.

| Batch | Training loss | Validation loss |
| ---: | ---: | ---: |
| 0 | 7.0902 | 6.8380 |
| 500 | 3.8205 | 4.0142 |
| 1,000 | 3.0709 | 3.5714 |
| **1,500** | **2.6766** | **3.3556** |
| 2,100 | 2.4327 | 3.5917 |

The [training notebook](notebooks/model.ipynb) splits the token stream in reading order, reserving the final 10% for validation. Each row pairs the current training batch’s cross-entropy with the mean of the first five validation batches. Consecutive examples overlap by 255 tokens, so the validation curve covers a short passage.

![Training and validation cross-entropy over the recorded run](images/training-curve)

## A continuation from the notebook

**Prompt**

When moonlight strikes the ivy'd stone, what secrets wake beneath the throne?

**Generated text**

```text
O, let me seek the curtains of the axe-day;
and then I see the sun of purposed skulls by
the sun of a double baser and a double black of purd'ring
the sun of a dragon, a dragon, a dragon, a drawer
```

The decoder chooses the highest-probability token at every step. In the last line it returns to the same two-word phrase three times.

## Model and data

The [decoder](model/run.py) has 12 blocks, eight attention heads per block, 384-dimensional embeddings and a context of 256 tokens. The training run used AdamW with a learning rate of 0.0003 and batches of 64.

1. Install the [dependencies](requirements.txt) with `python -m pip install -r requirements.txt`.
2. Use the [tokenizer notebook](notebooks/tokenizer.ipynb) to fit a 1,024-token vocabulary with Andrej Karpathy’s [minbpe](https://github.com/karpathy/minbpe).
3. In the [model notebook](notebooks/model.ipynb), set the Drive paths to `tokenizer_saved.model`, `encoded_data.pkl` and `model_parameters.pth`. The data cell expects a pickled list of token IDs. Produce it by encoding the text with the same tokenizer. The notebook sets `device` in the training cell before constructing the attention heads.

[Model weights on Hugging Face](https://huggingface.co/GRomeroNaranjo/mini-shakespeare) require the matching tokenizer. The module reads `TOKENIZER_PATH` at import and defaults to `tokenizer.model`. Its attention heads also expect a module-level `device`. The notebook supplies that variable.
