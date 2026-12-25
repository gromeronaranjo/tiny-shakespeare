# tiny-shakespeare

![front image](images/front-image.png)

A decoder-only Transformer in PyTorch that writes Shakespeare-like text: 12 layers, 8 heads, 384-dimensional embeddings, a 256-token context and about 22M parameters.

## Results

Final training loss 2.43, validation loss 3.59. The gap shows the model overfits. It picks up the layout and voice of the plays but not their meaning.

```
O gentle night, why dost thou weep so soft upon the silent earth?
ANTIPHOLUS OF SYRACUSE. Is not that were, but not till?
DROMIO OF SYRACUSE. No, sir, then I gave it you since you had
  bid me in my gaoler I tell.
```

![training curve](images/training-curve)

## Layout

| Path | What it holds |
| --- | --- |
| `model/run.py` | Model definition and text generation |
| `notebooks/` | Tokenizer and model training |
| `minbpe/` | Andrej Karpathy's [minbpe](https://github.com/karpathy/minbpe), not written by me |

## Running it

Install with `pip install -r requirements.txt`. `model/run.py` loads a trained tokenizer from `tokenizer.model`, or from the path in `TOKENIZER_PATH`. Weights are on [Hugging Face](https://huggingface.co/GRomeroNaranjo/mini-shakespeare).

## Credits

Text from [The Complete Works of William Shakespeare](https://www.gutenberg.org/ebooks/100).
