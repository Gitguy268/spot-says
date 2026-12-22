# Contributing

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately, see [SECURITY.md](SECURITY.md).

The most useful contribution is a recording where you know what the dog wanted, because public data has few of those. Open an issue first, and only share files you made yourself.

1. Branch from `main`.
2. For the page: `npm ci`, `npm run vendor`, `npx playwright install chromium`, then `npm test`.
3. For the models: `pip install -r requirements.txt`, then `python test/test_models.py`. Run `export.py` again after a model change. It stops when ONNX and PyTorch disagree.
4. Choose settings on the held-back training data (`eval.py --split dev`), never on the official test sets.
5. Only add training data whose licence allows sharing a trained model for non-commercial use. List it in `NOTICE`.
