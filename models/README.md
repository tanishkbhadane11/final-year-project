Put the trained model here so you have:

    models/contractlens-detector/
        config.json
        model.safetensors
        tokenizer.json, tokenizer_config.json (and spm.model)
        categories.json
        contractlens_meta.json

Get it by running notebooks/train_detector_kaggle.ipynb on Kaggle and unzipping
contractlens-detector.zip here. The model is not stored in Git (it is ~370 MB).
