# OCR Fine-Tuning Guide

This workspace contains a PaddleOCR recognition fine-tuning pipeline for the English PP-OCRv5 mobile model. It includes the training notebook, reusable YAML configs, and saved model artifacts from multiple tuning runs.

## What this project does

- Fine-tunes `en_PP-OCRv5_mobile_rec` for text recognition.
- Trains on custom OCR data with train/validation splits.
- Compares multiple hyperparameter runs.
- Exports the best checkpoint into an inference-ready model.

## Repository Layout

- `model-fine-tuning.ipynb` - end-to-end notebook with training, evaluation, tuning, and export steps.
- `config/training_config.yaml` - default fine-tuning config.
- `config/hyperparameter_tuning_run*_config.yaml` - variants used for tuning experiments.
- `output/models/` - saved training outputs, logs, and checkpoints for each run.
- `output/finetuned_run9_infer/` - exported inference model from the tuned run 9 checkpoint.
- `PaddleOCR/` - local PaddleOCR source tree used to run training and export scripts.
- `pretrained/` - pretrained recognition weights used to initialize training.

## Requirements

- Python environment compatible with PaddleOCR.
- PaddlePaddle installed with GPU support if you plan to train on GPU.
- A dataset in PaddleOCR recognition format.
- The PaddleOCR repo available locally in `PaddleOCR/`.

## Dataset Format

The notebook expects a directory structure similar to this:

```text
train_data/
	train_list.txt
	val_list.txt
	images/
```

Each annotation line should follow the PaddleOCR recognition format:

```text
path/to/image.jpg<TAB>label
```

If your dataset uses different folders, update the paths in the YAML config or the notebook command overrides.

## Default Fine-Tuning Flow

The baseline training command uses the default config and the English PP-OCRv5 pretrained weights:

```bash
python PaddleOCR/tools/train.py -c config/training_config.yaml \
	-o Global.pretrained_model=./pretrained/en_PP-OCRv5_mobile_rec_pretrained.pdparams \
		 Train.dataset.data_dir=./train_data \
		 Train.dataset.label_file_list=./train_data/train_list.txt \
		 Eval.dataset.data_dir=./train_data \
		 Eval.dataset.label_file_list=./train_data/val_list.txt \
		 Global.character_dict_path=./PaddleOCR/ppocr/utils/dict/ppocrv5_en_dict.txt \
		 Global.save_res_path=./output/logs/training_log.txt \
		 Global.save_model_dir=./output/models/training_model
```

The key settings in `config/training_config.yaml` are:

- Model: `en_PP-OCRv5_mobile_rec`
- Architecture: `SVTR_LCNet`
- Optimizer: Adam with cosine decay
- Epochs: `75`
- Batch size per card: `64`
- Input shape: `3 x 48 x 320`

## Hyperparameter Tuning

The notebook includes 10 tuning runs in `config/hyperparameter_tuning_run1_config.yaml` through `config/hyperparameter_tuning_run10_config.yaml`.

The commands follow the same pattern as the baseline training run, but swap the config file and save directory. For example:

```bash
python PaddleOCR/tools/train.py -c config/hyperparameter_tuning_run9_config.yaml \
	-o Global.pretrained_model=./pretrained/en_PP-OCRv5_mobile_rec_pretrained.pdparams \
		 Train.dataset.data_dir=./train_data \
		 Train.dataset.label_file_list=./train_data/train_list.txt \
		 Eval.dataset.data_dir=./train_data \
		 Eval.dataset.label_file_list=./train_data/val_list.txt \
		 Global.character_dict_path=./PaddleOCR/ppocr/utils/dict/ppocrv5_en_dict.txt \
		 Global.save_res_path=./output/logs/hyperparameter_tuning_run9_log.txt \
		 Global.save_model_dir=./output/models/hyperparameter_tuning_run9_model
```

## Evaluation

Use the PaddleOCR eval script to score a checkpoint on a validation or test split:

```bash
python PaddleOCR/tools/eval.py -c PaddleOCR/configs/rec/PP-OCRv5/multi_language/en_PP-OCRv5_mobile_rec.yaml \
	-o Global.pretrained_model=./pretrained/en_PP-OCRv5_mobile_rec_pretrained.pdparams \
		 Eval.dataset.data_dir=./train_data \
		 Eval.dataset.label_file_list=./train_data/val_list.txt \
		 Global.character_dict_path=./PaddleOCR/ppocr/utils/dict/ppocrv5_en_dict.txt
```

The notebook also evaluates performance by dataset slice, including handwritten, scene, and scanned subsets.

## Exporting an Inference Model

After training, export the best checkpoint into a static inference model:

```bash
python PaddleOCR/tools/export_model.py \
	-c config/hyperparameter_tuning_run9_config.yaml \
	-o Global.pretrained_model=./output/models/hyperparameter_tuning_run9_model/best_accuracy.pdparams \
		 Global.save_inference_dir=./output/finetuned_run9_infer \
		 Global.character_dict_path=./PaddleOCR/ppocr/utils/dict/ppocrv5_en_dict.txt
```

The exported directory should contain files like:

- `inference.json`
- `inference.pdiparams`
- `inference.yml`

## Output Artifacts

- `output/models/training_model/` - baseline training run outputs.
- `output/models/hyperparameter_tuning_run*/` - tuning run outputs and logs.
- `output/finetuned_run9_infer/` - exported inference model for deployment.

## Recommended Workflow

1. Prepare the dataset in PaddleOCR recognition format.
2. Update `training_config.yaml` or a tuning config with your dataset paths.
3. Run training with `PaddleOCR/tools/train.py`.
4. Inspect logs and validation accuracy in `output/models/.../train.log`.
5. Export the best checkpoint with `PaddleOCR/tools/export_model.py`.
6. Use the exported inference files for deployment or local inference.

## Notes

- The notebook paths use Kaggle-style absolute paths because the original experiments were run there. When working locally in this repository, replace them with the local paths shown above.
- If you change the label dictionary, keep `Global.character_dict_path` consistent across training, evaluation, and export.
