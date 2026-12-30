# MWAF-Net

Multi-Wavelet Attention Fusion Network for Pediatric Heart Sound Classification

[Project page](https://lieasy.github.io/MWAF-Net/) · [Results](https://lieasy.github.io/MWAF-Net/manuscript-tables.html) · [Analyses](https://lieasy.github.io/MWAF-Net/extended-results.html) · [Figures](https://lieasy.github.io/MWAF-Net/visual-atlas.html)

## Model profiles

| Five-class backbone | Registered | Active | FP32 MiB |
| --- | ---: | ---: | ---: |
| [Compact R0](mwaf/compact.py) | 1,683,083 | 1,117,451 | 6.42 |
| [Compact R5](configs/compact_r5.yaml) · No refinement | 1,115,691 | 746,667 | 4.26 |
| [Enhanced](mwaf/model.py) · 64-channel stem | 1,646,265 | 1,646,265 | 6.28 |

The compact backbone starts with 32 channels. Its registered count includes frozen scale and shift tensors used only for initialisation. The active count includes parameters connected to the loss.

## Quick start

Install PyTorch for your device. To check the profiles without a dataset, run

~~~bash
python -m pip install -r requirements.txt
python scripts/profile_model.py
~~~

Table XI uses a binary head (1,682,696 registered parameters). To reproduce the operation count, install `ultralytics-thop==2.2.7` and run `python scripts/profile_model.py --classes 2 --operations`. One multiply–accumulate counts as one operation.

## Train on ZCHSound

Provide a WAV directory and a CSV with filename and label columns. This example trains the compact five-class model.

~~~bash
python scripts/prepare_dataset.py --task clean_multiclass --audio_dir data/wav --label_file data/labels.csv --output_dir dataset/five --seed 42
python scripts/train.py --config configs/compact_r0.yaml --data_dir dataset/five --output_dir runs/r0 --seed 6001
python scripts/evaluate.py --checkpoint runs/r0/best.pt --data_dir dataset/five
~~~

Use [compact_r5.yaml](configs/compact_r5.yaml) with the same prepared split and a separate output directory for the ablation. The five original [task presets](configs/) retain the enhanced implementation. Exact split replay requires the corresponding manifest.

## Data partitions

The [preparation script](scripts/prepare_dataset.py) splits recordings before segmentation. It groups identical files by SHA-256 and links CirCor visits using Patient ID and Additional ID. For ZCHSound, provide a `subject_id` or `patient_id` column if available. Otherwise, grouping starts from the recording name.

Use `--split_manifest` to replay a saved partition. The training seed does not change the prepared split. Dataset files, individual predictions and trained weights are not included.
