# MWAF-Net

Multi-Wavelet Attention Fusion Network for Pediatric Heart Sound Classification

[Project page](https://lieasy.github.io/MWAF-Net/) · [Results](https://lieasy.github.io/MWAF-Net/manuscript-tables.html) · [Analyses](https://lieasy.github.io/MWAF-Net/extended-results.html) · [Figures](https://lieasy.github.io/MWAF-Net/visual-atlas.html)

## Quick start

Install a PyTorch build for your device, then install the remaining dependencies. Download the datasets separately. The example uses ZCHSound WAV files and a CSV with filename and label columns.

~~~bash
python -m pip install -r requirements.txt
python scripts/prepare_dataset.py --task clean_multiclass --audio_dir data/wav --label_file data/labels.csv --output_dir dataset/five --seed 1001
python scripts/train.py --config configs/clean_multiclass.yaml --data_dir dataset/five --output_dir runs/five --seed 1001
python scripts/evaluate.py --checkpoint runs/five/best.pt --data_dir dataset/five
~~~

The five [configurations](configs/) cover high- and low-quality ZCHSound binary classification, high-quality five-class classification, and CirCor Outcome and Murmur. The site also reports pooled-quality results and controlled experiments. The public five-class preset uses class weights and shuffled batches. The enhanced multi-class protocol uses balanced sampling.

## Data partitions

The [preparation script](scripts/prepare_dataset.py) splits recordings before segmentation. It groups identical files by SHA-256 and links CirCor visits using Patient ID and Additional ID. For ZCHSound, provide a `subject_id` or `patient_id` column if available. Otherwise, grouping starts from the recording name.

Use `--split_manifest` to replay a saved partition. The training seed does not change the prepared split. Dataset files, individual predictions and trained weights are not included.
