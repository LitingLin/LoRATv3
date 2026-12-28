# LoRATv3

This is the official repository for **[LoRATv3: Foveated Search and Low-Cost Relocation in Frame-Wise Causal Trackers](https://arxiv.org/abs/2612.00520)**.

[[Models and Raw Results](https://drive.google.com/drive/folders/1pYSfrB-tN5q_W0vTVuKXAw6jHP7vtJ4b?usp=sharing)]

## Results
| Tracker | LaSOT<br>SUC / P<sub>norm</sub> / P | VastTrack<br>SUC / P<sub>norm</sub> / P | LaSOT<sub>ext</sub><br>SUC / P<sub>norm</sub> / P | MACs (G) | FPS |
|:--|:-:|:-:|:-:|:-:|:-:|
| LoRATv3-B224 | 74.7 / 84.4 / 81.5 | 42.1 / 46.0 / 43.0 | 54.3 / 66.0 / 61.7 | 25.2 | 591 |
| LoRATv3-B224+ | 76.1 / 86.1 / 83.1 | 42.6 / 46.4 / 43.5 | 55.9 / 68.0 / 63.8 | 25.8 | 576 |
| LoRATv3-L378 | 76.9 / 85.8 / 84.2 | 48.7 / 53.5 / 52.6 | 56.0 / 67.9 / 64.0 | 279.4 | 215 |
| LoRATv3-L378+ | 78.1 / 87.3 / 85.6 | 49.2 / 54.1 / 53.1 | 56.8 / 69.0 / 65.1 | 287.0 | 209 |

## Method
<p align="center"><img src="figures/architecture.svg" alt="Architecture of LoRATv3" width="100%"></p>

**Architecture.** (a) The initial template $z_0$, the online templates $z_1$, $z_2$, $z_3$ and the foveated search
region $x$ are projected to tokens by the frozen patch embedding and processed by the frozen ViT blocks under
frame-wise causal attention, each stream with its own LoRA modules; the keys and values of the templates are cached
and reused in later frames. The auxiliary heads on the online templates are used in training. (b) On the output tokens
$H$ of the search region, the box head predicts a bounding box and an IoU score for every token, and the tracker
outputs the box of the token with the highest IoU score. The MLP presence head pools $H$ with a learned query and
predicts the presence score $p$, whether the target lies in the search region. Decoupling target presence from the
quality of the bounding box, which the IoU score estimates, makes the presence score a reliable signal for
relocation.

<p align="center"><img src="figures/search_region.svg" alt="Uniform and foveated search regions" width="70%"></p>

**Foveated search region.** (a) A uniform search region of side $S$, split into $16 \times 16$ patches of size $P$.
(b) The foveated search region keeps the patch size $P$ for the central $8 \times 8$ patches (blue) and uses $2P$ and
$4P$ in two outer tiers, so the same $16 \times 16$ patches cover a side of $2S$, four times the area. (c) LoRATv3
resamples every patch to $P \times P$ pixels (patch-level warp), and the ViT applies its patch embedding unchanged.
Orange: previous bounding box. Dashed: the area covered by (a).

<p align="center"><img src="figures/relocation.svg" alt="Relocation" width="70%"></p>

**Relocation.** When the presence score of the previous frame $p_\text{prev}$ is below $\tau_p = 0.5$, LoRATv3 also
tracks the relocation view, a second foveated search region centered on the bounding box of the last confident frame
(a frame whose output IoU score reaches $\tau_c = 0.85$), in the same forward pass and with the same template KV cache.
The tracker outputs the box from the relocation view if its presence score $\tilde{p}$ reaches $\tau_p$ and exceeds
$p$, and the box from the search region otherwise. In this example, the target, a hat, lies outside the search region
and inside the relocation view.

## Prerequisites
### Environment
Assuming you have a working python environment with pip installed.

#### system packages (ubuntu)
```shell
apt update
apt install -y libturbojpeg
```
JPEG frames are decoded by libjpeg-turbo, 3.x or 2.x.
#### install pytorch
Can be skipped if using NGC container. PyTorch version should be >= 2.0.
```shell
pip install torch torchvision
```
#### extra python packages
```shell
pip install -r requirements.txt
```
This codebase should also work on Windows and macOS for debugging purposes.
### Dataset
#### Download
- [LaSOT](https://huggingface.co/datasets/l-lt/LaSOT)
- [LaSOT_Extension](https://huggingface.co/datasets/l-lt/LaSOT-ext)
- [GOT-10k](http://got-10k.aitestunion.com/downloads)
- [TrackingNet](https://github.com/SilvioGiancola/TrackingNet-devkit)
- [COCO 2017](https://cocodataset.org/#download)
- [TNL2K](https://github.com/wangxiao5791509/TNL2K_evaluation_toolkit)
- [VastTrack](https://github.com/HengLan/VastTrack)
#### Unzip
The paths should be organized as follows:
```
LaSOT
├── airplane
├── basketball
...
├── training_set.txt
└── testing_set.txt

LaSOT_Extension
├── atv
├── badminton
...
└── wingsuit

GOT-10k
├── train
│   ├── GOT-10k_Train_000001
│   ...
├── val
│   ├── GOT-10k_Val_000001
│   ...
└── test
    ├── GOT-10k_Test_000001
    ...
    
TrackingNet
├── TEST
├── TRAIN_0
...
└── TRAIN_11

COCO
├── annotations
│   ├── instances_train2017.json
│   └── instances_val2017.json
└── images
    ├── train2017
    │   ├── 000000000009.jpg
    │   ├── 000000000025.jpg
    │   ...
    └── val2017
        ├── 000000000139.jpg
        ├── 000000000285.jpg
        ...
TNL2K_TEST
├── advSamp_Baseball_game_002-Done
├── advSamp_Baseball_video_01-Done
...

VastTrack_TEST
├── Aardwolf
│   ├── Aardwolf-1
│   │   ├── Groundtruth.txt
│   │   ├── nlp.txt
│   │   └── imgs
│   │       ├── 00001.jpg
│   │       ...
│   ...
...
```
#### Prepare ```consts.yaml```
Copy ```consts.yaml.template``` as ```consts.yaml``` (the first run does this if it is missing) and fill in the paths.
```yaml
LaSOT_PATH: '/path/to/lasot'
LaSOT_Extension_PATH: '/path/to/lasot_ext'
GOT10k_PATH: '/path/to/got10k'
TrackingNet_PATH: '/path/to/trackingnet'
COCO_2017_PATH: '/path/to/coco2017'
TNL2K_TEST_PATH: '/path/to/tnl2k_test'
VastTrack_TEST_PATH: '/path/to/vasttrack_test'
```
##### Packed datasets (optional)
`build_packed_datasets.py` packs the images and annotations of a dataset list into `.blob` and `.meta` files. Training and evaluation then read the datasets from these files instead of the raw dataset folders.
```shell
# default training, validation, test (GOT-10k val) and evaluation datasets
python build_packed_datasets.py config/_dataset/train.yaml /path/to/packed
python build_packed_datasets.py config/_dataset/val.yaml /path/to/packed
python build_packed_datasets.py config/_dataset/test-got10k-val.yaml /path/to/packed
python build_packed_datasets.py config/_dataset/test.yaml /path/to/packed
# GOT-10k protocol (--mixin got10k): training, validation and evaluation datasets; the test dataset is test-got10k-val.yaml above
python build_packed_datasets.py config/_dataset/train-got10k.yaml /path/to/packed
python build_packed_datasets.py config/_dataset/val-got10k.yaml /path/to/packed
python build_packed_datasets.py config/_dataset/test-got10k.yaml /path/to/packed
```
Then add the folder to ```consts.yaml```:
```yaml
dataset_paths: ['/path/to/packed']
```
The `*_PATH` entries of the packed datasets, e.g. `LaSOT_PATH`, can then stay empty. The `.blob` and `.meta` files are self-contained: copy them into the `dataset_paths` folder of another machine to use them there.
#### Login to wandb (optional)
Register an account at [wandb](https://wandb.ai/), then login with the command below, and add `--enable_wandb` to the commands to log to wandb.
```shell
wandb login
```
## Tracking with Released Models
The models in [Results](#results) are on the Hugging Face Hub: [l-lt/LoRATv3-B224](https://huggingface.co/l-lt/LoRATv3-B224) and [l-lt/LoRATv3-L378](https://huggingface.co/l-lt/LoRATv3-L378).
### Python
In the root folder of this repository:
```python
from trackit.core.runtime.application.tracker import Tracker

tracker = Tracker.from_pretrained('l-lt/LoRATv3-B224')  # device='cuda' by default; pass device='mps' on a Mac
tracker.init(image, bbox)  # the first frame and the target's box
x, y, w, h = tracker.track(image)  # every later frame, in order
```
`image` is a (3, H, W) `torch.uint8` RGB tensor on any device (a frame on the tracker's device is not copied to the host); `bbox` is `[x, y, w, h]` (top-left corner, width and height, in pixels). Call `init` again to track another target, and `tracker.close()` to free the model.
### Video file
```shell
pip install av
python track_video_hf.py l-lt/LoRATv3-B224 cat.mp4 --box=100,200,50,80 --output cat_boxes.txt
```
The first argument is the model, a repository above or a folder from `export_tracker_hf.py`; `--box` is the target in the first frame (`x,y,w,h`, as `bbox` above); `cat_boxes.txt` gets one `x,y,w,h` line per frame. `--device` sets the device (default `cuda`; `mps` on a Mac).
For images, use `--source_type image_folder` with a folder, or `--source_type image_list` with a list of image files. The images of a folder are sorted by file name as in Windows File Explorer, so `2.jpg` comes before `10.jpg`; add `--disable_natural_keys` to compare the names character by character. `av` is not needed for images.
For a camera, use `--source_type camera` with its index (`0` for the first camera). `--box` is the target in the first frame after the model is loaded. The tracker always takes the newest frame, frames in between are skipped. Press Ctrl-C to stop.
### GUI
```shell
pip install PyQt6 av
python track_gui_hf.py l-lt/LoRATv3-B224
```
Open a video file, a folder of images (Open folder...), image files (Open images...) or a camera, draw a box around the target and press Track. The model and `--device` are given as for `track_video_hf.py`.
### Your own model
A model trained with this repository, with its config (`config/<method>/<config>`):
```python
tracker = Tracker.from_config('LoRATv3', 'B-224', '/path/to/model.safetensors')
```
```shell
python track_video.py LoRATv3 B-224 cat.mp4 --weight_path /path/to/model.safetensors --box=100,200,50,80 --output cat_boxes.txt
python track_gui.py LoRATv3 B-224 --weight_path /path/to/model.safetensors
```
or as a folder, which `Tracker.from_pretrained`, `track_video_hf.py` and `track_gui_hf.py` take in place of a repository:
```shell
python export_tracker_hf.py LoRATv3 B-224 --weight_path /path/to/model.safetensors --output_dir /path/to/folder
```
To publish the folder on the Hugging Face Hub, run `hf upload your-name/your-model /path/to/folder` after `hf auth login`.
`--mixin_config` and `--seed` work as for `main.py`. The other methods in `config/` work the same way: after the mixins, the mixin config `tracker` ([config/_mixin/tracker.yaml](config/_mixin/tracker.yaml)) makes the tracker's config (`config.json` of the folder): `run.type` `tracker`, the evaluation data branch (`run.data.eval`) as `run.data`, with the frames given one at a time (data source and sampler `live`, batch size 1, no data workers), and the test runner (`run.runner.test`) as `run.runner`. A method or a config can have its own `tracker.yaml` (in `config/<method>/_mixin/` or `config/<method>/<config>/mixin/`), or `--tracker_config` names another one.
## Training & Evaluation

Note: Our code performs evaluation automatically when model training is complete.

- **Model weight** is saved in ```/path/to/output/run_id/checkpoint/epoch_{last}/model.safetensors```.
- **Performance metrics** can be found on terminal output and wandb dashboard.
- **Tracking results** are saved in ```/path/to/output/run_id/eval/epoch_{last}/```.

### Using run.sh helper script (Linux with NVIDIA GPU only)
```shell
# Train and evaluate LoRATv3-B224 on all GPUs
./run.sh LoRATv3 B-224 --output_dir /path/to/output
# Train and evaluate LoRATv3-L378 on all GPUs
./run.sh LoRATv3 L-378 --output_dir /path/to/output
# Train and evaluate LoRATv3-B224 following GOT-10k protocol on all GPUs
./run.sh LoRATv3 B-224 --output_dir /path/to/output --mixin got10k
# Train and evaluate on specific GPUs
./run.sh LoRATv3 B-224 --output_dir /path/to/output --device_ids 0,1,2,3
# Train and evaluate on multiple nodes
./run.sh LoRATv3 B-224 --output_dir /path/to/output --nnodes $num_nodes --node_rank $node_rank --master_address $master_node_ip --date 2024.03.07-04.59.08-976343
```
You can set the default settings, e.g. `output_dir`, in ```run.sh```.

The LoRATv3 configs evaluate with relocation: `LoRATv3 B-224` and `LoRATv3 L-378` give LoRATv3-B224+ and LoRATv3-L378+ in [Results](#results); add `--mixin no_relocation` for LoRATv3-B224 and LoRATv3-L378.
### Call main.py directly
```shell
# Train and evaluate LoRATv3-B224 on single GPU
python main.py LoRATv3 B-224 --output_dir /path/to/output

# Train and evaluate LoRATv3-B224 on all GPUs
python main.py LoRATv3 B-224 --distributed_nproc_per_node $num_gpus --distributed_do_spawn_workers --output_dir /path/to/output

# Train and evaluate LoRATv3-B224 on multiple nodes, run_id need to be set manually
python main.py LoRATv3 B-224 --master_address $master_address --distributed_node_rank $node_rank --distributed_nnodes $num_nodes --distributed_nproc_per_node $num_gpus --distributed_do_spawn_workers --output_dir /path/to/output --run_id $run_id
```
See ```python main.py --help``` for more options.

Note: If you encounter any issues with torch.compile, disable it with ```--mixin disable_torch_compile```.

### Evaluation
Our code performs evaluation automatically when model training is complete. You can run evaluation only with the following command:
```shell
# evaluation only, on the datasets defined in config/_dataset/test.yaml
./run.sh LoRATv3 B-224 --output_dir /path/to/output --mixin evaluation --weight_path /path/to/model.safetensors
```
The evaluated datasets are defined in ```config/_dataset/test.yaml```. Each dataset also has its own evaluation mixin in `config/_mixin`, e.g. `eval_lasot` or `eval_vasttrack`. To run the tracker on a video, images or a camera, see [Videos, Images and Cameras](DATASET.md#videos-images-and-cameras).

Note that, as defined in ```config/LoRATv3/run.yaml```, we evaluate LaSOT Extension dataset three times. The final performance is the average of the three evaluations.

Results are saved in ```/path/to/output/run_id/eval/epoch_{last}/```, where `run_id` is the current run ID, and `epoch_{last}` is the last epoch.

You can use the analysis scripts in pytracking derived codebase to re-calculate the metrics. [OSTrack](https://github.com/botaoye/OSTrack) is recommended. Recent SOT codebases have slightly different metrics implementations compared with earlier ones, e.g. this line in [STARK](https://github.com/researchmm/Stark/blob/162e1d37a38f92251cb380e90ccdb59608f2df3c/lib/test/analysis/extract_results.py#L77) v.s. [Pytracking](https://github.com/visionml/pytracking/blob/7eb9e74bd3d40e29dbcec444902237da13de247b/pytracking/analysis/extract_results.py#L78).

#### TrackingNet evaluation
Once the full evaluation is done, result files are saved in ```/path/to/output/run_id/eval/epoch_{last}/TrackingNet-test.zip```.

Submit this file to the [TrackingNet evaluation server](https://www.codabench.org/competitions/13665/) to get the result of TrackingNet test split.

### Train and evaluate with GOT-10k dataset
```shell
# Train and evaluate LoRATv3-B224 following GOT-10k protocol on all GPUs
./run.sh LoRATv3 B-224 --output_dir /path/to/output --mixin got10k
```
Submit ```/path/to/output/run_id/eval/epoch_{last}/GOT10k-test.zip``` to the [GOT-10k evaluation server](http://got-10k.aitestunion.com/) to get the result of GOT-10k test split.

Evaluation only:
```shell
# evaluation only, on GOT-10k dataset
./run.sh LoRATv3 B-224 --output_dir /path/to/output --mixin got10k --mixin evaluation --weight_path /path/to/model.safetensors
```

Note that, as defined in ```config/LoRATv3/_mixin/got10k.yaml```, we evaluate GOT-10k dataset three times.

## VOT toolkit integration
```shell
pip install vot-toolkit==0.7.4
cd /path/to/vot_workspace
vot initialize vot2022/shorttermbox
```
Fill the path to the VOT dataset in ```consts.yaml```:
```yaml
VOT2022STB_PATH: '/path/to/vot_workspace/sequences'
```
Run the VOT experiment:
```shell
python vot_main.py vot2022/shorttermbox LoRATv3 B-224 /path/to/output --tracker_name LoRATv3 --weight_path /path/to/model.safetensors
```
The supported stacks are listed in ```trackit/core/third_party/vot/supported_stacks.py```. By default, vot_main.py will automatically attach ```vot.yaml```. VOT toolkit related data pipeline is defined in this file. If you encounter problems, you can enable file logging with ```--enable_file_logging``` switch.

## Custom Dataset
[This page](DATASET.md) describes how to create a custom dataset for training and evaluation.

## Resumable Checkpointing
The run file of LoRATv3 saves a resumable checkpoint every 10 epochs and at the last epoch, and writes `recovery.yaml` in the `checkpoint` directory. Resume an interrupted run with the `--resume` argument:
```shell
./run.sh LoRATv3 B-224 --output_dir /path/to/output --resume /path/to/output/run_id/checkpoint/recovery.yaml
```
## Citation
```bibtex
@article{loratv3,
  title={Lo{RAT}v3: Foveated Search and Low-Cost Relocation in Frame-Wise Causal Trackers},
  author={Lin, Liting and Zhang, Zhipeng and Huang, Yuqing and Xu, Yong and Ling, Haibin},
  journal={arXiv preprint arXiv:2612.00520},
  year={2026}
}
```
