# SceneDiff Annotator (Argos fork)

This fork of the [SceneDiff annotator](https://github.com/yuqunw/scenediff_annotator) was used to
annotate **Argos-CD-real**, the real-world part of the Argos-CD benchmark from **Argos: Adapt Rich
Geometric Priors for Generalizable Online Scene-Change-Detection**
([project page](https://www.multyxu.com/argos/), [arXiv:2610.10181](https://arxiv.org/abs/2610.10181),
[code](https://github.com/MIT-SPARK/Argos), [dataset](https://huggingface.co/datasets/MultyXu/Argos-CD)).
Changes from the original:

- **Several views per object.** An object can be annotated in more than one part of a video; each
  view is a separate SAM2 track with id `original_obj_idx + 1 + 100 * view_idx`, so the views of an
  object appear in `segments.pkl` under different ids. Objects and views can be added or removed
  during annotation.
- **Re-annotation** from the review page replaces the prompts of the objects you click again and
  keeps the others.
- **Masks start at an object's first click**, extended up to 30 frames backward while the object
  stays visible, instead of being propagated from the first frame of the video.
- The offline propagation job writes its output to a log file, and SAM2 runs under bfloat16
  autocast on CUDA.

To turn the sessions into the per-frame masks Argos reads, merging the views of each object, use
`scripts/process_scenediff_data.py --merge_views` from the Argos repository.

The original README follows.

---

A video annotation tool for logging down changes between paired video sequences. 

🔗 Check out the [project page](https://yuqunw.github.io/SceneDiff) for more details.

## Overview

The SceneDiff Annotator is built on top of [SAM2](https://github.com/facebookresearch/sam2) and provides a complete workflow for annotating changes between video pairs:

- **Upload & Configure**: Upload video pairs and specify object attributes (deformability, change type, multiplicity)
- **Interactive Annotation**: Provide sparse point prompts on selected frames with an intuitive click-based interface
- **Offline Propagation**: Automatically propagate masks throughout both videos
- **Review & Refine**: Visualize annotated videos, refine annotations, and verify results

### Demo
https://github.com/user-attachments/assets/1779894f-f843-4e9b-a651-3fcb0ae43166

*Watch the video above to see the annotation tool in action.*

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended for faster processing)
- ffmpeg

### Setup Instructions

1. **Clone the repository** (including SAM2 submodule):
   ```bash
   git clone --recursive https://github.com/MultyXu/scenediff_annotator
   cd scenediff_annotator
   ```

2. **Create conda environment and install SAM2 and dependencies**:
   ```bash
   conda create -n scenediff_annotator python=3.10 -y
   conda activate scenediff_annotator
   pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121 # Install the pytorch fitting your nvcc version    
   pip install -r requirements.txt
   cd sam2 && pip install -e .
   ```

3. **Download SAM2 checkpoints** (the app uses `sam2.1_hiera_large.pt`):
   ```bash
   cd checkpoints && bash download_ckpts.sh
   cd ../..
   ```

For detailed SAM2 installation instructions, refer to the [official SAM2 repository](https://github.com/facebookresearch/sam2).

## Usage

### Starting the Application

1. **Launch the backend server**:
   ```bash
   python backend.py
   ```

2. **Open the web interface**:
   Navigate to `http://localhost:5001` in your web browser. The server listens on all interfaces
   (`0.0.0.0`), so it is also reachable from other machines on your network.

### Annotation Workflow

1. **Upload Videos**: Upload a pair of videos, fill in the Scene Type, and wait for the initialization.

2. **Configure Object Attributes**: 
   - Specify the number of changed objects
   - Specify the name, multiplicity index
   - Specify the appearance in video 1 and video 2 and number of frames for annotation
   - Specify the deformabiltiy

3. **Provide Annotations**:
   - Select the frame in the video
   - Click to add point prompts

4. **Run Offline Propagation**:
   - After all annotation, click `Start Offline Job` to begin mask propagation
   - SAM2 will propagate objects throughout both videos offline. Could close the page.

5. **Review & Refine**:
   - Navigate to `Review Sessions` to visualize results
   - Review or refine annotations if needed

## Output Format

The uploaded videos and generated outputs are saved at `./uploads` and `./results`. The annotation tool generates two primary output files:

- **`inference_data.pkl`**: Stores initial prompt inputs used for mask propagation
- **`segments.pkl`**: Contains the final segmentation masks and metadata

### Segments Structure

The `segments.pkl` file follows this hierarchical structure:

```python
segments = {
    'scenetype': str,                    # Type of scene change
    'video1_objects': {
        'object_id': {
            'frame_id': RLE_Mask         # Run-length encoded mask
        }
    },
    'video2_objects': {
        'object_id': {
            'frame_id': RLE_Mask         # Run-length encoded mask
        }
    },
    'objects': {
        'object_1': {
            'label': str,                # Object label/name
            'in_video1': bool,           # Present in video 1
            'in_video2': bool,           # Present in video 2
            'deformability': str         # 'rigid' or 'deformable'
        }
    }
}
```

### Loading Masks

To convert RLE masks back to tensors:

```python
import torch
from pycocotools import mask as mask_utils

# Load and decode RLE mask
tensor_mask = torch.tensor(mask_utils.decode(rle_mask))
```

<!-- ## Citation

If you use this annotation tool in your research, please cite the SceneDiff project:

```bibtex
@misc{scenediff2024,
  title={SceneDiff: Scene Change Detection and Analysis},
  author={Your Name},
  year={2024},
  howpublished={\url{https://yuqunw.github.io/SceneDiff}}
}
``` -->

## Acknowledgements

This project is built upon the excellent [SAM2 repository](https://github.com/facebookresearch/sam2) (Segment Anything Model 2). We gratefully acknowledge their contributions to the computer vision community.

## License

See [LICENSE](LICENSE) for more information.
