# Dataset Preparation and Data Format

This document describes the RGB-video annotation pipeline and motion representation for **GFTVQ-SAP**. It complements the dataset description and annotation appendix of the paper.

**Availability.** Code, fitted motion annotations, model weights, and evaluation scripts are planned for release upon acceptance. This page documents the preparation procedure; it does not announce that these resources are already available. The file organization and field names below define a **proposed release schema**, to be finalized against the released preprocessing code.

## 1. Datasets and splits

| Dataset | Language and domain | Sequences | Split protocol |
| --- | --- | ---: | --- |
| PHOENIX14T-AVATAR | German Sign Language; weather broadcasts | 8,257 source sequences | Retain the official PHOENIX14T train/development/test assignments. |
| DCSL-2.1k-AVATAR | Chinese Sign Language; daily communication | 2,100 | 2,000 training, 50 validation, and 50 test sequences. |

DCSL-2.1k was recorded from **four signers** using an RGB camera in a controlled indoor studio. It contains **610 unique glosses** and **885 unique spoken-language tokens**. Spoken-language sentences were curated and reviewed by CSL linguists; gloss annotations were produced by sign-language experts and manually reviewed.

The DCSL-2.1k training set contains three signers. Validation and test contain disjoint sequences from the same fourth signer, who is absent from training. Thus, the evaluation signer is unseen during training, but validation and test are **not mutually signer-independent**. Release manifests must preserve these assignments rather than randomly resplitting sequences or frames.

The statistics above follow the current GFTVQ-SAP study. The dataset counts and training schedules reported in the separate Sign4DAvatar paper must not be substituted for these settings.

## 2. Annotation pipeline

The supplied annotation diagram uses **YOLOX**, **AlphaPose-WholeBody**, **OSX**, constrained SMPL-X refinement, and a **Butterworth filter**. Sign4DAvatar is a methodological reference for pseudo-annotation refinement and temporal filtering; its recovery architecture is not assumed to replace the OSX blocks shown here.

```mermaid
flowchart TD
    V["RGB video"] --> D["YOLOX signer detection"]
    D --> K["AlphaPose-WholeBody keypoints"]
    V --> I["OSX initialization"]
    D --> I
    K -->|2D reprojection constraint| O["SMPL-X refinement"]
    I -->|3D pseudo-reference| O
    A["Temporal acceleration constraint"] --> O
    O --> F["Butterworth temporal smoothing"]
    F --> E["Motion parameters and aligned annotations"]
```

### 2.1 Video decoding and signer detection

Decode each sequence in its original temporal order. Run YOLOX to locate the signer and retain the person bounding box and its association with each source frame. If cropped images are used, preserve the crop transformation so that detector keypoints and projected SMPL-X joints can be compared in the same image coordinates.

Record source frame indices, timestamps, frame rate, resolution, and any resampling or dropped-frame decisions. A temporal filter must use the sampling rate of the actual motion sequence, which can differ from the original video rate after resampling.

### 2.2 Whole-body 2D keypoints

Apply AlphaPose-WholeBody to obtain upper-body, hand, and facial landmarks, denoted by $K_{\mathrm{UpBody}}$, $K_{\mathrm{Hand}}$, and $K_{\mathrm{Face}}$. Retain detection scores when available and define an explicit correspondence between detector landmarks and the SMPL-X landmarks used for fitting.

Detector keypoints and SMPL-X articulated joints have different definitions. In particular, hand landmarks must not be interpreted as the 15 joint-rotation vectors used by each hand stream. Any confidence threshold, missing-landmark treatment, or selected landmark subset must be reported with the preprocessing configuration.

### 2.3 OSX initialization

Use OSX to obtain initial SMPL-X pose, shape, expression, and camera estimates from the signer images. Decode these estimates through the SMPL-X layer to obtain initial 3D joints and mesh geometry. These predictions provide the initialization and 3D pseudo-reference for refinement.

The 3D pseudo-reference is model-derived supervision, not independently captured 3D motion ground truth.

### 2.4 Refinement with spatial and temporal constraints

The refinement procedure combines the three constraints shown in the diagram:

| Constraint | Purpose |
| --- | --- |
| 2D reprojection | Align projected SMPL-X landmarks with detected 2D landmarks. |
| 3D pseudo-reference | Keep refined geometry consistent with the initial model estimates and discourage unconstrained drift. |
| Temporal acceleration | Penalize abrupt changes between neighboring frames to reduce fitting jitter. |

A schematic objective for these constraints is

$$
\mathcal{L}_{\mathrm{refine}} =
\lambda_{2D}\mathcal{L}_{2D} +
\lambda_{3D}\mathcal{L}_{3D} +
\lambda_{\mathrm{acc}}\mathcal{L}_{\mathrm{acc}}.
$$

For example, a 2D term compares $\Pi_{C_t}(J(P_t))$ with detected landmarks, and a 3D term compares $J(P_t)$ with the corresponding initialized joints $J(P_t^{(0)})$. Here, $P_t$ denotes the fitted SMPL-X parameters and $C_t$ the camera parameters. For a uniformly sampled sequence, an acceleration penalty can be expressed as

$$
\mathcal{L}_{\mathrm{acc}} = \sum_{t=2}^{T-1}
\left\|J(P_{t+1}) - 2J(P_t) + J(P_{t-1})\right\|_2^2.
$$

These equations summarize the supplied diagram, rather than specify unverified implementation details. The release configuration must state the exact loss definitions, landmark correspondences, confidence treatment, optimization variables, additional regularizers if used, weights, optimizer, iteration schedule, and stopping criterion. The 100-epoch correction schedule and 16-frame processing described in Sign4DAvatar are not automatically the settings of this pipeline.

### 2.5 Butterworth smoothing and export

Apply Butterworth temporal filtering to the refined motion to suppress residual jitter. Report the filtered quantities, filter type, order, cutoff frequencies, sampling rate, phase handling, and sequence-boundary handling. Rotation filtering must account for axis-angle representation discontinuities; smoothing should not be interpreted as proof that fine hand articulation is correct.

Export the final SMPL-X parameters and associated 2D/3D keypoints with consistent frame indexing. Preserve missing-frame or fitting-validity information where applicable. Any interpolation, frame rejection, or sequence exclusion must be documented rather than silently changing the correspondence with the video and text.

## 3. Motion representation used by GFTVQ-SAP

The current manuscript defines four observed motion streams:

| Stream | Per-frame content | Sequence shape | Packed columns |
| --- | --- | --- | --- |
| Body $M^B$ | Axis-angle rotations of 8 selected upper-body joints | `[T, 8, 3]`, flattened to `[T, 24]` | `0:24` |
| Left hand $M^{LH}$ | Axis-angle rotations of 15 left-hand joints | `[T, 15, 3]`, flattened to `[T, 45]` | `24:69` |
| Right hand $M^{RH}$ | Axis-angle rotations of 15 right-hand joints | `[T, 15, 3]`, flattened to `[T, 45]` | `69:114` |
| Face $M^F$ | 10 SMPL-X expression coefficients | `[T, 10]` | `114:124` |

The packed sequence is

$$
M = [M^B; M^{LH}; M^{RH}; M^F] \in \mathbb{R}^{T\times124},
\qquad d_w = 8\times3 + 15\times3 + 15\times3 + 10 = 124.
$$

Concatenation is along the feature dimension. Joint rotations are axis-angle vectors in radians; expression coefficients are not angles. The exact eight upper-body joint indices, their order, and the left/right-hand joint orders must accompany the data. They are not recoverable from the dimensionality alone and are not specified by this document.

The **interaction stream is learned by the Interaction Graph Generator**, rather than supplied as a fifth raw annotation field. DHVQ motion-code sequences are derived during model preparation; they are not the original SMPL-X annotations.

### Full recovery annotations versus training features

Keep the full recovery output separately from the 124-dimensional training vector. Complete SMPL-X rendering can require global orientation, lower-body and other body rotations, jaw/eye rotations, shape, translation, and camera information. These additional quantities must not be appended to the model input unless the manuscript and model configuration are changed accordingly.

Hand PCA coefficients, if present in raw recovery outputs, must be converted into the declared 15-by-3 axis-angle representation before export. Record the hand-mean convention, SMPL-X model variant, and model version needed to reproduce decoding. The face stream contains expression coefficients; it must not be replaced with facial landmark coordinates or jaw rotations.

## 4. Proposed release layout

The following paths and keys are an export specification, not a claim that corresponding files or loaders are already released.

| Path | Contents |
| --- | --- |
| `dataset_info.json` | Dataset identity, schema version, model configuration, joint mappings, coordinate conventions, and preprocessing configuration. |
| `annotations/train.jsonl` | One sequence record per training sample. |
| `annotations/val.jsonl` | Validation records; `val` corresponds to the development split where applicable. |
| `annotations/test.jsonl` | Test records. |
| `motions/<sample_id>.npz` | Four model-input streams in the shapes defined below. |
| `smplx/<sample_id>.npz` | Full fitted SMPL-X recovery parameters, when included in the release. |
| `keypoints/<sample_id>.npz` | Detected 2D landmarks, model-derived 3D joints, and available validity/confidence information. |
| `videos/<sample_id>.<ext>` | Source video, only when redistribution is permitted; otherwise record its source identifier. |

### 4.1 Sequence manifest

Use UTF-8 JSON Lines, with one object per sequence. Paths are relative to the dataset root.

| Field | Type | Meaning |
| --- | --- | --- |
| `sample_id` | string | Unique identifier shared by annotations and motion files. |
| `dataset` | string | `PHOENIX14T-AVATAR` or `DCSL-2.1k-AVATAR`. |
| `split` | string | `train`, `val`, or `test`. |
| `signer_id` | string | Stable anonymized signer identifier. |
| `text` | string | Original spoken-language sentence paired with the sequence. |
| `gloss` | array of strings or null | Optional gloss annotation; not required by the gloss-free generation model. |
| `num_frames` | integer | Number of exported motion frames. |
| `fps` | number | Sampling rate of the exported motion. |
| `motion_path` | string | Relative path to the model-input NPZ file. |
| `smplx_path` | string or null | Path to full recovery parameters, if distributed. |
| `keypoints_path` | string or null | Path to associated keypoint annotations. |
| `video_path` | string or null | Local video path, if distributed. |
| `source_id` | string | Identifier of the original video/sequence. |

Retain the original text. Document any separate tokenization or normalization used for training. Gloss fields support annotation and baseline requirements but must not be introduced into the input of the gloss-free model.

### 4.2 Model-input NPZ fields

Store numeric arrays without Python object pickles. The following float arrays use `float32`:

| Key | Shape | Description |
| --- | --- | --- |
| `body_pose` | `[T, 8, 3]` | Selected upper-body joint rotations in the declared order. |
| `left_hand_pose` | `[T, 15, 3]` | Left-hand joint rotations. |
| `right_hand_pose` | `[T, 15, 3]` | Right-hand joint rotations. |
| `expression` | `[T, 10]` | Facial expression coefficients. |
| `timestamps` | `[T]` | Motion-frame times in seconds. |
| `source_frame_indices` | `[T]`, integer | Corresponding source video frames, using a documented indexing convention. |
| `valid_mask` | `[T]`, Boolean | Validity information if fitting failures or repaired frames are tracked. |

The four motion streams are required. Temporal correspondence and any validity information may be stored in an accompanying metadata file if that alternative is explicitly documented. Flatten joints in the listed order and retain the three axis-angle coordinates together for each joint.

### 4.3 Full SMPL-X and keypoint fields

Full recovery files should preserve the available fields needed for reconstruction, separately from the selected model inputs:

| Field | Shape or description |
| --- | --- |
| `global_orient` | `[T, 3]`, root axis-angle orientation. |
| `body_pose` | `[T, 21, 3]`, full SMPL-X body rotations excluding the root. |
| `left_hand_pose`, `right_hand_pose` | Each `[T, 15, 3]`. |
| `jaw_pose`, `leye_pose`, `reye_pose` | Each `[T, 3]`, if estimated or fixed for reconstruction. |
| `expression` | `[T, 10]` for the representation used here. |
| `betas` | Shape coefficients; document their number and whether they are clip-level or frame-dependent. |
| `transl` | `[T, 3]`, if retained. |
| Camera parameters | Save their actual layout and projection convention; do not assume perspective or weak perspective without recording it. |

For keypoints, declare `keypoints2d: [T, N2, 2]` and `keypoints3d: [T, N3, 3]`, with optional 2D confidence scores and landmark-validity masks. Record the names and ordering of all `N2` and `N3` landmarks. Detected 2D landmarks and model-derived 3D joints need not have equal counts or identical ordering.

Specify image/crop coordinates for 2D arrays, and coordinate axes, handedness, origin, and physical units for 3D arrays. Preserve a camera/geometry convention consistent with SMPL-X decoding. Motion-space evaluation values must not be relabeled as centimeter errors without the corresponding conversion and metric definition.

## 5. Minimal loading example

This example illustrates the proposed `motions/` schema. It validates the input shapes and constructs the paper's four streams; it does not replace the unreleased preprocessing or training code.

```python
from pathlib import Path
import numpy as np

sample_path = Path("motions/<sample_id>.npz")
with np.load(sample_path, allow_pickle=False) as sample:
    body = sample["body_pose"]
    left = sample["left_hand_pose"]
    right = sample["right_hand_pose"]
    face = sample["expression"]

T = body.shape[0]
expected = ((T, 8, 3), (T, 15, 3), (T, 15, 3), (T, 10))
for array, shape in zip((body, left, right, face), expected):
    if array.shape != shape or array.dtype != np.float32:
        raise ValueError(f"Expected float32 {shape}, got {array.dtype} {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Motion contains non-finite values")

streams = {
    "B": body.reshape(T, 24),
    "LH": left.reshape(T, 45),
    "RH": right.reshape(T, 45),
    "F": face,
}
motion = np.concatenate([streams[p] for p in ("B", "LH", "RH", "F")], axis=-1)
assert motion.shape == (T, 124)
```

Any feature-normalization statistics must be computed on the training split only and then reused for validation and test. Preserve the inverse transform required for reconstruction. Ground-truth test motions must not be used to fit model-input normalizers or select preprocessing hyperparameters.

## 6. Annotation quality and limitations

Motion supervision consists of automatically estimated and refined **pseudo-annotations**. Reprojection, 3D initialization constraints, acceleration regularization, and filtering target different sources of fitting error; they do not guarantee correct anatomy or linguistic content in every frame. Occluded hands, motion blur, hand-face contact, and rapid finger articulation can remain difficult.

Expert review of gloss annotations must not be presented as evidence of a manual audit of all fitted motions. No numerical fitting failure rate or exhaustive manual pose-inspection result is established by this document. Such results should be reported only with the actual audit method, denominator, and failure criterion.

Useful release validation includes checking frame/annotation correspondence, finite parameter values, joint mappings, split membership, repeated sample identifiers, and the declared handling of failed detections or fits. Report any exclusions and whether sequence counts describe source videos or successfully retained annotations.

## 7. Details pending release

The following information is not fixed by the current documentation and must be populated from the actual collection and preprocessing records. It should not be guessed from the reference paper.

| Item | Information to supply |
| --- | --- |
| Recording configuration | Camera model, resolution, original frame rate, and exported motion frame rate. |
| Signer background | Anonymized demographics and signing background, to the extent permitted for release. |
| Sentence statistics | Tokenization definition and per-split length range, mean, median, standard deviation, and distribution. |
| Joint mappings | Exact eight upper-body indices, all stream orders, and detector-to-SMPL-X landmark correspondences. |
| Recovery configuration | Model/checkpoint versions, camera convention, optimization variables, exact losses and weights, and fitting schedule. |
| Filtering configuration | Filtered variables, type, order, cutoffs, sampling rate, phase handling, and boundaries. |
| Fit quality | Measured failure rate, acceptance/exclusion rules, missing-data policy, and any actual pose-audit procedure. |
| Serialization | Final file keys and paths, SMPL-X variant, hand conventions, shape handling, and coordinate units. |
| Consent and licensing | Actual participant-consent and redistribution scope, dataset license, and applicable source-dataset terms. |

Release of DCSL-2.1k materials must follow the participants' documented consent and the final dataset license. PHOENIX14T-derived materials remain subject to the source dataset's applicable terms. SMPL-X model assets and third-party software are governed by their respective providers' terms; this document does not grant redistribution rights to those assets. A final license name and consent statement are pending documentation and are not asserted here.

## 8. Reference

Sheng Chen, Qingshan Wang, and Qi Wang. **Sign4DAvatar: A Priori Decoder-Enhanced Transformer with Pose Smooth Filter for 4D Sign Avatar Recovery.** IEEE Transactions on Multimedia, 2026. [DOI: 10.1109/TMM.2026.3724730](https://doi.org/10.1109/TMM.2026.3724730).

Sign4DAvatar is cited for its annotation-refinement and temporal-filtering methodology. GFTVQ-SAP uses the OSX-based pipeline illustrated above and the motion representation specified in Section 3 of this document.
