# Foundation Models for digital pathology at your fingertips

In most computer vision fields, the challenge lies in algorithm development, and accessing images is straightforward. But in computational pathology, data scientists face unique hurdles. Simple tasks like storing, manipulating and loading images can be a time sink and source of frustration.

The challenges in computational pathology are many. Scanner vendors use proprietary file formats. Loading whole slide image (WSI) files from multiple vendors requires various code packages that are not well maintained. WSI files are storage intensive, holding gigabytes of data per file. Processing high magnification WSI files for downstream deep learning workflows requires cropping WSI files into many smaller images, turning a single WSI file into sometimes thousands of individual data products to track and maintain. Only after overcoming these hurdles and more can a data scientist start to build a model for the important task at hand– whether that’s detecting a specific biomarker, identifying mitoses, classifying a tumor type or any other of countless uses for AI in pathology.

However, with Proscia’s innovative Concentriq® Embeddings, these challenges are becoming relics of the past. AI development has recently pivoted from developing one-off models specifically tailored to specific tasks towards developing universal feature extractors, known as "foundation models", that learn representations from vast amounts of unlabeled data. With the success of language foundation models that power applications like ChatGPT, computer vision has followed suit with models like DINO and ConvNext, recognizing the immense potential of foundation models for accelerating downstream task-specific development. Now, the state of the art approach to many computer vision tasks in medical image analysis is to start by computing embeddings from images using a foundation model. Concentriq® Embeddings is now the first step in any computational pathology endeavor, leveraging vision foundation models to extract vital visual features from histopathology scans, turning cumbersome image files into standardized, lightweight feature vectors known as embeddings. Concentriq® Embeddings not only simplifies the process but also accelerates the development workflow in digital histopathology.

With Concentriq® Embeddings, Proscia is putting the power of foundation model embedding at developers’ fingertips to accelerate the digital histopathology image analysis workflow.

## Transforming Pathology with Concentriq® Embeddings

Proscia is proud to announce Concentriq® Embeddings, a seamless extension of our Concentriq® LS platform. This tool is designed specifically for pharmaceutical companies, biotech companies, CROs, and academic research organizations to foster image-based research without the traditional barriers.
Concentriq® Embeddings is a backend service that provides foundation model embeddings from any slide in Concentriq® LS. The service extracts rich visual features at any magnification, promptly providing access to the visual information in the slide, at a greatly compressed memory footprint.

Through Concentriq® Embeddings, developers can access some of the most widely used foundation models, and Proscia plans to continue adding to the list of supported foundation models. Instead of wading through the ever-growing and dense literature attempting to crown a “best” foundation model for pathology, Concentriq® Embeddings allows researchers to easily try out many feature extractors on a downstream task, and future-proofs for the inevitably better foundation models of tomorrow.

Currently supported foundation models include (this list may lag behind what's actually enabled for your deployment — call `ClientWrapper.list_models()` for the authoritative, licensing-aware list):

- DinoV2
  - Model Tag: `facebook/dinov2-base`
  - Patch Size: 224
  - Embedding Dimension: 768
  - License: [Apache-2.0](https://choosealicense.com/licenses/apache-2.0/)
  - [🤗 HuggingFace page](https://huggingface.co/facebook/dinov2-base)
  - [Paper](https://arxiv.org/abs/2304.07193)
- PLIP
  - Model Tag: `vinid/plip`
  - Patch Size: 224
  - Embedding Dimension: 512
  - License: [MIT](https://choosealicense.com/licenses/mit/)
  - [🤗 HuggingFace page](https://huggingface.co/vinid/plip)
  - [Paper](https://www.nature.com/articles/s41591-023-02504-3)
- ConvNext
  - Model Tag: `facebook/convnext-base-384-22k-1k`
  - Patch Size: 384
  - Embedding Dimension: 1024
  - License: [Apache-2.0](https://choosealicense.com/licenses/apache-2.0/)
  - [🤗 HuggingFace page](https://huggingface.co/facebook/convnext-base-384-22k-1k)
  - [Paper](https://arxiv.org/abs/2201.03545)
- CTransPath
  - Model Tag: `1aurent/swin_tiny_patch4_window7_224.CTransPath`
  - Patch Size: 224
  - Embedding Dimension: 768
  - License: [GNU GPLv3](https://choosealicense.com/licenses/gpl-3.0/)
  - [🤗 HuggingFace page](https://huggingface.co/1aurent/swin_tiny_patch4_window7_224.CTransPath)
  - [Paper](https://www.sciencedirect.com/science/article/pii/S1361841522002043)
- H-optimus-0
  - Model Tag: `bioptimus/H-optimus-0`
  - Patch Size: 224
  - Embedding Dimension: 1536
  - License: [Apache-2.0](https://choosealicense.com/licenses/apache-2.0/)
  - [🤗 HuggingFace page](https://huggingface.co/bioptimus/H-optimus-0)
  - [Paper](https://github.com/bioptimus/releases/tree/main/models/h-optimus/v0)
- H-optimus-1
  - Model Tag: `bioptimus/H-optimus-1`
  - Patch Size: 224
  - Embedding Dimension: 1536
  - License: Licensed add-on — enablement is deployment-specific; use `list_models()` to check availability and licensing notes for your deployment
- Virchow
  - Model Tag: `paige-ai/Virchow`
  - Patch Size: 224
  - Embedding Dimension: 2560
  - License: [Apache-2.0](https://choosealicense.com/licenses/apache-2.0/)
  - [🤗 HuggingFace page](https://huggingface.co/paige-ai/Virchow)
  - [Paper](https://arxiv.org/abs/2309.07778)

## Computational pathology development finally has a straightforward workflow

Concentriq® Embeddings revolutionizes the AI development process for everything from selecting WSIs to extracting features from them, making algorithm development more straightforward than ever.

_Before:_

> Data scientists juggled countless non-standardized WSI file formats and struggled with often poorly-maintained code packages for accessing whole slide image (WSI) files.

_Now with Concentriq® Embeddings:_

Forget about OpenSlide, proprietary SDKs from scanner vendors, and OpenPhi. Concentriq® LS and Concentriq® Embeddings are all you need for your AI development.

---

_Before:_

> Training models for pathology images required downloading large WSI files and extensive storage capacity since each file often exceeds several gigabytes. This often produced more data than could be accommodated by a standard laptop hard drive. Furthermore, downloading such substantial amounts of data on a typical internet connection could take several hours or even days, significantly slowing down the research workflow and delaying critical advancements without costly specialty infrastructure.

_Now with Concentriq® Embeddings:_

Rather than managing slides that consume gigabytes of memory, data scientists and researchers now interact with lightweight feature representations that occupy just a few megabytes. For a concrete example: an RGB WSI crop of 512 pixels on each side contains 512x512x3= 786,432 unsigned 8-bit integers, or 786,432 bytes. In contrast, a Vision Transformer (ViT) feature vector (embedding) of this crop contains 768 floats at 4 bytes apiece, for 3,072 bytes. The feature vector is a compressed representation of the image, with a compression rate of 256! **This means a 1 Gb WSI becomes less than 4 Mb.**

---

_Before:_

> Preparing high magnification WSI files for downstream deep learning workflows involved cropping WSI files into many smaller images, turning a single WSI file into sometimes thousands of individual data products to track and maintain.

_Now with Concentriq® Embeddings:_

Data bookkeeping is greatly simplified. Concentriq® Embeddings tiles each slide and returns a single safetensor file per slide containing the embeddings. Even though the slide’s visual information is contained in a single convenient file, Concentriq® Embeddings provides an interface for loading feature vectors from individual crops into memory.

## This is how simple model development can be.

Discover the efficiency of the Concentriq® Embeddings workflow.

```python
from proscia_ai_tools.client import ClientWrapper as Client

ce_api_client = Client(url=endpoint, email=email, password=pwd)
ticket_id = ce_api_client.embed_repos(ids=[1234], model="bioptimus/H-optimus-0", mpp=1)
embeddings = ce_api_client.get_embeddings(ticket_id)
```

`mpp` is the resolution, in microns per pixel, at which slides are tiled. It must be equal to or larger than each slide's scanned resolution. Before submitting, `embed_images` and `embed_repos` estimate the job and raise `InvalidImagesError` if any image cannot be processed, so a job does not silently come back only partly done. Use `estimate_images` or `estimate_repos` to see the cost first.

`Client` supports three mutually-exclusive authentication methods:

```python
# Basic auth (email + password), exchanged internally for a JWT
ce_api_client = Client(url=endpoint, email=email, password=pwd)

# Pre-obtained JWT bearer token
ce_api_client = Client(url=endpoint, token=jwt_token)

# Concentriq API key
ce_api_client = Client(url=endpoint, api_key=api_key)
```

# Setup

## Quickstart

```bash
pip install git+https://github.com/Proscia/proscia-ai-tools.git
```

# Example notebooks

Each notebook in [`notebooks/`](notebooks) is self-contained and expects a `creds.yml`
alongside it holding your `url` and one authentication method.

| Notebook                                                                                             | What it shows                                                                                                                                                                                 |
| ---------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`mil-pdl1-h-optimus-1.ipynb`](notebooks/mil-pdl1-h-optimus-1.ipynb)                                 | End to end: tissue detection, H-optimus-1 embeddings over a cohort, an attention-based MIL classifier predicting PD-L1 status from H&E, and attention pushed back to Concentriq as an overlay |
| [`regions-of-interest.ipynb`](notebooks/regions-of-interest.ipynb)                                   | Selecting regions from a thumbnail and embedding only those                                                                                                                                   |
| [`annotation-based-regions-of-interest.ipynb`](notebooks/annotation-based-regions-of-interest.ipynb) | Driving region selection from existing Concentriq annotations                                                                                                                                 |
| [`segmentation.ipynb`](notebooks/segmentation.ipynb)                                                 | Training a tile classifier on embeddings and scoring it against ground-truth masks                                                                                                            |
| [`zero-shot-classification.ipynb`](notebooks/zero-shot-classification.ipynb)                         | Scoring tiles against PLIP text prompts, with no training                                                                                                                                     |
| [`clustering.ipynb`](notebooks/clustering.ipynb)                                                     | Unsupervised exploration of embedding space                                                                                                                                                   |
| [`annotations.ipynb`](notebooks/annotations.ipynb)                                                   | Writing masks back into Concentriq as annotations                                                                                                                                             |
