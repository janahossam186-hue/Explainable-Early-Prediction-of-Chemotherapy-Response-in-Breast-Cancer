# Explainable Early Prediction of Chemotherapy Response in Breast Cancer

Senior Project I (CSAI 490), New Giza University, 2026
**Team:** Jana ElMetwalli, Jana Hossam, Sara Ihab, Hussein Shaaban
**Advisor:** Dr. Laila Hesham

We aim to predict, about three weeks into chemotherapy given before surgery, whether a breast cancer patient will reach a **pathologic complete response (pCR)**. The inputs are two breast MRI scans, one before treatment (T0) and one early in treatment (T1), plus clinical data.

**Research question:** how much does early MRI add to what the clinical data already tells us?

> Research prototype for a university project. Not for clinical use.

## Current status

| Part | Status |
|---|---|
| DICOM to NIfTI conversion, T0 and T1 | Done, 942 patients |
| Exploratory data analysis | Done |
| Tumour mask checks | Done, 2 patients excluded |
| MRI preprocessing | Done, 940 patients |
| Clinical branch and clinical-only baseline | Done, test AUC 0.688 ± 0.029 |
| Clinical machine learning models and tuning | Done |
| MRI branch (habitats, Siamese 3D ResNet-18, temporal attention) | Designed, not in this repository yet |
| MRI and clinical fusion, Grad-CAM | Designed, not in this repository yet |
| Web interface | Design prototype, not in this repository |

All results below use **clinical data only**. There is no MRI model result yet.

## Repository contents

Run the notebooks in this order. They were written for Google Colab.

| # | Notebook | What it does |
|---|---|---|
| 1 | `ISPY2_T0T1_final.ipynb` | Converts the MRI scans and tumour masks to NIfTI, explores the data, chooses the MRI phases, runs the first mask check, and develops the preprocessing steps on one example patient |
| 2 | `ISPY2_conversion_v2_2.ipynb` | Re-checks the 22 patients set aside by notebook 1, then runs the final preprocessing on all 940 usable patients |
| 3 | `ISPY2_clinical_branch.ipynb` | Trains the clinical branch as a baseline, then tunes four machine learning models on the same folds |

## Data

- **Source:** I-SPY2 Imaging Cohort 1 on The Cancer Imaging Archive (TCIA): 985 patients from the I-SPY2 and ACRIN-6698 trials. Scans are downloaded through the NCI Imaging Data Commons.
- **Our cohort:** the 942 patients with MRI at both T0 and T1. 307 of them (32.6%) reached pCR.
- **Converted scans:** [walidk2006/ispy2-t0-t1-dce-nifti](https://huggingface.co/datasets/walidk2006/ispy2-t0-t1-dce-nifti) on Hugging Face (CC BY 4.0).

| Subtype | Patients | Reached pCR | pCR rate |
|---|---|---|---|
| HR+/HER2- | 367 | 63 | 17.2% |
| HR-/HER2- | 343 | 137 | 39.9% |
| HR+/HER2+ | 151 | 57 | 37.7% |
| HR-/HER2+ | 81 | 50 | 61.7% |
| **Total** | **942** | **307** | **32.6%** |

No patient scans are stored in this repository.

## Method

### 1. Conversion and mask checks

Each visit becomes one 4D MRI volume (`dce.nii.gz`) and a tumour mask on the same grid (`tumor_mask.nii.gz`). The MRI is built with highdicom, and the masks are read with dcmqi and placed on the MRI grid with NiBabel.

- **Tumour volume:** compared with the trial's published values where available. 366 of 384 T0 visits and 373 of 384 T1 visits match within 1% or 0.05 cc.
- **First mask check, all 1,882 visits with a tumour:** a visit is set aside if fewer than 60% of the voxels in its mask brighten by at least 70% after the contrast dye. This found 21 patients, and one more was added after looking at its mask.
- **Second mask check, those 22 patients (44 visits):** Cohen's kappa between our enhancement map and I-SPY's own marks, at the threshold that fits each visit best. A visit passes at 0.70 or higher and if its mask lies fully on the MRI grid. 42 visits passed, with kappa from 0.78 to 1.00 (median 0.97).
- **Excluded:** ISPY2-139771 (T1, kappa 0.29) and ISPY2-862244 (T1, kappa 0.21). Parts of their masks fall outside the MRI.

This leaves **940 patients, 306 with pCR**.

### 2. MRI preprocessing

1. **Same grid:** keep three phases (before the dye, about 2.5 minutes after, about 7.5 minutes after), turn every scan to the same orientation, and resample to 1.5 mm cubes.
2. **Brightness and maps:** scale T0 and T1 with one shared range, then compute percentage enhancement (PE) and signal enhancement ratio (SER).
3. **Solid mask:** join pieces less than 3 mm apart, fill holes, and remove pieces under 0.1 cc. The original mask is kept too.
4. **Crop:** cut a box around the tumour with a 10 mm border, at least 64 voxels (96 mm) per side. If the tumour is gone at T1, the box is centred on its T0 position.

Each visit is saved as five files: `image.nii.gz`, `pe.nii.gz`, `ser.nii.gz`, `mask_raw.nii.gz` and `mask_solid.nii.gz`. All 940 patients completed with no missing files.

### 3. Clinical branch

Inputs are HR, HER2, MammaPrint risk (MP), age, race and menopausal status. Race and menopausal status go through small embeddings, giving 9 numbers that a fully connected layer turns into a 512-number clinical token. To test it alone, we add a temporary output layer.

Evaluation uses 5 folds balanced by subtype and pCR. Age scaling is fitted on the training patients only, and each test fold is scored once.

### 4. Planned full model

The full model will divide each tumour into habitats from the PE and SER maps, encode T0 and T1 with a shared 3D ResNet-18, model the change between them with temporal attention, and fuse the result with the clinical token using self-attention. Grad-CAM heatmaps will show which regions influenced the prediction.

## Results: clinical data only

Mean ± standard deviation over 5 test folds. Chance level for AUPRC is 0.326.

| Model | Test AUC | Test AUPRC |
|---|---|---|
| Clinical branch (neural network) | 0.688 ± 0.029 | 0.510 ± 0.051 |
| Tuned model, chosen by validation score in each fold | 0.694 ± 0.022 | 0.500 ± 0.034 |

The tuned model comes from logistic regression, SVM, random forest and XGBoost, each tuned with PSO, GWO, ACO, ACO-PSO and PSO-GWO at 100 trials per optimizer. Default settings and random search were the controls.

- Tuning gained only 0.006 AUC over the clinical branch, which is smaller than the variation between folds.
- The highest average in the full comparison was XGBoost with GWO, at 0.697 ± 0.020.
- HER2, MammaPrint and HR were kept most often: in 119, 117 and 110 of 120 tuned runs.

These are the numbers the MRI model will have to beat.

## How to run

**You need:** a Google account for Colab and Drive, and a Hugging Face token saved as the Colab secret `HF_TOKEN`. The notebooks install the extra packages they need. The clinical spreadsheet downloads from TCIA by itself.

1. **Set the paths.** Change the Google Drive folders in the settings cells to your own.
2. **Notebook 1.** Put `ISPY2_T0T1_series_list.csv` in `MyDrive/ISPY2`. The conversion part uploads to Hugging Face, so set `HF_USERNAME` to your own account and use a write token. To reuse our converted scans instead, run the settings and setup cells, then continue from the **EDA** heading. The volume check also needs `Multi-feature-MRI-NACT-Data.xlsx` in the same folder. This notebook saves `pts.csv`, `vis.csv` and `set_aside_patients.csv`.
3. **Notebook 2.** Keep `TEST_ONLY = True`, so that nothing is uploaded. It reads the three files from notebook 1 and needs about 6 to 9 GB of free Drive space. If Colab disconnects during preprocessing, run it again and finished patients are skipped.
4. **Notebook 3.** Set `FOLDER` to a Drive folder that contains `pts.csv` from notebook 2. A CPU is enough. It creates `folds.csv`, and the MRI branch must use the same folds.

**Main libraries:** highdicom, pydicom, dcmqi, NiBabel, TorchIO, SimpleITK, SciPy, idc-index, PyTorch, scikit-learn, XGBoost, pandas, Matplotlib.

## Limitations

- Results so far use clinical data only and come from one cohort. There is no external validation yet.
- Published tumour volumes were available for only 384 of the 942 patients.
- The kappa check was run on the 22 set-aside patients, not on the whole cohort.

## Data citation

The I-SPY2 and ACRIN-6698 data are licensed CC BY 4.0. If you use them, cite:

- I-SPY2 collection, The Cancer Imaging Archive. https://doi.org/10.7937/TCIA.D8Z0-9T85
- ACRIN-6698 collection, The Cancer Imaging Archive. https://doi.org/10.7937/tcia.kk02-6d95
