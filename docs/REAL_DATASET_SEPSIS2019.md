# Real Clinical Dataset — Sepsis 2019

**Dataset structure, provenance, preparation, preprocessing, and integration with embedding-based clustering and cluster-aware RAG**

> **Scope.** This document describes the *real-world ICU extension* of the MSc thesis, using the **PhysioNet/Computing in Cardiology Challenge 2019** public training cohort. It does **not** describe the GPT-4-generated, 149-record synthetic hypertension dataset used in the two earlier published papers. The real Sepsis experiment is a subsequent **thesis extension**, not an experiment reported in the original synthetic-cohort publications.
>
> **Reproducibility status.** Cohort statistics and methodological choices below are transcribed from the thesis's real-data methodology and experimental record. The original Sepsis preprocessing scripts and the complete processed Sepsis dataset were **not provided with this documentation request**; therefore, these are documented experimental procedures and reported results, **not a newly executed end-to-end validation**. Items requiring script-level verification are identified below.

## At a glance

| Attribute | Description |
|---|---|
| Official source | [PhysioNet/Computing in Cardiology Challenge 2019, v1.0.0](https://physionet.org/content/challenge-2019/1.0.0/) |
| Dataset DOI | [10.13026/v64v-d857](https://doi.org/10.13026/v64v-d857) |
| Data origin | De-identified, real ICU observations from **two hospital systems**, A and B |
| Public cohort | **20,336** patients from A + **20,000** from B = **40,336 patients** |
| Original storage | One pipe-separated `.psv` file per patient, arranged in hourly rows |
| Original variables | **40 clinical/context variables** (8 vital signs, 26 laboratory tests, 6 demographic/context fields), plus the original binary `SepsisLabel` |
| Processed thesis dataset | **1,552,210 patient-hour observations** across **40,336 unique patients** |
| Modeling unit | **One patient at one recorded ICU hour**; *not* one record per patient |
| Primary data task | Unsupervised characterization of physiological states followed by structured-evidence summarization |
| Clustering inputs | 40 original numeric clinical/context variables; IDs, class labels, and modified NEWS2 derivatives excluded |
| Key preprocessing | Chronological organization; modified NEWS2 risk-label construction; feature-wise median imputation; standardization; `float32` feature matrix |
| Evidence representation | Cluster Profiles (aggregate statistics) + Snippet Banks (faithful, human-readable structured observations) |
| Licensing | Original dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — preserve source attribution |

## 1. Origin and acquisition

The real-data experiments use the **publicly released training cohort**, not the sequestered challenge test cohort. Hospital system **A** contains 20,336 patients and hospital system **B** contains 20,000. The public dataset was assembled for the PhysioNet/Computing in Cardiology Challenge 2019, with a challenge-specific binary sepsis label based on Sepsis-3 criteria. The original dataset developers converted measurements into approximately hourly time windows before releasing the data.

**Authoritative data links:**

- [Official dataset landing page and citation](https://physionet.org/content/challenge-2019/1.0.0/)
- [Public training-data directory](https://physionet.org/content/challenge-2019/1.0.0/training/)
- [Challenge background and variable descriptions](https://archive.physionet.org/challenge/2019/)

Download the **official A and B training sets** from PhysioNet and retain the original `.psv` files unchanged. Their license permits reuse with attribution; downstream users must comply with the published license. Do not substitute different hospital cohorts or combine the hidden challenge test set with these training files.

The raw patient files have the conceptual structure:

```text
training/
  training_setA/
    p*.psv        # 20,336 patient files
  training_setB/
    p*.psv        # 20,000 patient files
```

**Each file** contains one patient's sequential ICU-hour rows, with 40 input variables and the original binary `SepsisLabel`. `NaN` denotes an unrecorded measurement, not a verified normal value. The official competition's label timing is designed for early prediction; the binary labels should not be reinterpreted as independently adjudicated diagnoses at every hour.

## 2. Structure and data dictionary

### 2.1 Unit of observation and record identity

The raw data are **longitudinal**. `ICULOS` is the ICU length-of-stay/hour index, while `patient_id` is an identifier added or retained by the processing workflow to link hourly observations to their source patient. `patient_id` must be unique across the *combined* A+B cohort; a source filename alone should not be assumed unique across hospitals without checking. Preserve original chronological order within each patient.

The thesis reports **no duplicate (`patient_id`, `ICULOS`) pairs** in the final processed table. Because rows are hourly observations, the same patient may contribute to multiple risk categories or K-Means clusters at different hours. Consequently, report **patient counts** and **patient-hour counts** separately.

### 2.2 Original 40 input variables

| Group | Count | Variables |
|---|---:|---|
| Vital signs | 8 | `HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`, `EtCO2` |
| Laboratory measurements | 26 | `BaseExcess`, `HCO3`, `FiO2`, `pH`, `PaCO2`, `SaO2`, `AST`, `BUN`, `Alkalinephos`, `Calcium`, `Chloride`, `Creatinine`, `Bilirubin_direct`, `Glucose`, `Lactate`, `Magnesium`, `Phosphate`, `Potassium`, `Bilirubin_total`, `TroponinI`, `Hct`, `Hgb`, `PTT`, `WBC`, `Fibrinogen`, `Platelets` |
| Demographics / care context | 6 | `Age`, `Gender`, `Unit1`, `Unit2`, `HospAdmTime`, `ICULOS` |
| Original outcome (not an input feature for clustering) | 1 | `SepsisLabel` — the challenge's original binary target |

These 40 original input fields are numeric in the processed feature matrix, including numerically represented demographic/context fields. The official PhysioNet documentation is the authoritative reference for units, ranges, and original variable definitions. In particular, `Gender` and `Unit1`/`Unit2` are coded variables; do not treat their numerical codes as continuous physiological quantities when interpreting model outputs.

### 2.3 Additional fields created or retained during processing

| Field | Meaning | Used as clustering input? |
|---|---|---|
| `patient_id` | Stable patient identity across hourly records | **No** |
| `OriginalSepsisLabel` | Preserved original **binary** challenge label | **No** |
| `SepsisLabel` | Thesis-specific **four-class** risk/sepsis label (0–3) | **No** |
| `SepsisLabel_name` | Human-readable category name, when present | **No** |
| Modified NEWS2 score/component variables | Derived risk-characterization features | **No** |
| Row indexes and clustering/processing metadata | Traceability and experimental outputs | **No** |
| K-Means cluster assignment | Computed from clinical features and subsequently attached | **Not an input** |

**Naming warning:** The original source's `SepsisLabel` is **binary**. In the processed thesis table, `OriginalSepsisLabel` retains that binary source value, while `SepsisLabel` denotes the **engineered four-class** label. These must not be conflated.

## 3. What was prepared before modeling?

The following stages describe the procedure documented in the thesis, including the specific difference between handling missing data for risk scoring and handling missing data for clustering.

```mermaid
flowchart TD
    A[Public PhysioNet 2019 training set A and B] --> B[Organize hourly records; retain patient identity and time order]
    B --> C[Preserve original binary sepsis labels]
    C --> D[Construct modified NEWS2 risk characterization]
    D --> E[Four-class post-hoc risk/sepsis label]
    C --> F[Select the original 40 clinical/context variables]
    D -. Exclude modified NEWS2 derivatives .-> F
    E -. Exclude outcome labels .-> F
    F --> G[Median-impute missing feature values]
    G --> H[StandardScaler; float32 feature matrix]
    H --> I[Dimensionality reduction and four-cluster K-Means]
    I --> J[Reattach original records, labels and patient IDs for interpretation]
    J --> K[Cluster Profiles: aggregate evidence]
    J --> L[Snippet Banks: structured records serialized as text]
    K --> M[Evidence-grounded cluster-level summaries]
    L --> M
```

### Step 1 — Organize both source cohorts

- Retain the data from **both** publicly available hospital systems A and B.
- Keep each patient's consecutive `ICULOS` measurements in chronological order; represent each hourly row as one observation.
- Preserve a source-to-patient mapping or an equivalent collision-free `patient_id` for traceability.
- Keep original measurements and missingness information rather than replacing blank laboratory entries with zero.
- Verify that the final combined table does not contain duplicate patient-hour keys.

**Provenance note:** The thesis records the final cohort size and duplicate-key check, but the precise raw `.psv` ingestion, file-to-ID mapping and concatenation code has not been supplied here. Therefore, the steps above describe required structure and observed outcomes, not a claim that a particular uninspected parsing implementation was used.

### Step 2 — Preserve the binary sepsis outcome

Copy the challenge's source binary label into `OriginalSepsisLabel`. Its positive observations take precedence over the subsequent non-sepsis risk-score classification. The original binary target is used only for evaluation/interpretation, not as a clustering predictor.

### Step 3 — Derive a **modified** NEWS2-based risk score

The original binary sepsis label is insufficient for the four-level risk characterization used in the thesis. For **non-sepsis observations**, a modified early-warning score was assembled from:

- Respiratory rate (`Resp`), oxygen saturation (`O2Sat`), systolic blood pressure (`SBP`), heart rate (`HR`), and temperature (`Temp`), using NEWS2-style component scoring ranges.
- **Consciousness:** assigned **0**, because a direct mental-status variable is absent.
- **Supplemental-oxygen proxy:** inferred from `FiO2`: values **greater than 0.21** when stored as fractions, or **greater than 21** when stored as percentages, receive the oxygen-support component score.

To calculate the modified score, missing input measurements are **forward-filled within the same patient**, respecting time order; **no backward filling** is applied. Any score components still unavailable after forward filling receive **zero points**. This is an experimental approximation and can underestimate risk when data are sparse. Crucially, these forward-filled values **do not overwrite** the original clinical measurements in the final data table.

The engineered four-level label is:

| Processed `SepsisLabel` | Rule | Interpretation |
|---:|---|---|
| **0** | Original binary label = 0, modified score **0–4** | Low-risk non-sepsis |
| **1** | Original binary label = 0, modified score **5–6** | Moderate-risk non-sepsis |
| **2** | Original binary label = 0, modified score **≥7** | High-risk non-sepsis |
| **3** | Original binary label = **1**, regardless of modified score | Sepsis-labelled observation |

**Important:** This is **not the complete official NEWS2 score** and classes 0–2 are **engineered research labels**, not independently validated clinical diagnoses. They are for downstream description, not for training the unsupervised embedding/clustering model.

### Step 4 — Construct a leakage-resistant clustering feature matrix

Use **only the 40 original numerical clinical/context variables** listed in §2.2. Explicitly exclude:

- `SepsisLabel`, `OriginalSepsisLabel`, `SepsisLabel_name`;
- `patient_id`, the row index and other processing/cluster metadata;
- all original or modified NEWS2 score and component variables generated for risk characterization.

These exclusions prevent the engineered outcome, or the score used to define it, from mechanically determining the supposedly unsupervised clusters. The original label and patient ID are **reattached only afterward** for interpretation and traceability.

### Step 5 — Handle missing values for clustering

The clinical matrix is sparse, especially in laboratory measurements. The documented clustering preparation uses **column-wise median imputation** of the 40 feature variables, yielding a complete numeric matrix suitable for distance-based algorithms.

This is **distinct** from the forward fill in Step 3:

| Purpose | Missing-data treatment | Scope |
|---|---|---|
| Modified NEWS2 label computation | Patient-specific **forward fill**, then zero points for unavailable **score components** | Temporary scoring inputs only |
| Embedding / K-Means input matrix | **Feature-wise median imputation** | The 40-variable clustering matrix |
| Human-readable patient-hour evidence | Preserve missingness explicitly as `missing` | Structured-to-text Snippet Bank |

The thesis does not document a separately held-out train/test split for this unsupervised discovery experiment. If the pipeline is subsequently adapted to supervised prediction or external validation, median/scaler parameters must be fitted **only on the designated training patients**, never on held-out patients.

### Step 6 — Standardize numerical features

Apply `sklearn.preprocessing.StandardScaler` to the median-imputed matrix, centering each feature and scaling by its fitted standard deviation. Convert the resulting feature matrix to **32-bit floating-point (`float32`)** for embedding and clustering.

This limits the dominance of large-magnitude measurements in Euclidean-distance calculations. Standardization does **not** remove clinical missingness from the stored original records; it creates a separate computational representation.

### Step 7 — Dimensionality reduction and clustering

The final real-data downstream experiments use **four K-Means clusters (`k=4`)** for each of three selected representations:

| Representation | Retained embedding dimensions | Clusterer |
|---|---:|---|
| t-SNE | 3 | K-Means, **4 clusters** |
| UMAP | 24 | K-Means, **4 clusters** |
| PSO-assisted t-SNE | 3 | K-Means, **4 clusters** |

The thesis records a **random seed of 42** for the final real-data clustering workflow and **`n_init=20`** for repeated K-Means initialization. These selected configurations are experimental choices, not inherent dataset properties or universal optima.

**Interpretation:** Each row is a patient-hour. An individual patient's measurements can occupy different discovered clusters at different hours. Do not treat clusters as permanent diagnoses or mutually exclusive patient-level populations.

### Step 8 — Reattach data for interpretation (not for training)

After assignment, join cluster labels back to the matching original patient-hour observations and compute descriptive statistics, including four-class risk composition and original sepsis-label prevalence. Cluster identifiers are arbitrary; interpretation comes from the clinical measurements, missingness and post-hoc class distributions.

## 4. Cohort and quality-control checks

### 4.1 Reported processed-cohort statistics

| Quantity | Reported value |
|---|---:|
| Patients | **40,336** |
| Patient-hour observations | **1,552,210** |
| Mean / median observations per patient | **38.48 / 38** |
| Interquartile range of observations per patient | **24–47** |
| Minimum / maximum observations per patient | **8 / 336** |
| Mean / median age (years) | **61.64 / 63.11** |
| Unique patients ever positive for original sepsis label | **2,932** (**7.27%**) |
| Patient-hours positive for original sepsis label | **27,916** (**1.80%**) |
| Duplicate (`patient_id`, `ICULOS`) keys | **0**, according to the thesis |

### 4.2 Four-class distribution (at the **patient-hour** level)

| Class | Observations | Percentage reported in thesis |
|---|---:|---:|
| 0 — Low-risk non-sepsis | 1,165,311 | 75.07% |
| 1 — Moderate-risk non-sepsis | 246,715 | 15.89% |
| 2 — High-risk non-sepsis | 112,268 | 7.23% |
| 3 — Sepsis | 27,916 | 1.80% |
| **Total** | **1,552,210** | **100.00%** (rounded) |

These are **observation counts**, not counts of distinct people. The thesis reports **28,197 patients** appearing in more than one observation-level risk group during their ICU stay; do not sum the number of unique patients in each group to obtain the overall cohort size.

### 4.3 Representative missingness **before clustering imputation**

| Variable | Missing |
|---|---:|
| `HR` | 9.88% |
| `O2Sat` | 13.06% |
| `SBP` | 14.58% |
| `Resp` | 15.35% |
| `DBP` | 31.35% |
| `Temp` | 66.16% |
| `Glucose` | 82.89% |
| `BUN` | 93.13% |
| `WBC` | 93.59% |
| `Creatinine` | 93.90% |
| `Platelets` | 94.06% |
| `Lactate` | 97.33% |
| `Bilirubin_direct` | 99.81% |

These percentages were reported for the thesis's processed patient-hour table **before clustering imputation**. In particular, an unmeasured laboratory test must not be interpreted as a clinically normal result. A near-empty laboratory variable can produce an apparently complete computational feature after imputation, but this does **not** restore its absent clinical information.

### 4.4 Recommended checks when rerunning the original preparation code

1. Confirm **40,336 distinct source patients** and distinguish set A from set B during ID construction.
2. Confirm **1,552,210 patient-hours**, hourly order, no duplicate (`patient_id`, `ICULOS`) keys and preserved original binary labels.
3. Record source-file inventory, code revision, data version, package versions, and any exclusions or failed reads.
4. Verify missingness on the **pre-imputation** table and compare with §4.3.
5. Verify the four-class counts in §4.2; confirm sepsis-positive hours were not reassigned by the risk score.
6. Confirm the clustering matrix has **40 columns**, contains **no** identifiers or outcome/NEWS2-derived columns, and has no remaining missing values after median imputation.
7. Record feature order, imputer/scaler parameters, random seeds, embedding configurations, K-Means labels, and exact output files.
8. Treat numerical differences between new runs and preserved outputs as findings to document—not as reasons to silently alter preprocessing until historical scores match.

## 5. From structured measurements to RAG-ready text

The real Sepsis data do **not** contain the narrative clinical reports present in the earlier synthetic hypertension cohort. The real-data thesis extension therefore performs **structured-to-text evidence construction**, *not* summarization of pre-existing physician notes.

### 5.1 Cluster Profiles (`[CP]`)

For each embedding method and cluster, the system summarizes the assigned **patient-hour observations** into a Cluster Profile. As documented in the thesis, its fields cover cluster size, distinct-patient count, original sepsis prevalence, four-class label composition, descriptive measurement statistics (mean, median, standard deviation and range), missingness, abnormality indicators, and variables that most distinguish a cluster from the overall cohort.

The real-data retrieval configuration retains up to **70 profile fields**. The Cluster Profile is **always included** in the prompt as `[CP]`, independently of the retrieval similarity score. It chiefly supports claims about **cluster-level** trends.

### 5.2 Snippet Banks (`[S1]`, `[S2]`, …)

Source patient-hour records are serialized into concise key–value text rather than converted into fictional histories. Examples of retained field types are age, coded gender, `ICULOS`, vital signs, blood gases, laboratory results and blood counts. **Missing** source values are written as `missing`.

The recorded construction configuration is:

| Parameter | Real-data configuration |
|---|---|
| Candidate observations considered for each cluster | At most **5,000** sampled rows |
| Final snippet-bank size per cluster | **80** candidate snippets |
| Structured fields per snippet | At most **22** |
| Candidate-selection strategy | Mix of near-center examples, higher-risk observations, cluster-specific abnormalities and deterministic random fill |
| Sampling seed | **42** |
| Snippets retrieved per generated summary | **Top 8** |
| Dense retriever | `sentence-transformers/all-MiniLM-L6-v2` |
| Lexical retriever | TF–IDF |
| Hybrid interpolation weight | **α = 0.25** (25% normalized lexical + 75% normalized dense score) |

**Parameter provenance:** `α = 0.25` was **transferred from the synthetic experiments**, not established as a Sepsis-specific optimum. The exact raw-record scoring/tie-breaking mechanics of the candidate-selection implementation should be confirmed against the original RAG preprocessing script before claiming fully deterministic byte-identical evidence regeneration.

### 5.3 Evidence use during summary generation

The downstream system receives the **Cluster Profile** plus the **eight highest-ranked snippets** and requests a citation-grounded cluster-level description. The real-data thesis used `meta-llama/Llama-3.1-8B-Instruct` for local generation. The generated descriptions are summaries of **statistical physiological patterns in structured ICU records**; they do not reconstruct medical narratives and are not patient diagnoses.

## 6. Reproduction guide and expected artifacts

### Obtain the source data

1. Access the [official PhysioNet 2019 v1.0.0 training dataset](https://physionet.org/content/challenge-2019/1.0.0/training/).
2. Obtain **both** training sets, A and B, and preserve the original `.psv` files with the relevant license and source citation.
3. Run the **actual archived Sepsis preparation scripts** used for the thesis, once provided in this repository. Do not substitute the 149-patient synthetic dataset or Paper 1's seven-feature `StandardScaler` script.
4. Validate the resulting processed records and derived fields against §4, then use the recorded clustering and RAG configurations.

**Important reproducibility boundary:** An executable *end-to-end* source-download → label construction → imputation → embeddings → evidence-generation command is **not provided here**, because the precise original Sepsis preprocessing code and output filenames have not yet been supplied for review. It would be misleading to invent a `python preprocess_sepsis.py` command or assert an exact file-level reproduction without running that code. Once those scripts are added, this section should be updated with real command lines, file paths, environment versions, data hashes, and validation logs.

### Suggested organization of a future Sepsis-specific repository directory

The following is a **recommended layout**, not a claim about the current GitHub tree:

```text
real-data-sepsis2019/
  README.md                     # This guide (or link to docs/REAL_DATASET_SEPSIS2019.md)
  scripts/                      # Actual, reviewed preprocessing and execution scripts
  configs/                      # Saved settings, feature list, random seeds, model IDs
  results/                      # Small reproducibility checks, cluster/evidence metrics
  data/                         # Prefer documented download instructions to bulky copies
    README.md                   # Source link, version, expected schema, privacy/license
```

Keep real-data artifacts separate from the repository's `1-clustering-llm-baseline/` and `2-cluster-aware-rag/` synthetic-cohort research directories. If processed data are redistributed, include appropriate attribution, a provenance statement and the relevant license information.

## 7. Known limitations and responsible interpretation

- **Missing-not-at-random measurements.** Laboratory tests are often ordered selectively; median imputation may obscure informative missingness and distort some cluster geometries.
- **Non-independent observations.** Thousands of rows may represent repeated measurements from the same person; patient-hours are not independent patients.
- **Engineered categories.** Modified NEWS2 is approximate, uses an `FiO2` proxy and no measured consciousness component, and assigns zero points where scoring inputs remain unavailable.
- **Outcomes kept out of clustering.** Sepsis-derived categories are post-hoc descriptions, not labels supplied to the unsupervised algorithms.
- **Structured-to-text scope.** Snippets serialize numeric ICU values; the experiment does not validate summarization of real free-text medical notes.
- **Limited generalizability.** The public cohort covers two hospital systems, not all care environments; no clinical deployment or prospective validation is established.
- **Reproducibility versus reported results.** This README documents the thesis's recorded processing decisions and cohort checks. It does not replace the missing original preprocessing scripts or an independently executed rerun.

## 8. Citation and attribution

**Primary dataset**

> Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Moody, B., Westover, M. B., Sharma, A., Nemati, S., & Clifford, G. D. (2019). *Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019* (version 1.0.0). PhysioNet. https://doi.org/10.13026/v64v-d857

**Challenge methodological publication**

> Reyna, M. A., et al. *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge*. *Critical Care Medicine*, 48(2), 210–217. https://doi.org/10.1097/CCM.0000000000004145

**Thesis provenance**

> Kiarash Torabizadeh, MSc thesis, **Chapter 3: Data and Experimental Setup**, especially the sections *Real Clinical Dataset: Sepsis 2019* and *Implementation Details*; subsequent real-data experiment sections and reproducibility appendix. This document was prepared against the thesis source `Thesis_V2.3_acknowledgments_updated.tex` available to the researcher during documentation.

The Sepsis 2019 dataset is publicly released under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. When redistributing data or derivative files, maintain the required attribution and indicate modifications. See the official PhysioNet landing page for the authoritative license and version information.

---

**Documentation verification status:** The cohort size, feature groups, labels, missingness table, model-input preparation, and real-data evidence settings are supported by the thesis. The detailed loading/ID assignment rules, exact NEWS2 component boundaries, feature-wise imputation/scaling code, snippet-selection tie-breaking, and published output hashes remain **pending inspection of the actual Sepsis preparation and execution scripts**. No other real clinical dataset is documented in the currently reviewed thesis materials.
