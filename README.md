# EduGuard AI

Explainable, human-in-the-loop decision support for identifying students who may benefit from early support. EduGuard provides two honest prediction stages, local factor explanations, non-punitive intervention suggestions, CSV cohort analysis, and a FastAPI/UI deployment that is designed to run within 512 MB.

> **Important:** Predictions are estimates, not diagnoses or final decisions. They must never be used to punish students or automatically restrict opportunities.

## 1. Problem statement and objectives

Student attrition is costly for learners and institutions, but an opaque risk score can create more harm than value. EduGuard aims to:

- estimate `Dropout`, `Enrolled`, and `Graduate` probabilities using only information genuinely available at the selected stage;
- surface local, model-agnostic explanations by changing one input at a time to its training-set reference value;
- suggest voluntary financial, academic, workload, or advisory support only when a relevant actionable factor is present;
- support individual and bounded batch workflows;
- exclude protected/sensitive attributes from every prediction while retaining them only for offline fairness auditing.

The system supports professional judgement; it does not replace it.

## 2. Dataset, source, licence, and citation

The project uses UCI Machine Learning Repository dataset **697, “Predict Students' Dropout and Academic Success”**. It contains 4,424 records, 36 input columns, and the three-class target `Dropout`, `Enrolled`, or `Graduate`.

- Source: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- Direct data endpoint: https://archive.ics.uci.edu/static/public/697/data.csv
- Licence: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
- DOI: https://doi.org/10.24432/C5MC89

Required attribution:

> Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89

`training/download_data.py` validates row count, feature count, target classes, and writes a SHA-256 manifest to `data/raw/uci_697_manifest.json`.

## 3. Two honest prediction stages

EduGuard deliberately trains two separate models:

1. **At enrolment (`enrolment`)** uses pre-enrolment and enrolment-time information only. Every first- and second-semester outcome is excluded.
2. **After first semester (`first_semester`)** adds first-semester curricular outcomes but excludes every second-semester outcome.

This prevents temporal leakage: an enrolment-time estimate cannot “know” first-semester results, and a first-semester estimate cannot “know” second-semester results. `Gender`, `Nacionality` (source spelling), `Marital status`, and `Age at enrollment` are excluded from both feature sets.

## 4. Data preparation and model methodology

Training uses a fixed random seed (`42`) and one stratified 80/20 train/test split shared by both stages. Within the training partition, three candidates are compared on a stratified validation split:

- class-balanced logistic regression;
- class-balanced random forest;
- class-balanced histogram gradient boosting.

The candidate with the highest validation macro-F1 is selected. It is refit on the full training partition with five-fold sigmoid probability calibration. The untouched test partition is evaluated once. Numeric preprocessing, median imputation, and the classifier are serialized together so training and serving transformations cannot diverge.

Each bundle declares its stage, ordered features, class labels, training medians, test metrics, dataset hash, scikit-learn version, and sensitive-feature exclusions. Runtime loading rejects a wrong-stage bundle, malformed class contract, or any bundle that requests a prohibited sensitive input.

## 5. Evaluation and reproducibility

`training/train_models.py` records accuracy, balanced accuracy, macro/weighted F1, dropout recall, multiclass one-vs-rest ROC AUC, log loss, multiclass Brier score, ten-bin expected calibration error, per-class metrics, and confusion matrices. It also writes permutation importance and fairness audit results.

The following untouched-test results were produced locally from the reproducible seed-42 split (885 test records):

- **Enrolment model — calibrated Random Forest:** accuracy `0.605`, balanced accuracy `0.499`, macro-F1 `0.494`, weighted-F1 `0.575`, dropout recall `0.563`, multiclass ROC-AUC `0.743`, log loss `0.852`, and 10-bin calibration error `0.036`.
- **First-semester model — calibrated Random Forest:** accuracy `0.734`, balanced accuracy `0.663`, macro-F1 `0.668`, weighted-F1 `0.730`, dropout recall `0.697`, multiclass ROC-AUC `0.857`, log loss `0.656`, and 10-bin calibration error `0.059`.

The enrolment model is intentionally less accurate because it cannot use future academic performance. Its low `Enrolled` recall (`0.132`) is an important limitation, not a result to hide. The first-semester model improves `Enrolled` recall to `0.421`. Full-precision metrics, per-class results, candidate comparisons, fairness results, and confusion matrices are in `models/metrics.json`.

Generated artifacts:

- `models/enrolment_model.joblib`
- `models/semester1_model.joblib`
- `models/metrics.json`
- `models/reference_values.json`
- `models/figures/*_confusion_matrix.png`
- `models/figures/*_calibration.png`
- `models/figures/*_permutation_importance.png`

## 6. Explainability and interventions

For each submitted record, the explanation service replaces one feature at a time with its training median and recomputes dropout probability. The signed difference is reported as a local risk or protective factor. This is easy to audit and model-agnostic, but it is not causal: correlated features and unrealistic one-feature substitutions can affect interpretation.

Interventions are deterministic support rules, not model outputs. Examples include voluntary financial-guidance referrals for fee/debt signals and tutoring or workload check-ins for curricular signals. Suggestions intentionally avoid punitive actions and are limited to the strongest applicable local factors.

## 7. Ethics, fairness, privacy, and limitations

- **Sensitive-feature exclusion:** gender, nationality, marital status, and age are rejected by the API and rejected if found in a model bundle. Batch uploads silently exclude those columns and report which were ignored.
- **Fairness audit:** gender and age bands are retained only outside the feature matrix to compare subgroup sample size, dropout recall, false-negative rate, and mean dropout probability.
- **Measured findings:** first-semester dropout recall was similar for women (`0.698`) and men (`0.697`), although the mean-probability calibration gap differed (`+0.026` and `-0.064`). Recall varied more by age band: `0.561` for age 20 or below, `0.708` for ages 21–24, and `0.806` for age 25+. These gaps require monitoring and do not justify group-specific automated decisions.
- **Human oversight:** every response includes a disclaimer. Staff should verify data, consider context, discuss support with the student, and provide an appeal/correction path.
- **Privacy:** submit only data necessary for the assessment. Do not place student identifiers in logs or repository files. Apply institutional retention and access-control policies.
- **Limitations:** the source represents one higher-education context; subgroup sizes can be small; historic patterns may encode inequity; probabilities can drift; local perturbations are associations, not causes.

Before real use, complete a data-protection impact assessment, validate on the local population, set monitoring/retraining thresholds, review subgroup harms with affected stakeholders, and document accountable owners.

## 8. System architecture

```mermaid
flowchart LR
    U[Browser or API client] --> F[FastAPI routes]
    F --> V[Pydantic validation]
    V --> P[Stage-specific predictor]
    P --> E[Local perturbation explainer]
    E --> I[Rule-based interventions]
    P --> B[Bounded CSV aggregation]
    M[(Versioned joblib bundles)] --> P
    D[UCI 697 downloader] --> T[Leakage-safe training]
    T --> A[Metrics and fairness audit]
    T --> M
    F --> H[Health and model status]
```

The frontend is a static accessible UI served by the same process. The API loads each stage independently, reports degraded health if either model is unavailable, and returns HTTP 503 for predictions requiring a missing model.

## 9. Local setup, testing, and memory verification

Requirements: Python 3.11, network access for the UCI download, and optionally Docker Desktop.

On Windows PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\RUN_ME.ps1
```

The script creates `.venv`, installs pinned runtime/development dependencies, downloads and validates the data, trains both stages, compiles Python sources, runs the comprehensive pytest suite, measures resident memory against 512 MB, and—when Docker is available—builds and smoke-tests the container with a hard 512 MB limit.

To run the app after successful verification:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open http://localhost:8000 for the UI, http://localhost:8000/docs for OpenAPI, and http://localhost:8000/health for model readiness. Configuration is environment-backed; copy `.env.example` to `.env` if defaults need changing.

## 10. API, Docker, GHCR, and SnapDeploy

Individual request using the trained schema defaults:

```powershell
$Schema = Invoke-RestMethod "http://localhost:8000/api/v1/schema/enrolment"
$Features = @{}
$Schema.features | ForEach-Object { $Features[$_.name] = $_.default }
$Body = @{ stage = "enrolment"; features = $Features } | ConvertTo-Json -Depth 5
Invoke-RestMethod "http://localhost:8000/api/v1/predict" `
  -Method Post -ContentType "application/json" -Body $Body
```

Use `GET /api/v1/schema/enrolment` first: a prediction must contain exactly the feature names returned by the trained model. Every result includes the predicted-class confidence and model version. Batch CSVs may include an anonymous `record_id`, `student_id`, `anonymous_id`, or `id`; identifiers are returned in the report but never sent to the model. Batch request:

```bash
curl -X POST http://localhost:8000/api/v1/batch \
  -F "stage=first_semester" \
  -F "file=@students.csv"
```

Other routes are `GET /health`, `GET /api/v1/schema/{stage}`, and `GET /api/v1/model/metrics`.

Local container:

```powershell
docker build -t eduguard-ai .
docker run --rm --memory=512m --memory-swap=512m -p 8000:8000 eduguard-ai
```

The publish workflow lowercases the repository path before pushing to GHCR, so uppercase GitHub usernames are valid. It trains and memory-checks artifacts, publishes `ghcr.io/<lowercase-owner>/<lowercase-repository>`, then starts the published image under a 512 MB hard limit and checks `/health`.

SnapDeploy setup:

1. Push the finished repository to GitHub after `RUN_ME.ps1` passes, including both generated `.joblib` bundles and `models/metrics.json`.
2. In SnapDeploy, create a service from that repository and select Dockerfile deployment.
3. Set the service/container port to `8000`; set health check path to `/health`.
4. Set memory to at least and preferably exactly `512 MB`. No secret is required for the public UCI data.
5. If SnapDeploy supplies a `PORT` variable, the container uses it automatically.
6. Deploy, confirm `/health` reports `healthy` with two available models, then test one request from `/docs`.

Alternatively deploy the GHCR image emitted by the workflow. If the package is private, configure SnapDeploy with a read-only GHCR credential.

## 11. Repository structure, deliverables, and links

- `app/`: API, schemas, predictor, explanations, interventions, batch processing, metadata, and UI.
- `training/`: reproducible download, training/evaluation, and fairness audit.
- `tests/`: config, loading, schema, prediction, explanation, interventions, batch, routes, missing-model, sensitive-feature, and serialization-parity tests.
- `scripts/measure_memory.py`: cross-platform resident-memory gate.
- `.github/workflows/`: pytest CI and lowercase-safe GHCR publication/smoke test.
- `Dockerfile`: non-root, single-process, thread-capped image for constrained hosting.

Final submission links (replace placeholders after deployment):

- GitHub repository: **https://github.com/rojeeme/eduguard-ai**
- Live SnapDeploy application: **https://eduguard-ai-1f224.containers.snapdeploy.app/**
- Published GHCR image: **`ghcr.io/rojeeme/eduguard-ai:latest`**

Project source code is MIT licensed (`LICENSE`). The UCI dataset remains separately licensed under CC BY 4.0 and requires the attribution in section 2.
