# EviCarb — Carbon Evidence Intelligence Platform

EviCarb is a Python/Streamlit research prototype for reconciling transport-related carbon activity data across manufacturers, logistics providers, subcontractors and supporting documents. It combines an interactive dashboard with a separately runnable calculation engine, SQLite persistence, a data-backed supplier graph, constrained network optimization, feedback-trained review classification and semantic extraction of text-based PDFs.

> **Decision-support only.** EviCarb is not a carbon-accounting assurance tool, certification system, legal audit, or fraud detector. Bundled organizations, shipments, emission factors, source-reliability priors, verification costs and aggregate constraints are illustrative. A human must verify source documents and approve material corrections. Scanned PDFs require OCR and are not supported by the built-in text extraction.

## 1. Dashboard guide

### Overview
- Portfolio transport emissions estimate (kg CO₂e).
- Shipments flagged for review based on evidence disagreement.
- Model-derived confidence indicator and uncertainty exposure.
- Shipment-level emissions and confidence charts.
- Reconciliation queue.

### Reconcile
- Select a shipment and inspect each reported distance.
- Review source priors, robust weights, residuals, consensus and uncertainty interval.
- Add independently verified evidence with a reviewer note.
- Recalculate dependent values; corrections persist in SQLite.

### Supplier graph
- Builds a provenance graph from the loaded shipment records, evidence and subcontractor tiers.
- Shows manufacturers, logistics providers, subcontractors, shipments, evidence records and calculation nodes.
- Shared entities connect shipments and expose graph-derived dependencies.
- Graph-wide counterfactual analysis removes an evidence source type across the selected network and recalculates affected shipments.
- Graph-aware verification planning proposes shared audits across connected shipments and selects actions under a budget.
- **Global constrained supplier-network reconciliation:** user can add supplier aggregate constraints (e.g. a carrier's independently reported total distance across selected shipments). The solver jointly estimates all shipment distances, balancing individual evidence and aggregate constraints in one non-negative weighted least-squares problem.

### Evidence optimizer
- Ranks additional evidence requests by estimated uncertainty reduction and cost.
- Selects a cost-constrained combination using exact 0/1 knapsack optimization.
- Benefits and costs are heuristic defaults and must be calibrated against observed verification outcomes.

### Scenario lab
- Leave-one-source-out sensitivity scenarios.
- Adjustable distance, shipment mass and emission factor.
- Recalculates transport emissions and percentage change.

### Data & imports
- CSV and Excel import with schema validation.
- Text-based PDF parsing and semantic field extraction for shipment ID, supplier, manufacturer, distance, mass, emission factor and selected evidence values.
- Each extracted field includes page number and source snippet where available.
- Candidate values are shown for human review; required fields must be present and the user must approve before the record is imported.
- Import history and a downloadable CSV template.

PDF limitation: the semantic extractor uses labelled patterns/regular expressions over extracted page text. It is not an LLM-based document understanding system, does not authenticate documents, and cannot read image-only/scanned PDFs without an OCR layer. Ambiguous or missing fields must be entered manually and confirmed against the source document.

### Learning & audit
- Displays explainable pattern flags and stores human reviewer feedback.
- Trains a Random Forest review-prioritization classifier from matched supplier/pattern feedback events when at least 8 labelled examples and both classes (confirmed issue / not an issue) are available.
- Shows a small-sample stratified cross-validation F1 estimate when possible.
- Persists corrections, reviewer feedback, imports and audit events in SQLite.
- Exports reconciliation results.

ML limitation: this is a small supervised triage model, not an autonomous self-learning system. It retrains from the available labelled feedback when the app reruns. Performance may be unstable with few labels, supplier overlap or class imbalance. Do not interpret its output as a fraud probability or supplier misconduct finding. Use supplier/time-based holdouts and a larger independently labelled dataset before making performance claims.

### Methodology
Explains the numerical methods, assumptions, data lineage and decision-support limitations.

## 2. Global network reconciliation model

Let `x_s` be the unknown reconciled distance for shipment `s`. Each evidence observation `i` for shipment `s` has observed value `y_i`, reliability prior `r_i`, and standard deviation `σ_i`. The network solver minimizes a weighted least-squares objective:

\[
\min_{x_s\geq 0}\;\sum_i \frac{r_i}{\sigma_i^2}(x_{s(i)}-y_i)^2
+\sum_k\frac{1}{\tau_k^2}\left(\sum_{s\in S_k}x_s-T_k\right)^2
\]

Here `S_k` is the set of shipments covered by supplier aggregate constraint `k`, `T_k` is the supplier-reported aggregate distance and `τ_k` is its uncertainty. The implementation uses `scipy.optimize.lsq_linear` with non-negative bounds. Aggregate constraints are optional and must be backed by independent source evidence; they are not automatically invented from the graph. The objective is a compromise between record-level observations and aggregate reports, not proof of the true distance.

## 3. Main mathematical methods

### Robust source reconciliation

Initial weights are proportional to source reliability divided by measurement variance. Iterative Huber-style reweighting reduces the influence of large residuals:

\[
\hat{x}=\frac{\sum_iw_ix_i}{\sum_iw_i},\qquad w_i\propto\frac{r_i}{\sigma_i^2}h_i
\]

### Uncertainty interval

The prototype combines weighted measurement variance and weighted disagreement, then applies a selectable normal multiplier. Coverage has not been calibrated against ground truth.

### Transport emissions

\[
E_{kgCO_2e}=distance_{km}\times mass_{tonnes}\times EF_{kgCO_2e/(tonne\cdot km)}
\]

### Counterfactuals

The engine removes one source type or evidence item from the selected scope, recalculates, and measures the resulting emissions sensitivity. This is not source-truth adjudication.

### Verification budget

The optimizer selects a set of candidate evidence actions maximizing estimated benefit under a budget. Candidate benefits and costs are currently heuristic.

## 4. Project structure

```text
evicarb/
├── app.py                  # Streamlit dashboard and user workflows
├── engine.py               # Reconciliation, graph, optimization, ML, PDF extraction
├── database.py             # SQLite persistence
├── sample_shipments.csv    # Synthetic example dataset
├── requirements.txt        # Python dependencies
├── test_evicarb.py         # Automated tests
├── run_engine_demo.py      # Terminal demo
├── README.md               # This guide
└── .gitignore
```

## 5. Installation — Windows PowerShell

Open PowerShell in the folder containing `app.py`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, call the environment's Python directly:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Launch the dashboard:

```powershell
python -m streamlit run app.py
```

Open `http://localhost:8501` if the browser does not open automatically.

## 6. Run from terminal

Run the supplied graph and reconciliation demonstration:

```powershell
python run_engine_demo.py
```

Run the automated tests:

```powershell
python -m unittest -v test_evicarb.py
```

Do not paste Python statements directly into PowerShell. Put them in a `.py` file and execute it with `python filename.py`.

## 7. Input data schema

Required CSV/XLSX columns:

```text
shipment_id,supplier,manufacturer,reported_distance_km,tonnes
```

Optional columns:

```text
period,factor,subcontractors
```

`subcontractors` is a `>`-separated tier list, e.g. `Regional Carrier > Fleet Operator`.

Optional evidence columns follow the pattern:

```text
gps_telematics_km,gps_telematics_sd_km,fuel_invoice_km,fuel_invoice_sd_km
```

If no evidence columns are supplied, reported distance is imported as a supplier spreadsheet observation. Use the template downloaded from the dashboard for exact supported field names.

## 8. Persistence

The app creates `evicarb.db` beside the source files on first run. SQLite stores shipment records, reviewer corrections, audit events, import history and feedback. Data remains local to that machine. For multi-user deployment, use a managed database, authentication, authorization, backups, secrets management and migrations.

## 9. Implemented status and limitations

| Capability | Status |
|---|---|
| Styled Streamlit dashboard and charts | Implemented |
| Robust evidence reconciliation | Implemented |
| Model-based uncertainty interval | Implemented; calibration required |
| Data-backed multi-tier supplier/evidence graph | Implemented |
| Graph traversal and shared-entity dependencies | Implemented |
| Graph-wide counterfactual recalculation | Implemented |
| Shared supplier/subcontractor audit planning | Implemented; heuristic benefits |
| Global constrained supplier-network least-squares reconciliation | Implemented; optional externally sourced aggregate constraints |
| Feedback-trained Random Forest review classifier | Implemented; needs sufficient labelled feedback and independent validation |
| Semantic extraction from text-based PDFs | Implemented; labelled-pattern extraction with page/snippet provenance and human approval |
| Scanned PDF OCR | Not implemented |
| LLM-based semantic document understanding | Not implemented |
| Supplier/source authenticity verification | Not implemented |
| Production-grade global material-flow / mass-balance constraints | Not implemented; current global constraints are supplier-level aggregate distances |
| Production multi-user database/authentication | Not implemented |

## 10. Research validation still required

1. Gather real, permissioned and labelled shipment/evidence records.
2. Calibrate source reliability priors and uncertainty interval coverage against ground truth.
3. Measure the global optimizer against independent supplier aggregate records; test infeasible and contradictory constraints.
4. Evaluate ML using supplier/time-based holdout splits, precision, recall, F1, calibration and class imbalance analysis.
5. Evaluate semantic extraction field-level precision/recall on a manually annotated document set; add OCR separately for scanned PDFs.
6. Replace heuristic evidence-action benefits and costs with measured value-of-information and verification-cost observations.

**Safety and interpretation:** A flagged discrepancy is a reason to review evidence, not a conclusion of fraud. A model-derived confidence score is not assurance. Human review and source provenance are required for all material decisions.
