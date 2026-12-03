# Bundled real dataset: Airfoil Self-Noise

- **File:** `airfoil_self_noise.dat`
- **Source:** UCI Machine Learning Repository, Airfoil Self-Noise
  <https://archive.ics.uci.edu/dataset/291/airfoil+self+noise>
- **Original file:** `https://archive.ics.uci.edu/ml/machine-learning-databases/00291/airfoil_self_noise.dat`
- **Rows:** 1503
- **Format:** whitespace-separated, no header
- **Columns (in order):**
  1. frequency [Hz]
  2. angle of attack [degrees]
  3. chord length [m]
  4. free-stream velocity [m/s]
  5. suction side displacement thickness [m]
  6. scaled sound pressure level [dB]
- **Task:** regression of the scaled sound pressure level from the five
  aerodynamic/geometric inputs.
- **Citation:** Brooks, T. F., Pope, D. S., and Marcolini, M. A. (1989).
  *Airfoil Self-Noise and Prediction.* NASA Reference Publication 1218,
  NASA Langley Research Center.
- **Use in NIA:** this is a real measured dataset used by the data-only
  vertical slice. It is never used to fit a ground-truth law; the schema and
  provenance are recorded, and the pipeline fits, falsifies and calibrates on
  held-out rows only.

The file is bundled unchanged except for being stored in this directory.

# Bundled real dataset: Black Cherry Trees

- **File:** `trees.csv`
- **Source:** R `datasets::trees`, mirrored by the R Datasets repository
  <https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/datasets/trees.csv>
- **Rows:** 31
- **Columns:**
  1. `Girth` — diameter at breast height [in]
  2. `Height` — tree height [ft]
  3. `Volume` — timber volume [ft^3]
- **Task:** regression of volume from girth and height.  The classic
  allometric approximation is `Volume ≈ a · Girth²`.
- **Citation:** Atkinson, A. C. (1985). *Plots, Transformations and
  Regression.* Oxford University Press; dataset distributed with R.
- **Use in NIA:** real measured data for the successful data-only vertical
  slice.  It is never used to fit a ground-truth law; the schema and
  provenance are recorded, and all evaluation uses held-out rows.

