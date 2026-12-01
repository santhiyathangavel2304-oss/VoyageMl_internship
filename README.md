# VoyageML — Titanic Survival Classifier

A deployable, responsive machine-learning learning dashboard built with **HTML, CSS and vanilla JavaScript**. It follows the Project 04 learner guide's Titanic classification workflow: prepare data, stratified train/test split, majority baseline, decision-tree training, confusion matrix, accuracy and depth/overfitting comparison.

## Important implementation note

The requested deployment stack is HTML/CSS/JavaScript, so this application implements a small **CART-style decision-tree classifier in browser JavaScript** using Gini impurity. It does **not** run Python or Scikit-Learn. This is an intentional browser-only alternative. If your assessor strictly requires `sklearn.tree.DecisionTreeClassifier`, you must additionally submit/run a Python notebook or backend version. The browser project clearly states this distinction in its downloadable report.

## Run locally

1. Extract the ZIP.
2. Open the `titanic-ml-dashboard` folder.
3. Start a local static server (recommended):
   - VS Code: install **Live Server**, right-click `index.html`, choose **Open with Live Server**.
   - Or run `python -m http.server 8000` in this folder and visit `http://localhost:8000`.
4. The app loads the public Titanic CSV from the Seaborn data repository. Internet is required for the first load. If the source is unavailable, download `titanic.csv` from the dataset source below and use **Upload CSV**.

## Deploy (GitHub Pages / Netlify / Vercel)

This is a static site. Upload the contents of this folder to a GitHub repository and enable **Settings → Pages → Deploy from a branch → main → /(root)**. Netlify and Vercel can also deploy this folder with no build command and no output directory configuration beyond the project root.

## Dataset

- Source: https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv
- Required columns: `survived`, `pclass`, `sex`, `age`, `fare`.
- Missing age values are filled with the median. Rows missing other required values are skipped.
- Custom CSV upload accepts the same column names (case-insensitive). `survived` must be 0/1, `pclass` 1/2/3, `sex` male/female, and age/fare numeric (age may be blank).

## Included features

- Dataset overview and row counts
- Custom CSV upload
- Stratified train/test split (default 80/20) and reproducible random state
- Majority-class baseline
- Decision tree with configurable maximum depth
- Test accuracy and confusion matrix (TN, FP, FN, TP)
- Precision and recall in downloadable experiment report
- Training/test accuracy across depths 1–12
- Gini-based feature importance
- Interactive passenger prediction
- Downloadable text experiment report

## Project structure

```text
titanic-ml-dashboard/
├── index.html
├── README.md
├── DEPLOYMENT.md
├── css/
│   └── styles.css
└── js/
    └── app.js
```

## Educational limitations

- A decision tree can overfit, especially at higher depths.
- Accuracy alone can be misleading; inspect the confusion matrix, precision and recall.
- Results vary with the split seed and data preparation.
- This is a simplified educational implementation, not a Scikit-Learn reproduction or a production prediction system.
- Do not interpret historical passenger-model predictions as causal or real-world survival advice.
