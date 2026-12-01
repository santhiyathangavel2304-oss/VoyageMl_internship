# Deployment checklist

## GitHub Pages
1. Create a new public GitHub repository (for example, `voyageml-titanic-classifier`).
2. Upload `index.html`, `css/`, `js/`, `README.md` and `DEPLOYMENT.md` to the repository root.
3. Open **Settings → Pages**.
4. Under **Build and deployment**, choose **Deploy from a branch**.
5. Select branch `main` and folder `/(root)`, then save.
6. Wait for GitHub Pages to publish the site. Open the URL shown in Pages settings.

## Netlify
1. Sign in to Netlify and choose **Add new site → Deploy manually**.
2. Drag the extracted project folder onto the deploy area.
3. No build command is required.

## Vercel
1. Import the repository.
2. Choose **Other** as the framework preset.
3. Leave build command blank and set output directory to `.`.
4. Deploy.

## Before sharing
- Open the live URL in a private/incognito browser.
- Confirm the dataset loads (passenger count should appear).
- Train the model and confirm the confusion matrix and depth chart appear.
- Try the CSV upload and report download.
- If the sample CSV cannot be fetched, upload the Titanic CSV manually. Static deployment does not host a server or run Python.
