'use strict';

const DATA_URL = 'https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv';
const FEATURES = ['pclass', 'sex', 'age', 'fare'];
let rawRows = [];
let preparedRows = [];
let currentModel = null;
let latestResults = null;
let toastTimer;

const $ = (id) => document.getElementById(id);
const escapeHTML = (value) => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

function notify(message) {
  const el = $('toast'); el.textContent = message; el.classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove('show'), 3000);
}

function parseCSV(text) {
  const rows = []; let row = [], cell = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '"') {
      if (quoted && text[i + 1] === '"') { cell += '"'; i++; }
      else quoted = !quoted;
    } else if (ch === ',' && !quoted) { row.push(cell); cell = ''; }
    else if ((ch === '\n' || ch === '\r') && !quoted) {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(cell); if (row.some(v => v.trim() !== '')) rows.push(row);
      row = []; cell = '';
    } else cell += ch;
  }
  if (cell.length || row.length) { row.push(cell); rows.push(row); }
  if (rows.length < 2) throw new Error('The CSV file is empty or invalid.');
  const headers = rows.shift().map(h => h.trim().toLowerCase().replace(/^\ufeff/, ''));
  return rows.map(values => Object.fromEntries(headers.map((h, i) => [h, (values[i] ?? '').trim()])));
}

function normalizeRow(row) {
  const get = (...keys) => { for (const key of keys) if (row[key] !== undefined) return row[key]; return ''; };
  const targetRaw = get('survived', 'survival');
  const sexRaw = String(get('sex', 'gender')).toLowerCase();
  const pclass = Number(get('pclass', 'class'));
  const ageText = get('age');
  const fareText = get('fare');
  const target = Number(targetRaw);
  if (![0, 1].includes(target) || ![1, 2, 3].includes(pclass) || !['male', 'female', '0', '1'].includes(sexRaw)) return null;
  const age = ageText === '' || ageText.toLowerCase() === 'nan' ? null : Number(ageText);
  const fare = fareText === '' || fareText.toLowerCase() === 'nan' ? null : Number(fareText);
  if ((age !== null && !Number.isFinite(age)) || (fare !== null && !Number.isFinite(fare))) return null;
  if (fare === null) return null;
  return { y: target, x: { pclass, sex: (sexRaw === 'female' || sexRaw === '1') ? 1 : 0, age, fare } };
}

function median(values) {
  const a = values.slice().sort((x, y) => x - y); const mid = Math.floor(a.length / 2);
  return a.length % 2 ? a[mid] : (a[mid - 1] + a[mid]) / 2;
}

function prepareData(rows) {
  const valid = rows.map(normalizeRow).filter(Boolean);
  if (valid.length < 30) throw new Error('Not enough valid rows. Include survived, pclass, sex, age and fare columns.');
  const ageMedian = median(valid.filter(r => r.x.age !== null).map(r => r.x.age));
  valid.forEach(r => { if (r.x.age === null) r.x.age = ageMedian; });
  return { rows: valid, ageMedian, missingAge: rows.filter(r => {
    const v = r.age; return v === undefined || v === '' || String(v).toLowerCase() === 'nan';
  }).length };
}

async function loadSample() {
  setLoading(true);
  try {
    const response = await fetch(DATA_URL, { cache: 'no-store' });
    if (!response.ok) throw new Error(`Dataset request failed (${response.status}).`);
    const text = await response.text();
    rawRows = parseCSV(text);
    $('fileName').textContent = 'titanic.csv · sample';
    $('dataStatus').textContent = 'Sample dataset loaded';
    afterDataLoaded();
    notify('Titanic dataset loaded successfully.');
  } catch (error) {
    $('dataStatus').textContent = 'Dataset not loaded';
    $('rowMeta').textContent = 'Upload a Titanic CSV to begin.';
    notify('Could not load sample dataset. Upload titanic.csv or check your internet connection.');
    console.error(error);
  } finally { setLoading(false); }
}

function afterDataLoaded() {
  const result = prepareData(rawRows); preparedRows = result.rows;
  const survived = preparedRows.filter(r => r.y === 1).length;
  $('passengerCount').textContent = preparedRows.length.toLocaleString();
  $('survivedCount').textContent = survived.toLocaleString();
  $('notSurvivedCount').textContent = (preparedRows.length - survived).toLocaleString();
  $('missingAgeCount').textContent = result.missingAge.toLocaleString();
  $('rowMeta').textContent = `${preparedRows.length} usable rows · ${rawRows.length} source rows`;
  $('trainRows').textContent = Math.floor(preparedRows.length * (1 - Number($('testSize').value))).toLocaleString();
  $('testRows').textContent = Math.ceil(preparedRows.length * Number($('testSize').value)).toLocaleString();
  currentModel = null; latestResults = null; resetResults();
}

function setLoading(loading) {
  $('reloadData').disabled = loading; $('runTraining').disabled = loading;
  $('trainTop').disabled = loading;
}

function resetResults() {
  $('accuracyValue').innerHTML = '—<small>%</small>'; $('ringValue').textContent = '—';
  $('accuracyRing').style.background = 'conic-gradient(#5474e2 0deg,#edf0f6 0deg)';
  $('baselineValue').textContent = '—'; $('baselineBar').style.width = '0%'; $('modelBar').style.width = '0%';
  ['tn','fp','fn','tp'].forEach(id => $(id).textContent = '—');
  $('resultState').textContent = 'NOT TRAINED'; $('resultState').classList.remove('ready');
  $('accuracyCaption').textContent = 'Train the model to see its performance.';
  $('importanceList').innerHTML = '<div class="empty-small">Feature importance appears after training.</div>';
  $('depthEmpty').style.display = 'grid';
  $('predictionResult').hidden = true;
  clearCanvas();
}

function seededRandom(seed) {
  let s = (Number(seed) >>> 0) || 1;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
function stratifiedSplit(rows, testSize, seed) {
  const rand = seededRandom(seed); const groups = [rows.filter(r => r.y === 0), rows.filter(r => r.y === 1)];
  const train = [], test = [];
  groups.forEach(group => {
    const shuffled = group.slice();
    for (let i = shuffled.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]]; }
    let nTest = Math.round(shuffled.length * testSize); nTest = Math.max(1, Math.min(shuffled.length - 1, nTest));
    test.push(...shuffled.slice(0, nTest)); train.push(...shuffled.slice(nTest));
  });
  return { train, test };
}
function gini(rows) {
  if (!rows.length) return 0;
  const ones = rows.reduce((s, r) => s + r.y, 0) / rows.length;
  return 1 - ones * ones - (1 - ones) * (1 - ones);
}
function majority(rows) { return rows.reduce((s, r) => s + r.y, 0) >= rows.length / 2 ? 1 : 0; }

function bestSplit(rows) {
  const parentImpurity = gini(rows); let best = null;
  for (const feature of FEATURES) {
    const sorted = rows.map(r => ({ value: r.x[feature], y: r.y })).sort((a, b) => a.value - b.value);
    const totalOnes = sorted.reduce((sum, item) => sum + item.y, 0);
    let prefixOnes = 0;
    for (let i = 0; i < sorted.length - 1; i++) {
      prefixOnes += sorted[i].y;
      if (sorted[i].value === sorted[i + 1].value) continue;
      const threshold = (sorted[i].value + sorted[i + 1].value) / 2;
      const leftN = i + 1, rightN = sorted.length - leftN;
      const leftOnes = prefixOnes;
      const rightOnes = totalOnes - leftOnes;
      const lp = leftOnes / leftN, rp = rightOnes / rightN;
      const weighted = (leftN / rows.length) * (2 * lp * (1 - lp)) + (rightN / rows.length) * (2 * rp * (1 - rp));
      const gain = parentImpurity - weighted;
      if (!best || gain > best.gain) best = { feature, threshold, gain };
    }
  }
  return best && best.gain > 1e-10 ? best : null;
}

function trainTree(rows, maxDepth) {
  const importances = Object.fromEntries(FEATURES.map(f => [f, 0]));
  function build(subset, depth) {
    const node = { prediction: majority(subset), samples: subset.length };
    if (depth >= maxDepth || subset.length < 8 || gini(subset) === 0) return node;
    const split = bestSplit(subset); if (!split) return node;
    const left = subset.filter(r => r.x[split.feature] <= split.threshold);
    const right = subset.filter(r => r.x[split.feature] > split.threshold);
    if (!left.length || !right.length) return node;
    importances[split.feature] += split.gain * subset.length;
    node.feature = split.feature; node.threshold = split.threshold;
    node.left = build(left, depth + 1); node.right = build(right, depth + 1);
    return node;
  }
  const tree = build(rows, 0);
  const total = Object.values(importances).reduce((a, b) => a + b, 0) || 1;
  Object.keys(importances).forEach(k => importances[k] /= total);
  return { tree, importances };
}
function predictOne(tree, x) {
  let node = tree;
  while (node.feature) node = x[node.feature] <= node.threshold ? node.left : node.right;
  return node.prediction;
}
function accuracy(rows, model) {
  if (!rows.length) return 0;
  return rows.reduce((sum, r) => sum + (predictOne(model, r.x) === r.y ? 1 : 0), 0) / rows.length;
}
function confusion(rows, model) {
  const m = [[0,0],[0,0]];
  rows.forEach(r => m[r.y][predictOne(model, r.x)]++);
  return m;
}

function runExperiment() {
  if (!preparedRows.length) { notify('Load the Titanic dataset first.'); return; }
  const depth = Number($('treeDepth').value), testSize = Number($('testSize').value), seed = Number($('randomSeed').value);
  if (!Number.isInteger(seed) || seed < 0) { notify('Random state must be a non-negative integer.'); return; }
  $('progressArea').hidden = false; $('progressBar').style.width = '25%'; $('progressText').textContent = 'Splitting the dataset…';
  $('runTraining').disabled = true;
  setTimeout(() => {
    try {
      const { train, test } = stratifiedSplit(preparedRows, testSize, seed);
      $('progressBar').style.width = '50%'; $('progressText').textContent = 'Training decision tree…';
      const trained = trainTree(train, depth);
      $('progressBar').style.width = '75%'; $('progressText').textContent = 'Evaluating unseen test data…';
      const trainAccuracy = accuracy(train, trained.tree), testAccuracy = accuracy(test, trained.tree);
      const baselineClass = majority(train);
      const baseline = test.filter(r => r.y === baselineClass).length / test.length;
      const matrix = confusion(test, trained.tree);
      const depthResults = [];
      for (let d = 1; d <= 12; d++) {
        const m = trainTree(train, d).tree;
        depthResults.push({ depth: d, train: accuracy(train, m), test: accuracy(test, m) });
      }
      currentModel = trained.tree;
      latestResults = { trainAccuracy, testAccuracy, baseline, matrix, depthResults, importances: trained.importances, depth, testSize, seed, trainCount: train.length, testCount: test.length, baselineClass };
      renderResults(latestResults);
      $('progressBar').style.width = '100%'; $('progressText').textContent = 'Experiment completed.';
      setTimeout(() => { $('progressArea').hidden = true; }, 900);
      notify('Model trained and evaluated successfully.');
    } catch (error) { console.error(error); notify(`Training failed: ${error.message}`); }
    finally { $('runTraining').disabled = false; }
  }, 30);
}

function renderResults(r) {
  const pct = v => `${(v * 100).toFixed(1)}%`;
  $('accuracyValue').innerHTML = `${(r.testAccuracy * 100).toFixed(1)}<small>%</small>`;
  $('ringValue').textContent = pct(r.testAccuracy);
  $('accuracyRing').style.background = `conic-gradient(#5474e2 ${r.testAccuracy * 360}deg,#edf0f6 0deg)`;
  $('accuracyCaption').textContent = r.testAccuracy >= r.baseline ? 'The model matches or beats the baseline on this split.' : 'The model is below the baseline. Review its settings.';
  $('baselineValue').textContent = pct(r.baseline);
  $('baselineBar').style.width = `${r.baseline * 100}%`; $('modelBar').style.width = `${r.testAccuracy * 100}%`;
  $('tn').textContent = r.matrix[0][0]; $('fp').textContent = r.matrix[0][1]; $('fn').textContent = r.matrix[1][0]; $('tp').textContent = r.matrix[1][1];
  $('resultState').textContent = 'EVALUATED'; $('resultState').classList.add('ready');
  $('trainRows').textContent = r.trainCount.toLocaleString(); $('testRows').textContent = r.testCount.toLocaleString();
  const names = { pclass:'Ticket class', sex:'Sex', age:'Age', fare:'Fare' };
  $('importanceList').innerHTML = Object.entries(r.importances).sort((a,b) => b[1]-a[1]).map(([key,val]) => `<div class="importance-item"><span>${names[key]}</span><div class="importance-track"><span style="width:${Math.max(0,val*100)}%"></span></div><b>${(val*100).toFixed(1)}%</b></div>`).join('');
  $('depthEmpty').style.display = 'none'; drawDepthChart(r.depthResults);
  const best = r.depthResults.reduce((a,b) => b.test > a.test ? b : a);
  const gap = r.trainAccuracy - r.testAccuracy;
  $('overfitInsight').innerHTML = `<span>✧</span><div><b>Experiment insight</b><p>At depth ${r.depth}, training accuracy is ${pct(r.trainAccuracy)} and test accuracy is ${pct(r.testAccuracy)}. The best test score in this run occurs at depth ${best.depth} (${pct(best.test)}). ${gap > .12 ? 'The training–test gap is large, which may indicate overfitting.' : 'Compare both curves: a growing training score with a falling test score is a sign of overfitting.'}</p></div>`;
}

function clearCanvas() { const c = $('depthChart'), ctx = c.getContext('2d'); ctx.clearRect(0,0,c.width,c.height); }
function drawDepthChart(data) {
  const canvas = $('depthChart'), rect = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(300, rect.width * dpr); canvas.height = 260 * dpr;
  const ctx = canvas.getContext('2d'); ctx.scale(dpr,dpr);
  const w = canvas.width/dpr, h = 260, pad = {l:38,r:16,t:15,b:31}, cw=w-pad.l-pad.r, ch=h-pad.t-pad.b;
  ctx.font = '10px DM Sans, sans-serif'; ctx.lineWidth=1;
  for(let i=0;i<=4;i++){const val=i*.25,y=pad.t+ch-(val*ch);ctx.strokeStyle='#edf0f5';ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();ctx.fillStyle='#9aa4b4';ctx.textAlign='right';ctx.fillText(`${Math.round(val*100)}%`,pad.l-8,y+3);}
  const xAt=i=>pad.l+(i/(data.length-1))*cw, yAt=v=>pad.t+ch-(v*ch);
  const series=[{key:'train',color:'#5877e5'},{key:'test',color:'#25a68b'}];
  series.forEach(s=>{ctx.beginPath();data.forEach((d,i)=>{const x=xAt(i),y=yAt(d[s.key]);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.strokeStyle=s.color;ctx.lineWidth=2.4;ctx.stroke();data.forEach((d,i)=>{ctx.beginPath();ctx.arc(xAt(i),yAt(d[s.key]),3,0,Math.PI*2);ctx.fillStyle=s.color;ctx.fill();});});
  ctx.fillStyle='#8f9bad';ctx.textAlign='center';data.forEach((d,i)=>{if(i%2===0||i===data.length-1)ctx.fillText(String(d.depth),xAt(i),h-10);});
}

function predictionInput() {
  return { pclass:Number($('predClass').value), sex:$('predSex').value==='female'?1:0, age:Number($('predAge').value), fare:Number($('predFare').value) };
}
function predictPassenger(event) {
  event.preventDefault();
  if (!currentModel) { notify('Train the model before making a prediction.'); return; }
  const x = predictionInput();
  if (![x.age,x.fare].every(Number.isFinite) || x.age<0 || x.age>100 || x.fare<0) { notify('Enter a valid age and non-negative fare.'); return; }
  const survived = predictOne(currentModel,x) === 1;
  const el=$('predictionResult');el.hidden=false;el.className=`prediction-result ${survived?'survived':''}`;
  el.innerHTML=`<strong>${survived?'Predicted: Survived':'Predicted: Did not survive'}</strong>Based on the currently trained decision tree (maximum depth ${latestResults.depth}). This is a historical-data model prediction, not a reliable statement about an individual.`;
}

function downloadReport() {
  if (!latestResults) { notify('Train the model before downloading a report.'); return; }
  const r=latestResults, m=r.matrix;
  const precision = m[0][1]+m[1][1] ? m[1][1]/(m[0][1]+m[1][1]) : 0;
  const recall = m[1][0]+m[1][1] ? m[1][1]/(m[1][0]+m[1][1]) : 0;
  const featureLines=Object.entries(r.importances).sort((a,b)=>b[1]-a[1]).map(([k,v])=>`- ${k}: ${(v*100).toFixed(2)}%`).join('\n');
  const depthLines=r.depthResults.map(d=>`Depth ${d.depth}: train ${(d.train*100).toFixed(2)}%, test ${(d.test*100).toFixed(2)}%`).join('\n');
  const report=`TITANIC SURVIVAL CLASSIFIER — EXPERIMENT REPORT\nGenerated: ${new Date().toLocaleString()}\n\nOBJECTIVE\nPredict whether a passenger survived using ticket class, sex, age and fare. Target: survived (0 = no, 1 = yes).\n\nDATA PREPARATION\nRows used: ${preparedRows.length}\nFeatures: ${FEATURES.join(', ')}\nAge missing values: filled using median imputation. Sex encoded female=1, male=0.\n\nEXPERIMENT SETTINGS\nModel: CART-style binary decision tree (Gini impurity)\nMaximum depth: ${r.depth}\nTrain/test split: ${(1-r.testSize)*100}/${r.testSize*100} (stratified)\nRandom state: ${r.seed}\nTraining rows: ${r.trainCount}\nTest rows: ${r.testCount}\n\nEVALUATION\nTraining accuracy: ${(r.trainAccuracy*100).toFixed(2)}%\nTest accuracy: ${(r.testAccuracy*100).toFixed(2)}%\nMajority-class baseline: ${(r.baseline*100).toFixed(2)}%\nPrecision (survived): ${(precision*100).toFixed(2)}%\nRecall (survived): ${(recall*100).toFixed(2)}%\nConfusion matrix [[TN, FP], [FN, TP]]: [[${m[0][0]}, ${m[0][1]}], [${m[1][0]}, ${m[1][1]}]]\n\nFEATURE IMPORTANCE\n${featureLines}\n\nTREE DEPTH EXPERIMENT\n${depthLines}\n\nLIMITATIONS\nThis is an educational browser implementation of a decision-tree classifier, not a Scikit-Learn model. It uses a simplified numeric CART split strategy and a limited feature set. Results depend on the random split and data cleaning. The historical Titanic dataset is small and cannot establish causal relationships or predict real-world survival.\n\nCONCLUSION\nCompare the test accuracy with the majority-class baseline and inspect the confusion matrix rather than relying on accuracy alone. A large training/test gap may indicate overfitting.\n`;
  const blob=new Blob([report],{type:'text/plain;charset=utf-8'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='titanic-ml-experiment-report.txt';document.body.appendChild(a);a.click();a.remove();URL.revokeObjectURL(url);notify('Experiment report downloaded.');
}

$('runTraining').addEventListener('click',runExperiment);
$('trainTop').addEventListener('click',()=>{document.querySelector('#training').scrollIntoView({behavior:'smooth'});runExperiment();});
$('predictionForm').addEventListener('submit',predictPassenger);
$('downloadReport').addEventListener('click',downloadReport);
$('reloadData').addEventListener('click',loadSample);
$('testSize').addEventListener('change',()=>{if(preparedRows.length){$('trainRows').textContent=Math.floor(preparedRows.length*(1-Number($('testSize').value))).toLocaleString();$('testRows').textContent=Math.ceil(preparedRows.length*Number($('testSize').value)).toLocaleString();}});
$('csvUpload').addEventListener('change',async event=>{
  const file=event.target.files?.[0];if(!file)return;
  try{rawRows=parseCSV(await file.text());$('fileName').textContent=file.name; $('dataStatus').textContent='Custom CSV loaded';afterDataLoaded();notify('Custom CSV loaded. Ready to train.');}
  catch(error){notify(error.message);console.error(error);}finally{event.target.value='';}
});
$('themeHint').addEventListener('click',()=>notify('This is a static HTML, CSS and JavaScript project. No backend or API key is needed.'));
window.addEventListener('resize',()=>{if(latestResults)drawDepthChart(latestResults.depthResults);});
loadSample();
