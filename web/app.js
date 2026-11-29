let offset = 0;
let timer = null;
const feed = [];

async function fetchStatus() {
  const res = await fetch('/health');
  const data = await res.json();
  document.getElementById('model-name').textContent = data.model;
  document.getElementById('release-id').textContent = data.release;
  document.getElementById('threshold').textContent = Number(data.threshold).toFixed(2);
}

function updateAccuracy() {
  const labelled = feed.filter((r) => r.actual !== null);
  if (!labelled.length) {
    document.getElementById('session-acc').textContent = '-';
    return;
  }
  const correct = labelled.filter((r) => (r.decision === 'at_risk') === r.actual).length;
  document.getElementById('session-acc').textContent = `${((correct / labelled.length) * 100).toFixed(1)}%`;
}

function renderFeed() {
  const tbody = document.getElementById('feed-body');
  tbody.innerHTML = feed.slice(0, 12).map((row) => `
    <tr>
      <td>${row.index}</td>
      <td>${row.g1}/${row.g2}</td>
      <td>${row.score.toFixed(3)}</td>
      <td><span class="badge ${row.decision === 'at_risk' ? 'risk' : 'ok'}">${row.decision}</span></td>
      <td>${row.actual === null ? '-' : (row.actual ? 'at_risk' : 'on_track')}</td>
      <td>${row.latency} ms</td>
    </tr>
  `).join('');
  updateAccuracy();
}

async function stepReplay() {
  const mode = document.getElementById('replay-mode').value;
  const sampleRes = await fetch(`/api/samples?mode=${encodeURIComponent(mode)}&offset=${offset}&count=1`);
  const sampleData = await sampleRes.json();
  offset = sampleData.next_offset;
  const item = sampleData.samples[0];

  const predRes = await fetch('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(item.student),
  });
  const pred = await predRes.json();
  feed.unshift({
    index: item.position + 1,
    g1: item.student.G1,
    g2: item.student.G2,
    score: pred.risk_score,
    decision: pred.decision,
    actual: item.actual_at_risk,
    latency: pred.latency_ms,
  });
  renderFeed();
}

document.getElementById('step-replay').addEventListener('click', stepReplay);

document.getElementById('toggle-replay').addEventListener('click', (e) => {
  if (timer) {
    clearInterval(timer);
    timer = null;
    e.target.textContent = 'Start Replay';
  } else {
    timer = setInterval(stepReplay, 700);
    e.target.textContent = 'Pause Replay';
  }
});

document.getElementById('reload-model').addEventListener('click', async () => {
  await fetch('/api/reload', { method: 'POST' });
  await fetchStatus();
});

document.getElementById('export-csv').addEventListener('click', () => {
  const header = 'index,g1,g2,score,decision,actual,latency_ms\n';
  const rows = feed.map((r) => `${r.index},${r.g1},${r.g2},${r.score},${r.decision},${r.actual},${r.latency}`).join('\n');
  const blob = new Blob([header + rows], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'student_predictions.csv';
  a.click();
});

document.getElementById('custom-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const payload = {
    school: 'GP', sex: 'F', address: 'U', famsize: 'GT3', Pstatus: 'T',
    Mjob: 'other', Fjob: 'other', reason: 'course', guardian: 'mother',
    traveltime: 1, famsup: 'yes', paid: 'no', activities: 'yes',
    nursery: 'yes', internet: 'yes', romantic: 'no',
    famrel: 4, freetime: 3, goout: 3, Dalc: 1, Walc: 2, health: 4,
    age: Number(fd.get('age')),
    Medu: Number(fd.get('Medu')),
    Fedu: Number(fd.get('Fedu')),
    studytime: Number(fd.get('studytime')),
    failures: Number(fd.get('failures')),
    absences: Number(fd.get('absences')),
    G1: Number(fd.get('G1')),
    G2: Number(fd.get('G2')),
    higher: fd.get('higher'),
    schoolsup: fd.get('schoolsup'),
  };
  const res = await fetch('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  document.getElementById('custom-result').textContent = JSON.stringify(data, null, 2);
});

fetchStatus();
