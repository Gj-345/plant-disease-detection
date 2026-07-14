const API_URL = 'http://localhost:5002'
const COLORS = ['#22c55e', '#f59e0b', '#ef4444']

let selectedFile = null

// Elements
const uploadArea = document.getElementById('uploadArea')
const fileInput = document.getElementById('fileInput')
const preview = document.getElementById('preview')
const analyzeBtn = document.getElementById('analyzeBtn')
const loading = document.getElementById('loading')
const resultDiv = document.getElementById('result')

// Drag and Drop
uploadArea.addEventListener('dragover', e => {
  e.preventDefault()
  uploadArea.classList.add('dragover')
})

uploadArea.addEventListener('dragleave', () => {
  uploadArea.classList.remove('dragover')
})

uploadArea.addEventListener('drop', e => {
  e.preventDefault()
  uploadArea.classList.remove('dragover')
  const file = e.dataTransfer.files[0]
  if (file) showPreview(file)
})

// File Input
fileInput.addEventListener('change', e => {
  const file = e.target.files[0]
  if (file) showPreview(file)
})

// Analyze Button
analyzeBtn.addEventListener('click', analyze)

function showPreview(file) {
  selectedFile = file
  const reader = new FileReader()
  reader.onload = e => {
    preview.src = e.target.result
    preview.style.display = 'block'
    analyzeBtn.disabled = false
    resultDiv.style.display = 'none'
  }
  reader.readAsDataURL(file)
}

async function analyze() {
  if (!selectedFile) return

  loading.style.display = 'block'
  resultDiv.style.display = 'none'
  analyzeBtn.disabled = true

  const formData = new FormData()
  formData.append('file', selectedFile)

  try {
    const res = await fetch(`${API_URL}/predict`, {
      method: 'POST',
      body: formData
    })
    const data = await res.json()

    if (data.error) {
      alert('Error: ' + data.error)
      return
    }

    showResult(data)
  } catch (err) {
    alert('Could not connect to the API. Please check that the backend is running on port 5002.')
  } finally {
    loading.style.display = 'none'
    analyzeBtn.disabled = false
  }
}

function showResult(data) {
  const isHealthy = data.is_healthy

  document.getElementById('resultIcon').textContent = isHealthy ? '✅' : '🦠'
  document.getElementById('resultTitle').textContent = data.top_result
  document.getElementById('resultSubtitle').textContent = `Confidence ${data.confidence}%`

  const badge = document.getElementById('resultBadge')
  badge.textContent = isHealthy ? 'Healthy' : 'Disease Detected'
  badge.className = `badge ${isHealthy ? 'badge-healthy' : 'badge-disease'}`

  document.getElementById('predictions').innerHTML = data.predictions
    .map((p, i) => `
      <div class="prediction-item">
        <div class="prediction-label">
          <span class="prediction-name">${i + 1}. ${p.class}</span>
          <span class="prediction-pct" style="color:${COLORS[i]}">${p.confidence}%</span>
        </div>
        <div class="confidence-bar-wrap">
          <div class="confidence-bar" style="width:${p.confidence}%;background:${COLORS[i]}"></div>
        </div>
      </div>
    `).join('')

  resultDiv.style.display = 'block'
}