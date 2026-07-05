// Global variables for Explorer
let channelImages = {};
let activeWell = 'sirna_0';
const canvas = document.getElementById('composite-canvas');
const ctx = canvas.getContext('2d');

// Colors normalized to [0, 1] for canvas compositing
const CHANNEL_COLORS = {
    'w1': [0.0, 0.0, 1.0],  // Blue (Nuclei)
    'w2': [0.0, 1.0, 0.0],  // Green (ER)
    'w3': [1.0, 0.0, 0.0],  // Red (Actin)
    'w4': [0.0, 0.8, 0.8],  // Cyan (Nucleoli)
    'w5': [0.8, 0.0, 0.8],  // Magenta (Mitochondria)
    'w6': [0.8, 0.8, 0.0],  // Yellow (Golgi)
};

// Switch Tabs in the Sidebar
function switchTab(tabId, el) {
    // Switch active nav item
    document.querySelectorAll('.nav-item').forEach(item => item.classList.remove('active'));
    el.classList.add('active');
    
    // Switch visible tab content
    document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));
    document.getElementById(`${tabId}-tab`).classList.add('active');
    
    if (tabId === 'explorer') {
        loadSelectedWell();
    }
}

// Load and Composite Image Channels in HTML5 Canvas
function loadSelectedWell() {
    activeWell = document.getElementById('well-select').value;
    channelImages = {};
    
    let loadedCount = 0;
    const channels = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6'];
    
    // Display loading message on canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#f3f4f6';
    ctx.font = '16px Inter';
    ctx.textAlign = 'center';
    ctx.fillText('Loading organelle channels...', canvas.width / 2, canvas.height / 2);
    
    channels.forEach(ch => {
        const img = new Image();
        img.src = `samples/${activeWell}_${ch}.png`;
        img.onload = () => {
            channelImages[ch] = img;
            loadedCount++;
            if (loadedCount === 6) {
                compositeChannels();
            }
        };
        img.onerror = () => {
            loadedCount++;
            if (loadedCount === 6) {
                compositeChannels();
            }
        };
    });
}

function compositeChannels() {
    if (Object.keys(channelImages).length === 0) return;
    
    const size = 512;
    // We create a temporary scratch canvas to extract grayscale pixel intensities
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = size;
    tempCanvas.height = size;
    const tempCtx = tempCanvas.getContext('2d');
    
    // Output image data buffer
    const outData = ctx.createImageData(size, size);
    const outBuffer = outData.data; // Flat array of [R, G, B, A, R, G, B, A, ...]
    
    const channels = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6'];
    
    // Reset output pixels to black and transparent
    for (let i = 0; i < outBuffer.length; i += 4) {
        outBuffer[i] = 0;     // R
        outBuffer[i+1] = 0;   // G
        outBuffer[i+2] = 0;   // B
        outBuffer[i+3] = 255; // A (opaque)
    }
    
    channels.forEach(ch => {
        // Only layer this channel if the checkbox is checked and image exists
        const checkbox = document.getElementById(`ch-${ch}`);
        if (checkbox && checkbox.checked && channelImages[ch]) {
            tempCtx.clearRect(0, 0, size, size);
            tempCtx.drawImage(channelImages[ch], 0, 0, size, size);
            const chPixels = tempCtx.getImageData(0, 0, size, size).data;
            
            const colorMultiplier = CHANNEL_COLORS[ch];
            const [cr, cg, cb] = colorMultiplier;
            
            for (let i = 0; i < outBuffer.length; i += 4) {
                // Grayscale channel has R = G = B, so we just read R channel intensity
                const intensity = chPixels[i];
                
                // Add intensity contribution to output pixels scaled by color overlay
                outBuffer[i] += intensity * cr;     // Red
                outBuffer[i+1] += intensity * cg;   // Green
                outBuffer[i+2] += intensity * cb;   // Blue
            }
        }
    });
    
    // Clip pixel values to [0, 255]
    for (let i = 0; i < outBuffer.length; i += 4) {
        outBuffer[i] = Math.min(255, outBuffer[i]);
        outBuffer[i+1] = Math.min(255, outBuffer[i+1]);
        outBuffer[i+2] = Math.min(255, outBuffer[i+2]);
    }
    
    ctx.putImageData(outData, 0, 0);
}

function togglePlayComposite() {
    // Reset all checkboxes to checked and composite
    document.querySelectorAll('.channel-item input').forEach(box => box.checked = true);
    compositeChannels();
}

// Load and Render Model Metrics
async function loadMetrics() {
    try {
        const response = await fetch('results.json');
        if (!response.ok) throw new Error('Failed to load results.json');
        const data = await response.json();
        
        // 1. Populate Metrics Table
        const tbody = document.querySelector('#metrics-table tbody');
        tbody.innerHTML = '';
        
        Object.keys(data).forEach(key => {
            const m = data[key];
            const row = document.createElement('tr');
            row.innerHTML = `
                <td><strong>${m.name}</strong></td>
                <td>${(m.train_acc * 100).toFixed(1)}%</td>
                <td>${(m.val_acc * 100).toFixed(1)}%</td>
                <td>${m.val_f1.toFixed(3)}</td>
                <td><span class="${m.batch_drop > 0.15 ? 'text-danger' : 'text-success'}">${(m.batch_drop * 100).toFixed(1)}%</span></td>
            `;
            tbody.appendChild(row);
        });
        
        // 2. Render Accuracy Comparison Chart
        renderAccuracyChart(data);
        
        // 3. Render Training Curves (Loss & Accuracy)
        renderHistoryCharts(data);
        
        // 4. Render Batch Breakdown Chart
        renderBatchBreakdownChart(data);
        
    } catch (err) {
        console.error('Error fetching dashboard results:', err);
    }
}

function renderAccuracyChart(data) {
    const ctx = document.getElementById('accuracy-chart').getContext('2d');
    const labels = Object.keys(data).map(key => data[key].name);
    const trainAccs = Object.keys(data).map(key => data[key].train_acc);
    const valAccs = Object.keys(data).map(key => data[key].val_acc);
    
    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Train Batches (Avg)',
                    data: trainAccs,
                    backgroundColor: 'rgba(16, 185, 129, 0.7)',
                    borderColor: '#10b981',
                    borderWidth: 1
                },
                {
                    label: 'Val Batch (Unseen HEPG2-06)',
                    data: valAccs,
                    backgroundColor: 'rgba(99, 102, 241, 0.7)',
                    borderColor: '#6366f1',
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 1.0,
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#9ca3af' }
                },
                x: {
                    grid: { display: false },
                    ticks: { color: '#9ca3af', font: { size: 10 } }
                }
            },
            plugins: {
                legend: { labels: { color: '#f3f4f6' } }
            }
        }
    });
}

function renderHistoryCharts(data) {
    // Loss curves for deep learning models
    const lossCtx = document.getElementById('loss-chart').getContext('2d');
    const accCtx = document.getElementById('train-accuracy-chart').getContext('2d');
    
    const epochs = [1, 2, 3, 4, 5];
    
    // Standard CNN
    const stdLoss = data.standard_cnn.history ? data.standard_cnn.history.loss : [];
    const stdAcc = data.standard_cnn.history ? data.standard_cnn.history.accuracy : [];
    
    // Augmented CNN
    const augLoss = data.augmented_cnn.history ? data.augmented_cnn.history.loss : [];
    const augAcc = data.augmented_cnn.history ? data.augmented_cnn.history.accuracy : [];
    
    // DANN CNN (siRNA class classification loss/acc)
    const dannLoss = data.dann_cnn.history ? data.dann_cnn.history.class_loss : [];
    const dannAcc = data.dann_cnn.history ? data.dann_cnn.history.class_accuracy : [];
    
    // Draw Loss Chart
    new Chart(lossCtx, {
        type: 'line',
        data: {
            labels: epochs,
            datasets: [
                {
                    label: 'Standard ResNet50',
                    data: stdLoss,
                    borderColor: '#ef4444',
                    tension: 0.1,
                    fill: false
                },
                {
                    label: 'Augmented ResNet50',
                    data: augLoss,
                    borderColor: '#f59e0b',
                    tension: 0.1,
                    fill: false
                },
                {
                    label: 'DANN ResNet50',
                    data: dannLoss,
                    borderColor: '#10b981',
                    tension: 0.1,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#9ca3af' } },
                x: { grid: { display: false }, ticks: { color: '#9ca3af' } }
            },
            plugins: { legend: { labels: { color: '#f3f4f6' } } }
        }
    });
    
    // Draw Train Accuracy Chart
    new Chart(accCtx, {
        type: 'line',
        data: {
            labels: epochs,
            datasets: [
                {
                    label: 'Standard ResNet50',
                    data: stdAcc,
                    borderColor: '#ef4444',
                    tension: 0.1,
                    fill: false
                },
                {
                    label: 'Augmented ResNet50',
                    data: augAcc,
                    borderColor: '#f59e0b',
                    tension: 0.1,
                    fill: false
                },
                {
                    label: 'DANN ResNet50',
                    data: dannAcc,
                    borderColor: '#10b981',
                    tension: 0.1,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#9ca3af' }, min: 0.0, max: 1.0 },
                x: { grid: { display: false }, ticks: { color: '#9ca3af' } }
            },
            plugins: { legend: { labels: { color: '#f3f4f6' } } }
        }
    });
}

function renderBatchBreakdownChart(data) {
    const ctx = document.getElementById('batch-breakdown-chart').getContext('2d');
    
    // Gather all batch names
    const batches = ['HEPG2-01', 'HEPG2-02', 'HEPG2-03', 'HEPG2-04', 'HEPG2-05', 'HEPG2-07', 'HEPG2-06 (Val)'];
    
    const getBatchAccs = (modelData) => {
        return [
            modelData.batch_accuracies['HEPG2-01'] || 0,
            modelData.batch_accuracies['HEPG2-02'] || 0,
            modelData.batch_accuracies['HEPG2-03'] || 0,
            modelData.batch_accuracies['HEPG2-04'] || 0,
            modelData.batch_accuracies['HEPG2-05'] || 0,
            modelData.batch_accuracies['HEPG2-07'] || 0,
            modelData.batch_accuracies['HEPG2-06'] || 0,
        ];
    };
    
    new Chart(ctx, {
        type: 'line',
        data: {
            labels: batches,
            datasets: [
                {
                    label: 'Standard ResNet50',
                    data: getBatchAccs(data.standard_cnn),
                    borderColor: '#ef4444',
                    borderWidth: 2,
                    backgroundColor: 'rgba(239, 68, 68, 0.1)',
                    fill: true
                },
                {
                    label: 'Augmented ResNet50',
                    data: getBatchAccs(data.augmented_cnn),
                    borderColor: '#f59e0b',
                    borderWidth: 2,
                    backgroundColor: 'rgba(245, 158, 11, 0.1)',
                    fill: true
                },
                {
                    label: 'DANN ResNet50',
                    data: getBatchAccs(data.dann_cnn),
                    borderColor: '#10b981',
                    borderWidth: 3,
                    backgroundColor: 'rgba(16, 185, 129, 0.15)',
                    fill: true
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#9ca3af' },
                    min: 0.0,
                    max: 1.0
                },
                x: {
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#9ca3af' }
                }
            },
            plugins: {
                legend: { labels: { color: '#f3f4f6' } }
            }
        }
    });
}

// Initialise application on load
window.onload = () => {
    loadSelectedWell();
    loadMetrics();
};
