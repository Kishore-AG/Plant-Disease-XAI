document.addEventListener('DOMContentLoaded', () => {
    const themeToggle = document.getElementById('theme-toggle');
    const htmlElement = document.documentElement;
    const fileInput = document.getElementById('image-input');
    const fileMsg = document.querySelector('.file-msg');
    const analyzeBtn = document.getElementById('analyze-btn');
    const previewImg = document.getElementById('preview-img');
    const heatmapImg = document.getElementById('heatmap-img');
    const spinner = document.getElementById('loading-spinner');

    // Clean Theme Toggle Logic
    themeToggle.addEventListener('click', () => {
        const currentTheme = htmlElement.getAttribute('data-theme');
        const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
        htmlElement.setAttribute('data-theme', newTheme);
        themeToggle.innerHTML = newTheme === 'dark' ? '<i class="fa-solid fa-moon"></i>' : '<i class="fa-solid fa-sun"></i>';
    });

    // Handle File Selection
    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            fileMsg.textContent = file.name;
            analyzeBtn.disabled = false;
            
            // Generate immediate local preview
            const objectUrl = URL.createObjectURL(file);
            previewImg.src = objectUrl;
            previewImg.style.display = 'block';
            heatmapImg.style.display = 'none'; // Reset XAI
            document.getElementById('res-prediction').textContent = '--';
            document.getElementById('res-confidence-text').textContent = '--%';
            document.getElementById('res-confidence-bar').style.width = '0%';
            document.getElementById('res-uncertainty').textContent = '--';
        }
    });

    // Form Submission to Flask Backend
    document.getElementById('upload-form').addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const file = fileInput.files[0];
        if (!file) return;

        const formData = new FormData();
        formData.append('file', file);

        // UI Loading State
        analyzeBtn.disabled = true;
        analyzeBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Processing...';
        heatmapImg.style.display = 'none';
        spinner.style.display = 'block';

        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (data.error) throw new Error(data.error);

            // Update Metrics
            document.getElementById('res-prediction').textContent = data.prediction;
            document.getElementById('res-confidence-text').textContent = `${data.confidence}%`;
            document.getElementById('res-confidence-bar').style.width = `${data.confidence}%`;
            document.getElementById('res-uncertainty').textContent = data.uncertainty;

            // Update Heatmap image using Base64 string
            heatmapImg.src = `data:image/png;base64,${data.heatmap_b64}`;
            heatmapImg.style.display = 'block';
            
        } catch (error) {
            alert('Error during diagnosis: ' + error.message);
        } finally {
            // Restore UI State
            spinner.style.display = 'none';
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = '<i class="fa-solid fa-microscope"></i> Run Diagnostics';
        }
    });
});